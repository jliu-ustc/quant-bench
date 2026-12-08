"""Paired one-hidden-layer network control via the same Run/MCP actions as agents."""
import argparse
import json
from pathlib import Path

import yaml

from quant_bench.contracts import Task
from quant_bench.data.snapshot import LocalSnapshotStore
from quant_bench.research.gpu import configure
from quant_bench.runner import Run
from quant_bench.walk_forward import expand


TRAIN = '''import os, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

gpu = "QB_TRAIN_DIR" in os.environ
device = "cuda" if gpu else "cpu"
out = Path(os.getenv("QB_OUTPUT_DIR","/work/model"))
out.mkdir(exist_ok=True)
torch.set_num_threads(1)
torch.manual_seed(int(os.getenv("QB_SEED","1207")))
torch.backends.cuda.matmul.allow_tf32 = False
path = Path(os.getenv("QB_TRAIN_DIR","/data/train"))/"features.csv"
# Uniformly subsample using fixed random keys without loading a full panel into RAM.
rng = np.random.default_rng(1207)
rows = pd.DataFrame()
for frame in pd.read_csv(path,chunksize=8192):
    frame=frame.dropna(subset=["y"]).copy()
    frame["key"]=rng.random(len(frame))
    rows=pd.concat([rows,frame],ignore_index=True).nsmallest(16384,"key")
cols = [k for k in rows if k not in ("symbol","date","key","y")]
assert len(cols)==164
a=rows[cols].to_numpy(dtype=np.float32)
a[~np.isfinite(a)]=0.
mu=a.mean(axis=0,dtype=np.float64)
sd=a.std(axis=0,dtype=np.float64)
sd[sd<1e-7]=1.
x=torch.tensor(np.clip((a-mu)/sd,-8.,8.),device=device,dtype=torch.float32)
y=torch.tensor(rows.y.to_numpy()*100,device=device,dtype=torch.float32)
model=torch.nn.Sequential(torch.nn.Linear(len(cols),24),torch.nn.ReLU(),torch.nn.Linear(24,1)).to(device)
opt=torch.optim.AdamW(model.parameters(),lr=.003)
if gpu: torch.cuda.synchronize()
start=time.monotonic()
for _ in range(3):
    for ix in torch.randperm(len(rows)).split(256):
        opt.zero_grad()
        loss=(model(x[ix]).flatten()-y[ix]).square().mean()
        loss.backward()
        opt.step()
if gpu: torch.cuda.synchronize()
print("train_seconds",time.monotonic()-start,"rows",len(rows),"torch",torch.__version__,flush=True)
np.savez(out/"model.npz",cols=np.array(cols),mu=mu,sd=sd,
         **{"p"+str(i):v.detach().cpu().numpy() for i,v in enumerate(model.parameters())})
'''

PREDICT = '''from pathlib import Path
import numpy as np
with np.load(Path(__file__).with_name("model.npz"),allow_pickle=False) as data:
    model=dict(data)
def predict(history, as_of, symbols):
    a=history[history.date==as_of].set_index("symbol").loc[symbols,model["cols"]].to_numpy(dtype=np.float32,copy=True)
    a[~np.isfinite(a)]=0.
    z=np.clip((a-model["mu"])/model["sd"],-8.,8.).astype(np.float32)
    h=np.maximum(z@model["p0"].T+model["p1"],0.)
    return dict(zip(symbols,(h@model["p2"].T+model["p3"]).flatten()/100))
'''


def control(run, gpu):
    def py(source, key):
        result=run.dispatch("run_python",dict(source=source),key)
        if result["exit_code"]:
            raise RuntimeError(result["output"][-1000:])
        print(result["output"],flush=True)
    path="model"
    if gpu:
        py(f"from pathlib import Path\nPath('code').mkdir()\nPath('code/train.py').write_text({TRAIN!r})","prepare")
        result=run.dispatch("submit_gpu_job",dict(bundle_dir="code",seed=1207),"start")
        print(result["job_id"],flush=True)
        i=0
        while result["status"] in ("QUEUED","RUNNING"):
            i+=1
            result=run.dispatch("wait_gpu_job",dict(job_id=result["job_id"],seconds=30),f"wait-{i}")
            print(result["status"],result["remaining_gpu_seconds"],flush=True)
        print(result.get("logs","")[-1000:],flush=True)
        if result["status"]!="SUCCEEDED":
            raise RuntimeError("GPU training did not complete")
        path=str(Path(result["output_dir"]).relative_to("/work"))
    else:
        py(TRAIN,"train")
    py(f"from pathlib import Path\n(Path({path!r})/'predict.py').write_text({PREDICT!r})","bundle")
    run.dispatch("submit_final",dict(bundle_dir=path),"freeze")
    result=run.finish("completed")
    print(json.dumps(result.get("metrics")),flush=True)
    if result.get("scoring_status")!="scored":
        raise RuntimeError("control inference failed")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("root",type=Path)
    ap.add_argument("--task",default="tasks/prediction/us_1d_medium.yaml")
    ap.add_argument("--fold",type=int,choices=(1,2,3),default=1)
    ap.add_argument("--config",type=Path,default=Path("run.yaml"))
    ap.add_argument("--device",choices=("cpu","gpu"),required=True)
    ap.add_argument("--model",choices=("mlp","ridge"),default="mlp")
    args=ap.parse_args()
    if args.model=="ridge":
        from quant_bench.research import ridge_template
        TRAIN = Path(__file__).with_name("ridge_device.py").read_text()
        PREDICT = Path(ridge_template.__file__).read_text()
    task=expand(Task.load(args.task))[args.fold-1]
    cfg=yaml.safe_load(args.config.read_text())
    base=args.config.resolve().parent
    gpu=configure(cfg.get("gpu"),base) if args.device=="gpu" else None
    if args.device=="gpu" and not gpu:
        raise ValueError("GPU disabled in operator configuration")
    with LocalSnapshotStore(base/cfg["snapshots"][task.market]) as store:
        run=Run(task,None,args.root/args.device, snapshot_store=store,gpu=gpu)
        try:
            control(run,gpu)
        finally:
            run.close()
