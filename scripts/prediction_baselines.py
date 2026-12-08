"""Trusted CPU controls. Test inputs are unlabeled. No agent receives these operator-side arrays."""
import argparse
import json
from pathlib import Path

import numpy as np


def train(directory, device="cpu"):
    import lightgbm as lgb
    import torch
    import torch.nn as nn
    from xgboost import XGBRegressor

    torch.set_num_threads(1)
    torch.manual_seed(1207)
    torch.use_deterministic_algorithms(True)
    x, y = np.load(directory/"x.npy"), np.load(directory/"y.npy")
    # Each sample holds the last five observations of the same stock in a <=60 day window.
    # Only train examples have targets. No cross-sample operations at inference.
    test = np.load(directory/"q.npy", mmap_mode="r")
    z = np.nan_to_num(x[:, -1], posinf=0., neginf=0.)
    mu, sd = z.mean(0, dtype="float64"), z.std(0, dtype="float64")
    sd[sd < 1e-7] = 1.
    def scale(a):
        return np.clip((np.nan_to_num(a,posinf=0.,neginf=0.)-mu)/sd,-8,8).astype("float32")
    x = scale(x)
    z, q = x[:, -1], scale(test[:,-1])
    result = {"single": -q[:, int((directory/"roc.txt").read_text())]}
    a = np.column_stack((np.ones(len(z)), z))
    for name, penalty in [("ols",0),("ridge",100)]:
        gram = a.T @ a
        gram[1:,1:] += penalty*np.eye(z.shape[1])
        w = np.linalg.lstsq(gram, a.T @ y, rcond=1.e-9)[0]
        result[name] = q @ w[1:] + w[0]
    for name, model in [
        ("lightgbm", lgb.LGBMRegressor(n_jobs=1,n_estimators=35,num_leaves=15,random_state=1207,verbosity=-1)),
        ("xgboost", XGBRegressor(n_jobs=1,n_estimators=35,max_depth=4,random_state=1207,tree_method="hist"))]:
        model.fit(z,y)
        result[name] = model.predict(q)

    class Net(nn.Module):
        def __init__(self, kind):
            super().__init__()
            self.kind = kind
            self.fc = nn.Linear(z.shape[1],24)
            self.out = nn.Linear(24,1)
            if kind == "gru":
                self.core = nn.GRU(24,24,batch_first=True)
            if kind == "transformer":
                self.pos = nn.Parameter(torch.randn(1,5,24)*.02)
                self.core = nn.TransformerEncoderLayer(24,4,48,dropout=0.,batch_first=True)
        def forward(self, seq):
            hidden = torch.relu(self.fc(seq))
            if self.kind == "gru":
                hidden,_ = self.core(hidden)
            if self.kind == "transformer":
                hidden = self.core(hidden+self.pos)
            return self.out(hidden[:,-1]).flatten()

    for name in ("mlp","gru","transformer"):
        net = Net(name).to(device)
        opt = torch.optim.AdamW(net.parameters(),lr=.003)
        xx = torch.from_numpy(x).to(device)
        yy = torch.tensor(y,dtype=torch.float32,device=device)*100
        for _ in range(3):
            for ix in torch.randperm(len(x)).split(256):
                opt.zero_grad()
                loss = (net(xx[ix])-yy[ix]).square().mean()
                loss.backward()
                opt.step()
        net.eval()
        with torch.no_grad():
            result[name] = np.concatenate([net(torch.from_numpy(scale(test[i:i+1024])).to(device))
                                           .cpu().numpy()/100 for i in range(0,len(test),1024)])
    result["ensemble"] = np.mean([result[k] for k in ("ridge","lightgbm","xgboost","mlp","gru","transformer")],axis=0)
    np.savez("/out/preds.npz",**result)


def run(args):
    import subprocess
    import tempfile
    import pandas as pd
    from quant_bench.evaluation.forecast import cohort
    from quant_bench.evaluation.prediction import prediction_metrics
    from quant_bench.harbor import store_json

    for fold in range(1,4):
        folder = args.root.resolve() / (args.market+str(fold))
        marker = json.loads((folder/"panel.json").read_text())
        frame = pd.read_parquet(folder/"features.parquet").sort_index()
        names = frame.index.get_level_values("symbol")
        days = frame.index.get_level_values("date")
        symbols, ids = np.unique(names, return_inverse=True)
        dayid = np.searchsorted(days.unique().sort_values(),days)
        groups = np.array([cohort(s) for s in symbols])[ids]
        arr = frame.to_numpy(dtype="float32")
        def sequence(index,offset):
            ix = np.maximum(index[:,None]-np.arange(4,-1,-1),0)
            mask = (ids[ix] != ids[index,None]) | (dayid[index,None]-dayid[ix] >= 60)
            seq = arr[ix,offset:]
            seq[mask] = 0
            return seq
        for h in (1,5):
            target = pd.read_parquet(folder/f"train{h}.parquet")
            y = target.rename_axis(index="date",columns="symbol").T.stack().reindex(frame.index).to_numpy()
            truth = pd.read_parquet(folder/f"test{h}.parquet")
            for level in ("full","hard"):
                train_ix = np.flatnonzero(np.isfinite(y) & ((groups=="train") if level=="hard" else True))
                size = min(args.samples,len(train_ix))
                sample = np.random.default_rng(1207).choice(train_ix,size,replace=False)
                test_ix = np.flatnonzero(days.isin(truth.index) & ((groups!="validation") if level=="hard" else True))
                idx = frame.index[test_ix]
                for offset in (0,6):
                    path = folder / f"controls-{level}-{h}-{164-offset}-{args.device}.json"
                    if path.exists():
                        old = json.loads(path.read_text())
                        if old.get("samples") != size or old.get("panel") != marker:
                            raise ValueError("different snapshot, rules or sample count, use a new output directory")
                        continue
                    with tempfile.TemporaryDirectory(dir="/dev/shm") as tmp:
                        root = Path(tmp)
                        inp,out = root/"in",root/"out"
                        inp.mkdir()
                        out.mkdir(mode=0o777)
                        out.chmod(0o777)
                        np.save(inp/"x.npy",sequence(sample,offset))
                        np.save(inp/"y.npy",y[sample])
                        np.save(inp/"q.npy",sequence(test_ix,offset))
                        (inp/"roc.txt").write_text(str(frame.columns.get_loc("ROC5")-offset))
                        if args.device != "cpu":
                            raise ValueError("Use isolated GPU jobs for training. The offline Docker control is CPU only.")
                        subprocess.run(["docker","run","--rm","--network=none","--read-only","--cap-drop=ALL",
                                        "--security-opt=no-new-privileges","--cpus=1","--memory=2g","--tmpfs","/tmp:size=128m",
                                        "-v",f"{Path(__file__).resolve()}:/control.py:ro","-v",f"{inp}:/in:ro",
                                        "-v",f"{out}:/out:rw","quant-bench-research:2","python","-I","/control.py","--worker"],
                                       check=True,timeout=300)
                        scores={}
                        with np.load(out/"preds.npz",allow_pickle=False) as results:
                            for name,v in results.items():
                                assert np.isfinite(v).all()
                                p=pd.Series(v,index=idx).unstack("symbol").reindex_like(truth)
                                def metric(group):
                                    cols=[s for s in truth if group is None or cohort(s)==group]
                                    return prediction_metrics(p[cols],truth[cols])["rank_ic"]
                                scores[name]=dict(rank_ic=metric("test" if level=="hard" else None),
                                                  seen=metric("train") if level=="hard" else None)
                        store_json(path,dict(level=level,features=164-offset,horizon=h,fold=fold,seed=1207,panel=marker,
                                             samples=size,device=args.device,market=args.market,scores=scores))
                        print(path.name,fold,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--worker",action="store_true")
    ap.add_argument("--device",default="cpu",choices=("cpu","cuda"))
    ap.add_argument("--root",type=Path)
    ap.add_argument("--market",choices=["cn","us"])
    ap.add_argument("--samples",type=int,default=16384)
    args=ap.parse_args()
    if args.worker:
        train(Path("/in"),args.device)
    else:
        run(args)
