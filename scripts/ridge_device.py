"""Paired ridge control for GPU images with a CUDA driver, NumPy and pandas only."""
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd


def cuda_gram(matrix):
    """Compute double-precision sufficient statistics. One thread per output cell."""
    import ctypes as c
    lib = c.CDLL("libcuda.so.1")
    def call(name,*args):
        code = getattr(lib,name)(*args)
        if code:
            raise RuntimeError(f"{name} CUDA error {code}")

    ptx = b""".version 7.0
.target sm_70
.address_size 64
.visible .entry gram(.param .u64 x, .param .u64 out, .param .u32 rows, .param .u32 width) {
    .reg .pred %p<3>;
    .reg .b32 %r<14>;
    .reg .b64 %d<13>;
    .reg .f64 %f<4>;
    ld.param.u64 %d1, [x];
    ld.param.u64 %d2, [out];
    ld.param.u32 %r1, [rows];
    ld.param.u32 %r2, [width];
    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %ntid.x;
    mov.u32 %r5, %tid.x;
    mad.lo.u32 %r6, %r3, %r4, %r5;
    mul.lo.u32 %r7, %r2, %r2;
    setp.ge.u32 %p1, %r6, %r7;
    @%p1 bra DONE;
    div.u32 %r8, %r6, %r2;
    rem.u32 %r9, %r6, %r2;
    mul.wide.u32 %d3, %r8, 8;
    mul.wide.u32 %d4, %r9, 8;
    add.u64 %d5, %d1, %d3;
    add.u64 %d6, %d1, %d4;
    mul.wide.u32 %d7, %r2, 8;
    mov.u32 %r10, 0;
    mov.f64 %f1, 0d0000000000000000;
LOOP:
    ld.global.f64 %f2, [%d5];
    ld.global.f64 %f3, [%d6];
    fma.rn.f64 %f1, %f2, %f3, %f1;
    add.u64 %d5, %d5, %d7;
    add.u64 %d6, %d6, %d7;
    add.u32 %r10, %r10, 1;
    setp.lt.u32 %p2, %r10, %r1;
    @%p2 bra LOOP;
    mul.wide.u32 %d8, %r6, 8;
    add.u64 %d9, %d2, %d8;
    st.global.f64 [%d9], %f1;
DONE:
    ret;
}"""
    x = np.ascontiguousarray(matrix,dtype=np.float64)
    rows, width = x.shape
    result = np.empty((width,width),dtype=np.float64)
    call("cuInit",0)
    ctx, module, fn = c.c_void_p(), c.c_void_p(), c.c_void_p()
    call("cuCtxCreate_v2", c.byref(ctx),0,0)
    try:
        call("cuModuleLoadData",c.byref(module),c.c_char_p(ptx))
        call("cuModuleGetFunction",c.byref(fn),module,b"gram")
        a,b=c.c_uint64(),c.c_uint64()
        call("cuMemAlloc_v2",c.byref(a),c.c_size_t(x.nbytes))
        call("cuMemAlloc_v2",c.byref(b),c.c_size_t(result.nbytes))
        call("cuMemcpyHtoD_v2",a,c.c_void_p(x.ctypes.data),c.c_size_t(x.nbytes))
        vals=[a,b,c.c_uint32(rows),c.c_uint32(width)]
        params=(c.c_void_p*4)(*[c.addressof(arg) for arg in vals])
        call("cuLaunchKernel",fn,(width**2+127)//128,1,1,128,1,1,0,None,params,None)
        call("cuCtxSynchronize")
        call("cuMemcpyDtoH_v2",c.c_void_p(result.ctypes.data),b,c.c_size_t(result.nbytes))
        return result
    finally:
        call("cuCtxDestroy_v2",ctx)


def train():
    gpu="QB_TRAIN_DIR" in os.environ
    out=Path(os.getenv("QB_OUTPUT_DIR","/work/model"))
    out.mkdir(exist_ok=True)
    path=Path(os.getenv("QB_TRAIN_DIR","/data/train"))/"features.csv"
    rng=np.random.default_rng(1207)
    rows=pd.DataFrame()
    for frame in pd.read_csv(path,chunksize=8192):
        frame=frame.dropna(subset=["y"]).copy()
        frame["key"]=rng.random(len(frame))
        rows=pd.concat([rows,frame],ignore_index=True).nsmallest(16384,"key")
    cols=[k for k in rows if k not in ("symbol","date","key","y")]
    assert len(cols)==164
    x=rows[cols].to_numpy(dtype=np.float32).astype(np.float64)
    x[~np.isfinite(x)]=0.
    mu,sd=x.mean(axis=0),x.std(axis=0)
    sd[sd<1e-7]=1.
    y=rows.y.to_numpy(dtype=np.float64)
    matrix=np.column_stack(((x-mu)/sd, y-y.mean()))
    start=time.monotonic()
    gram=cuda_gram(matrix) if gpu else matrix.T@matrix
    print("gram_seconds",time.monotonic()-start,"gpu",gpu,"rows",len(y),flush=True)
    assert np.all(np.isfinite(gram)) and np.allclose(gram[-1,-1],np.square(y-y.mean()).sum())
    coef=np.linalg.solve(gram[:-1,:-1]+100*np.eye(len(cols)),gram[:-1,-1])/sd
    np.savez(out/"model.npz",cols=np.array(cols),coef=coef,bias=y.mean()-mu@coef)


if __name__=="__main__":
    train()
