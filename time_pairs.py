"""Interleaved same-interpreter comparisons of two built wheels."""

import importlib.util
import json
import statistics as st
import sys
import time
import types
from pathlib import Path

import numpy as np
from controls import suite
from scipy.sparse import csr_matrix

from sparse_dot_topn import sp_matmul as f


def load(name):
    file = next((Path(name) / "pkg/sparse_dot_topn/lib").glob("*.so")).resolve()
    spec = importlib.util.spec_from_file_location(name + "._sparse_dot_topn_core", file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod._has_openmp_support and Path(mod.__file__).resolve() == file
    return types.FunctionType(
        f.__code__,
        dict(f.__globals__, _core=mod),
        f.__name__,
        f.__defaults__,
        f.__closure__,
    )


funcs = [load("base"), load("pr")]
assert funcs[0].__globals__["_core"] is not funcs[1].__globals__["_core"]


def verify(got, ref):
    assert np.array_equal(got.indptr, ref.indptr)
    assert np.array_equal(got.indices, ref.indices)
    assert np.array_equal(got.data, ref.data)


if "--aa" in sys.argv:
    funcs[1] = funcs[0]

out = {}
for label, a, b in suite():
    ref = a @ b
    for t in (1, 4):
        for fn in funcs:
            verify(fn(a, b, n_threads=t), ref)
        repeat = dict(short=48, medium=8, long=3)[label]
        if "--brief" in sys.argv:
            repeat = dict(short=8, medium=3, long=1)[label]
        pairs = []
        for i in range(22):
            p = [None, None]
            for j in [1, 0] if i % 2 else [0, 1]:
                fn = funcs[j]
                start = time.perf_counter_ns()
                for _ in range(repeat):
                    got = fn(a, b, n_threads=t)
                p[j] = (time.perf_counter_ns() - start) / 1e6 / repeat
                verify(got, ref)
                del got
            if i >= 2:
                pairs.append(p)
        ratios = [y / x for x, y in pairs]
        rec = dict(
            repeat=repeat,
            nnz=int(ref.nnz),
            rows=a.shape[0],
            ms=pairs,
            median_ratio=st.median(ratios),
            quartiles=np.percentile(ratios, [25, 75]).tolist(),
        )
        out[label + str(t)] = rec
        print(label, t, rec["median_ratio"], rec["quartiles"], flush=True)
if "--aa" in sys.argv:
    Path("aa.json").write_text(json.dumps(out))
    sys.exit(0)

# Measure only the corrected implementation when there are structural gaps.

a = csr_matrix(
    np.tile(np.array([[1, -1, 0], [1, -1, 1], [1, 1, 1]], dtype=np.float32), (16384, 1))
)
b = csr_matrix(np.array([[1, 0, 0, 0], [1, 0, 0, 0], [0, 5, 6, 7]], dtype=np.float32))
ref = a @ b
assert ref.nnz == 7 * 16384
for t in (1, 4):
    ms = []
    for i in range(22):
        start = time.perf_counter_ns()
        got = funcs[1](a, b, n_threads=t)
        elapsed = (time.perf_counter_ns() - start) / 1e6
        verify(got, ref)
        if i >= 2:
            ms.append(elapsed)
    out["cancelling" + str(t)] = dict(nnz=int(ref.nnz), rows=a.shape[0], ms=ms)
Path("times.json").write_text(json.dumps(out))
