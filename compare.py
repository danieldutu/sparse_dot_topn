"""Reproduce the sizing work, CSR equality and paired CPU experiment."""

import argparse
import hashlib
import importlib.util
import json
import statistics
import time
import types
from pathlib import Path

import numpy as np
from inputs import control_inputs, inputs, text_inputs

from sparse_dot_topn import sp_matmul_topn


def wrapper(name):
    path = next((Path(name) / "pkg/sparse_dot_topn/lib").glob("*.so")).resolve()
    spec = importlib.util.spec_from_file_location(name + "._sparse_dot_topn_core", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert Path(module.__file__).resolve() == path and module._has_openmp_support
    f = sp_matmul_topn
    return types.FunctionType(
        f.__code__,
        dict(f.__globals__, _core=module),
        f.__name__,
        f.__defaults__,
        f.__closure__,
    )


def visits(a, b, k):
    """Count structural visits in stored order, independent of all timings."""
    lengths = np.diff(b.indptr)
    total = int(lengths[a.indices].sum())
    used = filled = reserve = 0
    for lo, hi in zip(a.indptr, a.indptr[1:]):
        seen = set()
        for row in a.indices[lo:hi]:
            for col in b.indices[b.indptr[row] : b.indptr[row + 1]]:
                used += 1
                seen.add(col)
                if len(seen) == k:
                    break
            if len(seen) == k:
                break
        reserve += len(seen)
        filled += int(len(seen) == k)
    return dict(full=total, prefix=used, saturated=filled, reserve=reserve)


def equal(x, y):
    assert x.shape == y.shape
    for key in ("data", "indices", "indptr"):
        u, v = getattr(x, key), getattr(y, key)
        assert u.dtype == v.dtype and u.tobytes() == v.tobytes()


def cases(data):
    for n, a, b in inputs():
        yield "degree" + str(n), a, b, 100, None
    if data:
        for label, a, b in text_inputs(data):
            for k in (10, 100, 1000):
                yield label, a, b, k, None
            yield label, a, b, 10, 0.0
    for label, (a, b, k) in control_inputs().items():
        yield label, a, b, k, None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    opt = parser.parse_args()
    base, patch = wrapper("base"), wrapper("pr")
    assert base.__globals__["_core"] is not patch.__globals__["_core"]
    a = np_to_csr([[1, 1, 1, 1]])
    b = np_to_csr(
        [
            [0, 0, 0, 0, 0, 0, 0, 2],
            [0, 0, 0, 0, 0, 0, 0, 1],
            [0, 0, 0, 4, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 9, 0, 0],
        ]
    )
    assert visits(a, b, 2) == dict(full=4, prefix=3, saturated=1, reserve=2)
    for f in (base, patch):
        c = f(a, b, top_n=2, sort=True, n_threads=1)
        assert c.indices.tolist() == [5, 3] and c.data.tolist() == [9, 4]
    out = {}
    for label, a, b, k, thr in cases(opt.data):
        kw = dict(top_n=k, sort=True, n_threads=1, threshold=thr)
        x = base(a, b, **kw)
        equal(x, patch(a, b, **kw))
        count = 20 if label == "wikidata-word" else 1
        pairs = []
        if not opt.verify_only:
            for i in range(12):
                pair = [None, None]
                for j in [1, 0] if i % 2 else [0, 1]:
                    fn = (base, patch)[j]
                    cpu, wall = time.process_time_ns(), time.perf_counter_ns()
                    for _ in range(count):
                        y = fn(a, b, **kw)
                    pair[j] = [
                        (time.process_time_ns() - cpu) / 1e6 / count,
                        (time.perf_counter_ns() - wall) / 1e6 / count,
                    ]
                    equal(x, y)
                    del y
                pairs.append(pair)
        key = f"{label}/{k}/{thr}"
        rec = dict(
            nnz=int(x.nnz),
            shape=[a.shape[0], a.shape[1], b.shape[1]],
            sha256=hashlib.sha256(
                b"".join(t.tobytes() for t in (x.indptr, x.indices, x.data))
            ).hexdigest(),
        )
        if pairs:
            rec.update(
                paired_ms=pairs,
                repeat=count,
                saving_pct=100 * (1 - statistics.median(y[0] / x[0] for x, y in pairs)),
            )
        if thr is None:
            rec["visits"] = visits(a, b, k)
            assert x.nnz <= rec["visits"]["reserve"]
        out[key] = rec
        print(key, rec["nnz"], flush=True)
    opt.out.write_text(json.dumps(out, indent=2) + "\n")


def np_to_csr(a):
    from scipy.sparse import csr_matrix

    return csr_matrix(a, dtype=np.float32)


if __name__ == "__main__":
    main()
