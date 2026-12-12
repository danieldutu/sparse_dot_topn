"""Numerical and CSR invariants. Use the candidate wheel installed on PYTHONPATH."""

import json

import numpy as np
from exact import enumerate_pairs, shortcut
from scipy.sparse import csr_matrix

from sparse_dot_topn import _has_openmp_support, sp_matmul, sp_matmul_topn


def matrix(rows, cols, rng, dtype):
    counts = rng.integers(0, cols + 3, rows)
    ptr = np.r_[0, np.cumsum(counts)]
    idx = rng.integers(0, cols, int(ptr[-1]))
    data = rng.integers(-2, 3, len(idx)).astype(dtype)
    return csr_matrix((data, idx, ptr), shape=(rows, cols))


def check(c, ref):
    assert c.shape == ref.shape and c.dtype == ref.dtype
    assert np.array_equal(c.indptr, ref.indptr)
    assert c.nnz == c.indices.size == c.data.size
    assert np.all(c.data != 0)
    assert np.array_equal(c.toarray(), ref.toarray())
    assert np.array_equal(c.indices, ref.indices)
    assert c.data.tobytes() == ref.data.tobytes()


def stress():
    rng = np.random.default_rng(20261212)
    cases = calls = 0
    stats = dict(explicit_zero=0, duplicate=0, empty=0, dropped=0)
    for dtype in (np.int32, np.int64, np.float32, np.float64):
        for i in range(64):
            m = (1, 2, 3, 7, 8, 9, 17, 31)[i % 8]
            n = int(rng.integers(1, 20))
            d = int(rng.integers(1, 15))
            a = matrix(m, d, rng, dtype)
            b = matrix(d, n, rng, dtype)
            if i % 8 == 0:
                a = csr_matrix(
                    np.array([[1, -1, 0], [0, 0, 1], [1, 1, 1]], dtype=dtype)
                )
                b = csr_matrix(
                    np.array([[1] + [0] * 12, [1] + [0] * 12, [1] * 13], dtype=dtype)
                )
            if i % 8 == 1:
                a = csr_matrix(np.array([[1, -1], [2, -2]], dtype=dtype))
                b = csr_matrix(np.array([[1, 2], [1, 2]], dtype=dtype))
            ref = a @ b
            assert np.array_equal(
                ref.toarray(),
                a.toarray().astype(np.int64) @ b.toarray().astype(np.int64),
            )
            stats["explicit_zero"] += int(any(np.any(x.data == 0) for x in (a, b)))
            stats["duplicate"] += int(
                any(
                    any(
                        len(np.unique(x.indices[l:r])) != r - l
                        for l, r in zip(x.indptr, x.indptr[1:])
                    )
                    for x in (a, b)
                )
            )
            stats["empty"] += int(ref.nnz == 0)
            pattern = [x.copy() for x in (a, b)]
            for x in pattern:
                x.data.fill(1)
            stats["dropped"] += int((pattern[0] @ pattern[1]).nnz > ref.nnz)
            cases += 1
            for threads in (1, 2, 4, 8) if _has_openmp_support else (1,):
                for idx in (np.int32, np.int64):
                    kw = dict(n_threads=threads, idx_dtype=idx)
                    direct = sp_matmul(a, b, **kw)
                    full = sp_matmul_topn(
                        a, b, top_n=b.shape[1], sort=False, threshold=None, **kw
                    )
                    for got in [direct, full]:
                        check(got, ref)
                        calls += 1
                    # This other path is unchanged. Check the represented matrix only.
                    alt = sp_matmul_topn(
                        a, b, top_n=b.shape[1], sort=True, threshold=None, **kw
                    )
                    assert np.array_equal(alt.toarray(), ref.toarray())
    return dict(cases=cases, products=calls, sorted_controls=calls // 2, stats=stats)


if __name__ == "__main__":
    out = {"openmp": _has_openmp_support, "seed": 20261212}
    for op in [sp_matmul, shortcut]:
        out[op.__name__] = enumerate_pairs(op, check_values=True)
    out["stress"] = stress()
    print(json.dumps(out))
