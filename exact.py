"""Public numerical oracle. Run with the installed package on either revision."""

import itertools
from collections import Counter

import numpy as np
from scipy.sparse import csr_matrix

from sparse_dot_topn import sp_matmul, sp_matmul_topn


def enumerate_pairs(product, *, check_values):
    matrices = [
        np.array(x, dtype=np.float64).reshape(2, 2)
        for x in itertools.product((-1, 0, 1), repeat=4)
    ]
    sparse = list(map(csr_matrix, matrices))
    observed = Counter()
    for i, a in enumerate(matrices):
        for j, b in enumerate(matrices):
            expected = csr_matrix(a @ b)
            got = product(sparse[i], sparse[j])
            reach = (a != 0) @ (b != 0)
            cancelled = int(reach.sum()) - expected.nnz
            correct = np.array_equal(got.indptr, expected.indptr)
            observed[cancelled, correct] += 1
            if check_values:
                assert correct, (i, j, got.indptr, expected.indptr)
                assert got.nnz == got.indices.size == got.data.size
                assert np.all(got.data != 0)
                np.testing.assert_array_equal(got.toarray(), expected.toarray())
    return {str(k): [observed[k, False], observed[k, True]] for k in range(5)}


def shortcut(a, b):
    return sp_matmul_topn(a, b, top_n=2, sort=False, threshold=None, n_threads=1)


if __name__ == "__main__":
    import sys

    for product in (sp_matmul, shortcut):
        print(
            product.__name__, enumerate_pairs(product, check_values=sys.argv[1] == "pr")
        )
