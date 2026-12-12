import numpy as np
from scipy.sparse import csr_matrix


def inputs():
    rng = np.random.default_rng(42)

    def matrix(rows, width, degree):
        idx = np.array(
            [rng.choice(width, degree, replace=False) for _ in range(rows)],
            dtype=np.int32,
        )
        values = rng.random(idx.size, dtype=np.float32)
        ptr = np.arange(rows + 1, dtype=np.int32) * degree
        return csr_matrix((values, idx.ravel(), ptr), shape=(rows, width))

    a = matrix(512, 256, 12)
    for degree in (2, 16, 128, 1024, 4096):
        yield degree, a, matrix(256, 8192, degree)


def text_inputs(root):
    import pandas as pd
    import pyarrow.parquet as pq
    from emm.indexing.pandas_normalized_tfidf import PandasNormalizedTfidfVectorizer
    from emm.preprocessing.pandas_preprocessor import PandasPreprocessor

    def clean(df):
        df = PandasPreprocessor().transform(
            df[["name", "id"]].dropna().copy().reset_index(drop=True)
        )
        df = df[df.preprocessed.str.len() > 0].drop_duplicates(["preprocessed", "id"])
        return df[~df.preprocessed.duplicated(keep=False)].reset_index(drop=True)

    def read(split):
        x = pd.read_csv(root / (split + ".csv"), encoding="utf-8-sig", dtype=str)
        x = x.rename(columns={"affiliation": "name", "ror_id": "id"}).dropna(
            subset=["name", "id"]
        )
        return clean(x[x.id.str.fullmatch(r"https://ror\.org/0[a-z0-9]{8}")])

    def build(name, g, q):
        q = q[~q.preprocessed.isin(g.preprocessed)].iloc[:1000]
        assert len(q) == 1000
        for kind, n in [("word", 1), ("char", 2)]:
            v = PandasNormalizedTfidfVectorizer(
                analyzer=kind, binary=True, ngram_range=(n, n), dtype=np.float32
            )
            B = v.fit_transform(g.preprocessed).T.tocsr()
            yield name + "-" + kind, v.transform(q.preprocessed), B

    yield from build("crossref", read("train"), read("test"))
    x = (
        pq.read_table(
            root / "wikidata.parquet",
            columns=["system_uri", "name", "alternative_names"],
        )
        .to_pandas()
        .rename(columns={"system_uri": "id"})
    )
    g = clean(x)
    q = clean(
        x.drop(columns="name")
        .explode("alternative_names")
        .rename(columns={"alternative_names": "name"})
    )
    yield from build("wikidata", g, q[q.id.isin(g.id)])


SEED = 20261212


def manual_csr(rows, ncols, dtype):
    indptr = [0]
    indices = []
    data = []
    for r in rows:
        for c, v in r:
            indices.append(int(c))
            data.append(v)
        indptr.append(len(indices))
    idx_arr = np.asarray(indices, dtype=np.int32)
    dat_arr = np.asarray(data, dtype=dtype)
    mat = csr_matrix(
        (dat_arr, idx_arr, np.asarray(indptr, dtype=np.int32)),
        shape=(len(rows), ncols),
    )
    # Force exact stored order/duplicates in place regardless of constructor.
    assert mat.indices.size == idx_arr.size and mat.data.size == dat_arr.size
    mat.indices[:] = idx_arr
    mat.data[:] = dat_arr
    assert np.array_equal(mat.indices, idx_arr)
    return mat


def control_inputs():
    rng = np.random.default_rng(SEED)
    f = np.float32
    # All-short: B rows length 3, A rows 2 entries; distinct <= 6 << k=100.
    Brows = []
    for _ in range(200):
        cols = np.sort(rng.choice(3000, size=3, replace=False))
        Brows.append([(int(c), 1.0) for c in cols])
    Ballshort = manual_csr(Brows, 3000, f)
    Arows = [
        [(int(rng.integers(0, 200)), 1.0), (int(rng.integers(0, 200)), 1.0)]
        for _ in range(2000)
    ]
    Aallshort = manual_csr(Arows, 200, f)
    # Duplicate-heavy: 2000 postings over 10 columns in every B row.
    Bdup = manual_csr(
        [[(c % 10, 1.0) for c in range(2000)] for _ in range(200)], 3000, f
    )
    Adup = manual_csr([[(0, 1.0), (1, 1.0)] for _ in range(2000)], 200, f)
    # Late-duplicate: length-1000 rows, first 999 strictly increasing then 0.
    Blate = manual_csr(
        [[(c, 1.0) for c in list(range(999)) + [0]] for _ in range(200)], 3000, f
    )
    Alate = manual_csr([[(0, 1.0)] for _ in range(2000)], 200, f)
    # Unsorted long: reversed rows length 2000.
    Buns = manual_csr(
        [[(c, 1.0) for c in range(1999, -1, -1)] for _ in range(200)], 3000, f
    )
    return {
        "allshort_k100": (Aallshort, Ballshort, 100),
        "dupheavy_k100": (Adup, Bdup, 100),
        "latedup_k1000": (Alate, Blate, 1000),
        "unsorted_k100": (Alate, Buns, 100),
    }
