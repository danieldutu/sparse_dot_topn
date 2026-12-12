# Capped sizing in serial sparse top-k multiplication

[Pull request](https://github.com/ing-bank/sparse_dot_topn/pull/171) · [Raw observations](metrics.json) · [Comparison](compare.py) · [Input construction](inputs.py) · [Figures](figures.py)

## What changes

In each output row, sizing counts distinct column IDs. Once that count reaches k, the row can reserve k slots, even if a better score appears later. Scoring still visits every product. Duplicate column IDs count once for capacity and contribute every time for scoring.

![Sizing needs three visits to find two unique columns. The fourth visit produces the largest score.](example.png)

The experiment uses the [base](https://github.com/ing-bank/sparse_dot_topn/commit/ed0bb35356b0624dc22dfb433b23309e27678f9f), the [timed revision](https://github.com/danieldutu/sparse_dot_topn/commit/c3856d58d35e7a0be869e2cb7450cbd9d52c6fb9) and the [checked revision](https://github.com/danieldutu/sparse_dot_topn/commit/95143ae43368d65fc64315c915483155e633dab6). The last change wraps a line in the sizing loop. The original measurements are preserved. Fresh builds at the checked revision and base produced byte-identical CSR row pointers, column indices and data in all 25 cases.

## Reproduce the comparisons

Use Python 3.12 with NumPy and SciPy on macOS or Linux. In separate source directories for the base and candidate, build each wheel with the same compiler, OpenMP runtime and CMake options. The recorded run used an Apple M5 Pro, Apple Clang 21, C++17, Python 3.12.16, NumPy 2.2.6 and SciPy 1.18.1. OpenMP was enabled and vendored, with architecture flags disabled. The paths to OpenMP depend on the machine. See the [wheel workflow](https://github.com/ing-bank/sparse_dot_topn/blob/ed0bb35356b0624dc22dfb433b23309e27678f9f/.github/workflows/wheels.yml#L89-L93).

From this directory, unpack the two wheels as follows. The script binds the same Python wrapper to each compiled core and checks that the two loaded libraries are distinct.

```sh
python -m zipfile -e /path/to/base.whl base/pkg
python -m zipfile -e /path/to/candidate.whl pr/pkg
export PYTHONPATH="$PWD/pr/pkg"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python compare.py --out synthetic.json
python figures.py metrics.json plots
```

The first comparison needs no downloaded data. It runs the small example, the five synthetic list lengths and four additional controls. Add `--verify-only` to skip timing. The figure command requires librsvg's `rsvg-convert` and redraws the four PNGs from the original observations.

![Median CPU times across five list lengths](scaling.png)

### Optional public text inputs

Use [EntityMatchingModel at 80d8b3ce](https://github.com/ing-bank/EntityMatchingModel/tree/80d8b3ce477564fb7e40a5d0e6332e08d6ee5a23) with pandas 2.3.3, PyArrow 26.0.1 and scikit-learn 1.5.2. Prepare these three files in a data directory. No source records are included here.

| Local file | Source |
| --- | --- |
| train.csv | [Crossref publisher assertions, train](https://github.com/ror-community/affiliation-matching-experimental/blob/a17e676503e2b8db90306d50bec3072f95fce2dc/test_data/Crossref_publisher_assertions/20230628_Crossref_publisher_asserted_affiliation_string_ROR_IDs_train.csv) |
| test.csv | [Crossref publisher assertions, test](https://github.com/ror-community/affiliation-matching-experimental/blob/a17e676503e2b8db90306d50bec3072f95fce2dc/test_data/Crossref_publisher_assertions/20230628_Crossref_publisher_asserted_affiliation_string_ROR_IDs_test.csv) |
| wikidata.parquet | [Companyblocker Wikidata canonical sample](https://huggingface.co/datasets/phatcher/companyblocker/blob/4ecc0967c10959e503814f9c1badd94b125d7842/data/canonical/wikidata/sample.parquet) |

Run `python compare.py --data /path/to/data --out all.json`. The loader uses normalized, unambiguous names, removes exact normalized matches to the references and takes the first 1,000 remaining queries in file order. Wikidata queries are aliases of represented IDs. The vectorizer fits binary float32 word unigrams or character bigrams on the reference set. The query matrix and transposed reference matrix are both CSR. The benchmark times only the sparse product. These isolated calls do not measure an entity matching pipeline.

![Twelve public input configurations with all paired savings](corpora.png)

## Read the measurements

For each case, `wheel.cases` stores twelve pairs in base, patch order. Each arm records process CPU milliseconds and elapsed milliseconds per call. After warm-up, execution order alternates. A sample for Wikidata words averages 20 calls. Other samples use one call. Input construction and CSR comparisons are outside the timer. Results are sorted with one thread. Keys ending in `None` use the sizing pass. Those ending in `0.0` bypass it.

The plotted saving is 100 times one minus the median of paired CPU ratios (patch divided by base). The two time columns in figure 2 are separate medians. A ratio of those medians can differ from the paired statistic. Dots in figure 3 can overlap. They describe repeats on one host. The median across six configurations gives each feature and k combination equal weight.

The `verified` records include the output shape parameters (rows, inner dimension, columns), nonzero count and a SHA-256 digest of the concatenated CSR buffers. The independent Python replay computes `full` and `prefix` by tracing stored column IDs. A visit is one reached column, counting repeats. `saturated` counts rows reaching k distinct columns, including those reaching k on the final visit. The fraction skipped is one minus prefix divided by full. These counts describe the sizing loop only.

![How often word queries reach the cap and how many sizing visits are skipped](visits.png)

## Controls and limits

A separate direct Clang build showed an 11.5% apparent saving on one explicit-threshold control where the changed loop never ran. That led to a second check with both sizing functions in one binary sharing the numeric kernel. In the first and second blocks of 500 queries, median savings were 26.1% and 29.0% on Crossref and 12.7% and 14.0% on Wikidata. Absolute changes on the shared-binary threshold controls stayed below 2%.

The supporting records are `direct`, `first_half` and `second_half`. Each observation in the two half-samples contains four arms in order, shared base, shared patch, separate base, separate patch. These are diagnostic experiments. The included comparison script reproduces the primary wheel protocol. Exact timings depend on the host and build. No general speed guarantee follows from the count reduction.
