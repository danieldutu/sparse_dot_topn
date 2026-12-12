# Row boundaries after exact cancellation

[Base](https://github.com/ing-bank/sparse_dot_topn/commit/ed0bb35356b0624dc22dfb433b23309e27678f9f) · [Patch](https://github.com/danieldutu/sparse_dot_topn/commit/a6da3a165b25857ca1c0810c708ac5f18a5db12b) · [Measurements](metrics.json)

## What is counted

The structural pass reserves a slot for each distinct column reached in a row. A sum of zero needs no stored entry. A CSR row ends at the running count of stored entries.

![Matrix example and row pointers](example.png)

The OpenMP example below uses the three-row input from the regression test. The first row disappears. In the last row, the source and destination overlap in two slots. Each move preserves the order of the surviving entries.

![Overlapping moves in the parallel output buffer](packing.png)

## Reproduce the checks

Use Python 3.12 with NumPy and SciPy. Build the two revisions separately using the project's wheel build, with OpenMP enabled and architecture-specific flags disabled on both. Unpack each wheel into its own directory named `base/pkg` or `pr/pkg` next to these scripts. For example, use `python -m zipfile -e path/to/base.whl base/pkg`. Run from this directory on a system with Unix shared libraries.

```sh
export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE
PYTHONPATH=base/pkg python exact.py base
PYTHONPATH=pr/pkg python exact.py pr
PYTHONPATH=pr/pkg python validate.py
PYTHONPATH=pr/pkg python time_pairs.py
PYTHONPATH=pr/pkg python time_pairs.py --aa
python figures.py metrics.json plots
```

The timing commands write `times.json` and `aa.json`. The last command requires librsvg's `rsvg-convert` and redraws the figures from the recorded data. To check a serial-only extension, run `validate.py` against that build instead. Run pytest in each revision against its own built extension. In addition, run the patch's `tests/test_api.py -k cancelled_sums` against the base extension to reproduce the 16 failures with OpenMP.

**Enumeration.** For each of the 81 possible left operands and 81 right operands, compare the CSR row pointers to a dense float64 product converted to CSR. All sums are small exact integers. Boolean matrix multiplication counts structurally reachable positions. Subtract the number of nonzero output cells to count cancellations. On the base, only the row pointers are checked. On the patch, also check array lengths, absence of explicit output zeros and all represented values. Each array in `base_counts`, `exact.sp_matmul` and `exact.shortcut` holds the number of incorrect and correct products, respectively, indexed by cancellation count. The two functions exercise the same matrix pairs.

![Counts of incorrect products by cancellation count](exhaustive.png)

**Stress cases.** The 256 cases combine seeded draws and repeated edge fixtures. They include unsorted columns, duplicate coordinates, stored zeros and empty outputs. Values are small integers represented in int32, int64, float32 or float64. The reference is SciPy CSR multiplication cross-checked against dense int64 multiplication. The two affected entry points must agree on row pointers, column order and value bytes for both requested index widths. A separate sorted control compares dense values only. Thread counts are API requests. The structural OpenMP pass uses the default team.

## Read the timing controls

Measurements used an Apple M5 Pro, Apple clang 21, Python 3.12.16, NumPy 2.2.6 and SciPy 1.18.1. The wheels used the same compiler settings and OpenMP runtime. The Python wrapper loads each compiled core in the same interpreter. All input generation and comparison to SciPy happen outside the timer.

| Input | Rows of A | Entries per row of A | Entries per row of B | Calls per timed block |
| --- | ---: | ---: | ---: | ---: |
| Short | 32,768 | 2 | 2 | 48 |
| Medium | 8,192 | 8 | 16 | 8 |
| Long | 2,048 | 16 | 128 | 3 |

Both matrices have positive float32 data. A has 512 columns and B has 2,048. Column draws use replacement. Each run discards two warm-up pairs and keeps 20 pairs in alternating order. Each pair in `ms` records per-call elapsed milliseconds in base, patch order. The plot uses the median and quartiles of the 20 individual ratios, with equal time at 1. The whiskers describe variability within a run. They are not confidence intervals.

![Paired timings and identical implementation control](controls.png)

The plot includes both full runs (`trial1`, `trial2`) and a subsequent control (`aa`) that invokes the base twice. The short pilot (`brief`, available with `--brief`) used 8, 3 and 1 calls per block. The repeated three-row cancellation example uses 16,384 copies of the input rows and records individual patch times only. The original implementation gives the wrong row pointers there.

Median changes depend on the run. In particular, the four-thread long case moved from 1.216× to 0.964×. The four-thread medium case took longer in both trials, with substantial dispersion. These single-host measurements cannot establish performance parity.
