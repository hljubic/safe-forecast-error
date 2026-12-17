# SAFE: Stability-Adjusted Forecast Error

Code for the paper *SAFE: Stability-Adjusted Forecast Error for Evaluating Long-Term Multivariate Time Series Forecasting Models* (H. Ljubić, Z. Krpić, T. Volarić).

SAFE evaluates a forecasting model by its mean error across repeated training runs and by how much the error varies between runs:

```
SAFE = mean error + alpha * standard deviation + beta * maximum absolute deviation from the mean
```

Lower is better. The score is computed for every dataset and forecast horizon, averaged across horizons within each dataset and then across datasets.

```python
from safe import safe_score

safe_score([0.08, 0.09, 0.10, 0.11, 0.12], alpha=0.5, beta=0.5)   # 0.1179
```

## Files

| File | What it computes |
|---|---|
| `safe.py` | SAFE score, its three components and the aggregation |
| `example.py` | Table 2, worked example |
| `mostart_1_first_place.py` | Table 4, comparisons in which the first model changes |
| `mostart_2_robustness.py` | Table 5, relative scores, one run left out, ETTh1 |
| `mostart_3_length_96.py` | Table 6, scores at input length 96 |
| `mostart_4_input_lengths.py` | Table 7, comparison of input lengths |
| `mostart_5_std_and_maxdev.py` | relationship between standard deviation and maximum deviation with five runs |
| `cg_1_scores.py` | Table 8, scores with 100 runs |
| `cg_2_heldout.py` | Table 9, model selection checked on held-out runs |
| `other_forms.py` | Table 10, the main results with four forms of the local score |
| `analysis/` | results of the scripts as CSV files |

## Running

The scripts need Python with pandas. They read the errors of the individual training runs from two public repositories, which should be cloned into this folder:

```bash
git clone https://github.com/hljubic/input-sequence-length-ltsf
git clone https://github.com/kevincoakley/measuring-deep-learning-performance
git -C measuring-deep-learning-performance checkout 77aa675c
```

The first repository contains the 3,600 runs of our conference study (`mostart_*.py`). The second contains the runs published by Coakley and Gundersen, of which 8,000 are used (`cg_*.py`). `other_forms.py` uses both. Then, for example:

```bash
python mostart_3_length_96.py
```

No models are retrained. The training code of the first case study is in the first repository.

## License

MIT, see `LICENSE`.
