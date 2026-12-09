# When Does Attention Help? Transformer-Based Multi-Horizon Forecasting of ED Patient Arrivals

**DATA 612: Deep Learning, Final Project, University of Maryland, College Park (Fall 2026)**
Anshu Sudini and Jeevana Gogineni

We forecast the number of emergency department arrivals for each of the next 24 hours from the previous week of hourly data, and compare an encoder-only Transformer with seasonal-naive, linear, hour x weekday average and LSTM models on the UIHC ED dataset (41,640 hourly records, July 2013 to March 2018).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1hwuSHtLU6UVOBtLCb2xMYy9fnE7FsrlX?usp=sharing)

## Main result (test set, patients per hour, lower is better)

| Model | MAE | RMSE | MAE busy hours | MAE holidays |
|---|---|---|---|---|
| Seasonal-naive weekly (t-168) | 2.780 | 3.633 | 4.506 | 2.938 |
| Linear, L = 168 (all covariates) | 2.081 | 2.688 | 4.246 | **2.035** |
| Hour x weekday mean | 2.049 | 2.653 | 4.314 | 2.326 |
| LSTM (ours, 3 seeds) | **2.039 ± 0.001** | **2.637 ± 0.002** | 4.168 | 2.161 |
| Transformer (ours, 3 seeds) | 2.047 ± 0.001 | 2.647 ± 0.005 | **4.164** | 2.232 |

Both deep models beat every baseline, but only by a small margin over the hour x weekday average. The Transformer helps most on busy hours. The full table is in the report and in `expected_results.json`.

## Repository contents

| Path | What it is |
|---|---|
| `DATA612_ED_Arrivals_Forecasting.ipynb` | The whole project in one notebook: data checks, EDA, baselines, LSTM and Transformer, tuning, RQ2 and RQ3 ablations, 3 seeds, one-time test evaluation, error analysis and all figures. Saved with the outputs of our full Colab run. |
| `run_pipeline.py` | Automated pipeline. Runs the notebook top to bottom in a fresh folder and checks the results against the report. |
| `reproduce.sh` | Creates a virtual environment, installs the requirements and calls `run_pipeline.py`. |
| `scripts/check_results.py` | Compares a run's test results with `expected_results.json` (the numbers in our report). |
| `scripts/noise_floor.py` | Poisson noise-floor check from Section 6.7 of the report (how low the error could possibly go). |
| `expected_results.json` | Test numbers from our report, with tolerances. |
| `data/uihc_ed_arrivals.csv` | The dataset, converted from the `fastTS` R package to CSV. |
| `requirements.txt` | Python dependencies. |

## 1. Environment setup

**Option A: Google Colab (what we used, recommended).** Open the Colab link above, choose *Runtime > Change runtime type > T4 GPU*. Colab already has TensorFlow, pandas and matplotlib; the notebook installs `pyreadr` itself.

**Option B: your own machine (Linux or macOS, Python 3.10 to 3.13).**

```bash
git clone https://github.com/REPLACE-WITH-YOUR-USERNAME/DATA612-ED-Arrivals-Forecasting.git
cd DATA612-ED-Arrivals-Forecasting
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

A GPU is strongly recommended for the full run. TensorFlow uses it automatically if CUDA is set up.

## 2. Data

The data is the `uihc_ed_arrivals` dataset from the `fastTS` R package (Peterson and contributors), hourly arrivals at the University of Iowa Hospitals and Clinics ED.

* A CSV copy is already included in `data/uihc_ed_arrivals.csv` (41,640 rows, SHA-256 `3226f3d56a729bf960c5f0b895181891be3aabf0ed5e411fcb91a5df43d62ea8`).
* If that file is missing, the notebook downloads the original `.RData` file from `https://raw.githubusercontent.com/cran/fastTS/master/data/uihc_ed_arrivals.RData` and converts it with `pyreadr`.

No other preparation is needed. Cleaning, features, the chronological 70/15/15 split, train-only scaling and the sliding windows all happen inside the notebook, followed by 8 automated leakage checks.

## 3. Run the pipeline

**Full reproduction (all experiments and the test evaluation):**

```bash
bash reproduce.sh
# or, inside an environment that already has the requirements:
python run_pipeline.py
```

**Quick smoke test (checks that everything runs, about 10 minutes on a 2-core CPU):**

```bash
bash reproduce.sh --quick
```

**In Colab**, run these in a new notebook cell (GPU runtime):

```
!git clone https://github.com/REPLACE-WITH-YOUR-USERNAME/DATA612-ED-Arrivals-Forecasting.git
%cd DATA612-ED-Arrivals-Forecasting
!pip install -q pyreadr
!python run_pipeline.py
```

What the pipeline does:

1. Creates a fresh output folder, `outputs/full_run` (or `outputs/quick_run`). It refuses to reuse a folder that is not empty, so each run scores the test set exactly once.
2. Copies the dataset into it.
3. Executes the notebook with the test evaluation switched on (`ED_RUN_TEST=1`). Every training run is logged to `results/val_results.csv` and `results/test_results.csv`.
4. Saves the executed notebook (`executed_notebook.ipynb`), every results table and every figure.
5. Runs `scripts/noise_floor.py` (saved to `results/noise_floor.txt`) and then `scripts/check_results.py`, which prints PASS or FAIL for each reported number and exits with an error if any check fails.

**Run time.** The full run does 62 validation training runs (sections A to E: tuning, ablations and 3 seeds), then retrains the 6 final models (2 models x 3 seeds) for the test evaluation and 2 more for the training curves. On a Colab T4 GPU each LSTM run takes about 35 seconds and each Transformer run about 2 to 3 minutes. On a CPU the Transformer runs are much slower.

**What counts as reproduced.** The baselines are deterministic, so they must match the report to 3 decimals. The LSTM and Transformer are seeded (seeds 0, 1, 2), but GPU kernels and TensorFlow versions can change the last digits, so they are checked within ±0.015 MAE/RMSE (±0.10 for the busy and holiday subsets). The quick mode trains for only 2 epochs, so it checks the baselines exactly and only checks that the deep models ran.

## 4. Outputs

After a run, `outputs/<run>/` contains:

* `results/baselines_val.csv`, `results/val_results.csv` (every validation run with its settings, epochs and metrics)
* `results/test_results.csv` (per-seed test runs), `results/test_results_table.csv`, `results/test_headline_table.csv` (the table in the report)
* `results/test_predictions.npz` (all test forecasts)
* `results/noise_floor.txt` (Poisson noise-floor check)
* `figures/` (every figure in the report)
* `executed_notebook.ipynb`

## 5. Running the notebook by hand

You can also open `DATA612_ED_Arrivals_Forecasting.ipynb` and click *Run all*. In Colab it saves to `MyDrive/DATA612_ED_project`, and on your own machine to `./outputs`. Each experiment section has a flag (`RUN_A` to `RUN_E`), and runs that are already in the log are skipped, so you can stop and continue later. The test evaluation (`RUN_TEST`) is off by default when you click through the notebook, because the test set should only be scored once. The pipeline turns it on in a fresh folder.

Environment variables used by the notebook:

| Variable | Default | Meaning |
|---|---|---|
| `ED_OUT_DIR` | Drive folder in Colab, `./outputs` elsewhere | where data, results and figures go |
| `ED_RUN_TEST` | `0` | `1` = run the one-time test evaluation |
| `ED_QUICK` | `0` | `1` = smoke test (2 epochs, every 8th training window, 1 config per grid) |

## 6. References for the code

* Encoder block adapted from the Keras example "Timeseries classification with a Transformer model": https://keras.io/examples/timeseries/timeseries_classification_transformer/
* Windowing based on the TensorFlow tutorial "Time series forecasting": https://www.tensorflow.org/tutorials/structured_data/time_series
* Dataset: https://rdrr.io/cran/fastTS/man/uihc_ed_arrivals.html
