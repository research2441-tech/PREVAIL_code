# PREVAIL

Code for "PREVAIL: Surveillance-Anchored Label-Shift Correction and Conformal Miss-Rate Control for Prevalence-Robust Dengue Triage".

All files sit in this one folder.

## Files

| File | Contents |
|---|---|
| `prevail_core.py` | Bias-corrected temperature scaling, Bayes prior re-weighting, MLLS-EM and MAP-EM, BBSE, the conformal risk-control threshold, Brier, NLL, class-wise ECE, net benefit |
| `prevail_forecast_eval.py` | Weighted interval score and forecast evaluation |
| `prevail_experiments.py` | Delayed-label prior, prior-map fitting, the comparison methods and metrics |
| `prevail_run_all.py` | Main results over seeds, weekly NLL, block bootstrap, conformal triage, guideline engine, sensitivity, forecast-error robustness, label-shift diagnostic, decision curves |
| `prevail_full_session.py` | Every computation cell in the order it ran: data download, cohort construction, the yearly quantile LightGBM forecaster, the surveillance-anchored prior map, every experiment and every figure. Ten cells are kept only up to the line where they first failed; the cells after them repeat the corrected step. |
| `download_data.sh` | Downloads the municipal dataset into `.cache/`; the patient file is saved there by hand as `recife.parquet` |
| `result_*.csv` | The result tables that the paper reports |

## Data

- Municipal series: DATASET_MULTIMODAL_V8 (Zenodo, doi:10.5281/zenodo.22029053), read from its Hugging Face mirror `Zenodo-ML/DATASET_MULTIMODAL_V8-Brazil-Dengue-Surveillance-Nowcasting-Forecasting-2010`.
- Patient notifications: Recife open-data portal (https://dados.recife.pe.gov.br/dataset/casos-de-dengue-zika-e-chikungunya), read from the harmonised mirror `lucasddmc/recife-dengue-harmonizado` on Hugging Face. The 2023 file is absent from the source.

## Environment

Python 3.13, numpy, pandas, pyarrow, scipy, scikit-learn 1.9, statsmodels 0.15, lightgbm 4.7, matplotlib, huggingface_hub.

```
pip install numpy pandas pyarrow scipy scikit-learn statsmodels lightgbm matplotlib huggingface_hub
```

## Reproducing

Run `download_data.sh`, place `recife.parquet` in `.cache/`, set `CS_WORKDIR` to this folder, then run `prevail_full_session.py` top to bottom (the first cell copies the patient file from a local data folder; point it at `.cache/recife.parquet` instead). Intermediate files are cached in `.cache/` and figures go to `figs/`. A few figure cells try to load optional styling helpers from the environment where the work was done; outside it they print "figure helpers not loaded" and continue with default matplotlib styling. Seeds are fixed (classifier seeds 0 to 4). The forecaster refits take about 6 minutes on two CPU cores.

## Main settings

Label delay L = 8 weeks, window W = 8 weeks, horizon h = 1 week, conformal level alpha = 0.10, escalation threshold 0.10. Source 2016 to 2019, calibration 2020 to 2021, test 2022, 2024 and 2025.
