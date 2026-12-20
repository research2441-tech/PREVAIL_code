#!/usr/bin/env bash
# Downloads the municipal dataset used by prevail_full_session.py into .cache/
set -e
mkdir -p .cache && cd .cache
BASE=https://huggingface.co/datasets/Zenodo-ML/DATASET_MULTIMODAL_V8-Brazil-Dengue-Surveillance-Nowcasting-Forecasting-2010/resolve/main
curl -sSL -o v8_bench.parquet "$BASE/dataset_benchmark_v1.parquet"
curl -sSL -o v8_full.parquet "$BASE/dataset_multimodal_v8.parquet"
# Patient notifications: download the parquet file of the Hugging Face dataset
# lucasddmc/recife-dengue-harmonizado (a harmonised copy of the Recife open-data files)
# and save it here as recife.parquet.
ls -la
