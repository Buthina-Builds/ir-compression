# Embedding Compression for Dense Retrieval (IR Course Project)

## Setup
pip install -r requirements.txt

## Run baselines (BM25 + dense fp32)
python src/run_baselines.py scifact
python src/run_baselines.py nfcorpus

## Outputs
- runs/<dataset>_bm25.run, runs/<dataset>_dense_fp32.run (TREC run files)
- runs/<dataset>_baselines.json (nDCG@10, R@100, RR@10)
- embeddings/<dataset>_test_corpus.npy and _queries.npy, plus _doc_ids.txt and _qids.txt (same row order)

## Settings
Model: sentence-transformers/all-MiniLM-L6-v2 (L2-normalized, float32), seed 42
BM25: bm25s with English stemming; k1/b tuned on dev (SciFact: train split)

Tested with Python 3.13 on Google Colab (Tesla T4).
