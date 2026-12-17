# Embedding Compression for Dense Retrieval (IR Course Project)

We compare binary, int8 and product-quantisation (PQ) compression of dense embeddings against
BM25 and uncompressed fp32 dense retrieval on two BEIR datasets (SciFact, NFCorpus).
Encoder: `sentence-transformers/all-MiniLM-L6-v2` (384-d, L2-normalised), seed 42.

## Repository layout
- `src/` all code, `runs/` TREC run files and result JSONs, `dev_results/` dev-split tuning output,
  `significance/` significance-test output, `paper/` LaTeX source.
- `embeddings/` and `data/` are git-ignored (large). Embeddings are on Drive: **[DRIVE_LINK]**
  (download the folder into `embeddings/`), or regenerate them with step 1 below.

## Setup
    pip install -r requirements.txt

Run all commands from the repository root. Tested with Python 3.13 on Google Colab (Tesla T4).
Encoding needs a GPU for speed (it falls back to CPU, slowly); compression and evaluation run on CPU.

## Reproducing the results (in this order)

1. **Baselines** (BM25 tuned on dev, dense fp32) and the test embeddings:

        python src/run_baselines.py scifact
        python src/run_baselines.py nfcorpus

2. **Dev/tuning query embeddings** (SciFact has no dev split, so its tuning split is `train`):

        python src/embed_queries.py

3. **Tune PQ on dev only** -> `dev_results/*.json` + `compression_config.json`:

        python src/tune_compression.py scifact
        python src/tune_compression.py nfcorpus

4. **Compression on test, once per dataset** (refuses to overwrite existing run files; `--curve` also
   runs the whole dev PQ grid for the trade-off plot):

        python src/run_compression.py scifact --curve
        python src/run_compression.py nfcorpus --curve

   Ablation, queries compressed too (run files get a `_symq` suffix):

        python src/run_compression.py scifact --query-mode compressed
        python src/run_compression.py nfcorpus --query-mode compressed

5. **Significance tests** (reference = fp32; paired t-test and paired randomisation test, Holm-corrected).
   File names below assume the PQ setting chosen on dev is `pq_m48`; use the one in `compression_config.json`:

        python src/significance.py scifact runs/scifact_dense_fp32.run runs/scifact_bm25.run \
            runs/scifact_int8.run runs/scifact_binary.run runs/scifact_pq_m48.run
        python src/significance.py nfcorpus runs/nfcorpus_dense_fp32.run runs/nfcorpus_bm25.run \
            runs/nfcorpus_int8.run runs/nfcorpus_binary.run runs/nfcorpus_pq_m48.run

## Which output feeds which table/figure in the paper
| Paper item | Source |
|---|---|
| Baseline table | `runs/<dataset>_baselines.json` |
| Main results (quality, memory, latency) | `runs/<dataset>_compression.json` |
| Significance markers | `significance/<dataset>_nDCGat10.csv` |
| Ablation: query mode | `runs/<dataset>_compression_symq.json` |
| Ablation / trade-off plot: PQ subvectors | `runs/<dataset>_compression.json` (with `--curve`) + `dev_results/<dataset>_tuning.json` |
| Error analysis | `significance/<dataset>_nDCGat10_per_query.csv` |

## Settings
- BM25: `bm25s`, English stop-words and stemming; k1 and b tuned by grid search on the dev split
  (k1 in {0.6,0.9,1.2,1.5,1.8}, b in {0.4,0.6,0.75,0.9}).
- Dense: MiniLM-L6, no tuning (zero-shot). Search is exact (flat), top-100 per query.
- Metrics: nDCG@10, Recall@100, MRR@10 via `ir_measures` (`src/evaluate.py` is the single implementation).
- Test splits are run once; nothing is tuned on test.

## Compression methods (`src/compress.py`)
- **int8**: per-dimension symmetric scalar quantisation (scale fitted on the corpus).
- **binary**: 1 bit per dimension (sign), bit-packed.
- **PQ**: faiss `IndexPQ`, inner product, 8 bits per sub-vector; M chosen on dev (smallest index within
  2% relative nDCG@10 of fp32, `--tol` in `tune_compression.py`).
- Queries stay fp32 by default (asymmetric); `--query-mode compressed` compresses queries as well.

## Measurement notes
- **Memory** = bytes actually stored (codes + scales/codebooks), MB = 2^20 bytes. Reported as the total
  ratio and as a codes-only ratio (`codes_compression_ratio`): the PQ codebook is a fixed cost, so on these
  small corpora the total ratio is much lower than the codes-only ratio.
- **Latency** = median of 3 passes of single-query *search* (the neural query encoder is not included), CPU,
  single thread (`OMP_NUM_THREADS=1`, `faiss.omp_set_num_threads(1)`); CPU model is stored in the result JSON.
  int8/binary run on numpy and PQ on faiss, so compare latencies as indicative, not as a like-for-like benchmark.
- faiss may warn that PQ training has fewer points than recommended (5,183 / 3,633 vectors for 256
  centroids). This is expected on these corpora.
