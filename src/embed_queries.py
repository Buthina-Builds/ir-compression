"""Embed the dev/tuning queries (needed by tune_compression.py).

    python src/embed_queries.py

SciFact has no dev split, so its tuning queries come from `train`; NFCorpus uses `dev`.
The corpus embeddings are not recomputed: BEIR uses one corpus for all splits, and
emb_io.load_embeddings falls back to the *_test_corpus.npy files.
Requires embeddings/{name}_test_corpus.npy to exist (run src/run_baselines.py first).
"""
import os
import sys
sys.path.append("src")
import numpy as np
from sentence_transformers import SentenceTransformer
import dense
from data import load

TUNE_SPLIT = {"scifact": "train", "nfcorpus": "dev"}


def main():
    os.makedirs("embeddings", exist_ok=True)
    model = SentenceTransformer(dense.MODEL_NAME, device=dense.get_device())
    for name, split in TUNE_SPLIT.items():
        _, queries, _ = load(name, split)
        qids = list(queries)
        Q = model.encode([queries[q] for q in qids], batch_size=128,
                         normalize_embeddings=True).astype("float32")
        np.save(f"embeddings/{name}_{split}_queries.npy", Q)
        open(f"embeddings/{name}_{split}_qids.txt", "w").write("\n".join(qids))
        print(name, split, Q.shape)


if __name__ == "__main__":
    main()
