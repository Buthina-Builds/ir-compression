import os
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def text(doc):
    return (doc.get("title", "") + " " + doc["text"]).strip()


def embed_and_save(corpus, queries, name, base="embeddings", seed=42):
    os.makedirs(base, exist_ok=True)  # embeddings/ is git-ignored, so it may not exist
    torch.manual_seed(seed)
    model = SentenceTransformer(MODEL_NAME, device=get_device())
    doc_ids, qids = list(corpus), list(queries)
    D = model.encode([text(corpus[d]) for d in doc_ids], batch_size=128,
                     normalize_embeddings=True, show_progress_bar=True).astype("float32")
    Q = model.encode([queries[q] for q in qids], batch_size=128,
                     normalize_embeddings=True).astype("float32")
    np.save(f"{base}/{name}_corpus.npy", D)
    np.save(f"{base}/{name}_queries.npy", Q)
    open(f"{base}/{name}_doc_ids.txt", "w").write("\n".join(doc_ids))
    open(f"{base}/{name}_qids.txt", "w").write("\n".join(qids))
    return D, Q, doc_ids, qids


def search(Q, D, doc_ids, qids, k=100):
    sims = Q @ D.T
    top = np.argsort(-sims, axis=1)[:, :k]
    return {qids[i]: {doc_ids[j]: float(sims[i, j]) for j in top[i]}
            for i in range(len(qids))}
