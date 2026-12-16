import numpy as np

def read_ids(path):
    return open(path).read().split("\n")

def load_embeddings(name, split="test", base="embeddings"):
    """Returns D, Q, doc_ids, qids for `split`.
    Corpus file is {name}_{split}_corpus.npy; if missing we fall back to the test corpus
    (BEIR uses the same corpus for every split, only the queries differ)."""
    try:
        D = np.load(f"{base}/{name}_{split}_corpus.npy")
        doc_ids = read_ids(f"{base}/{name}_{split}_doc_ids.txt")
    except FileNotFoundError:
        print(f"[note] {name}_{split}_corpus.npy not found -> using {name}_test corpus "
              f"(same BEIR corpus; only queries differ)")
        D = np.load(f"{base}/{name}_test_corpus.npy")
        doc_ids = read_ids(f"{base}/{name}_test_doc_ids.txt")
    Q = np.load(f"{base}/{name}_{split}_queries.npy")
    qids = read_ids(f"{base}/{name}_{split}_qids.txt")
    assert len(doc_ids) == len(D) and len(qids) == len(Q), "ids/embeddings row mismatch"
    return D.astype("float32"), Q.astype("float32"), doc_ids, qids
