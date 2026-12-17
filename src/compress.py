"""Embedding compression methods for dense retrieval (Person 2).

All methods share one interface:
    m = build(method, D, query_mode="fp32", **params)   # D: (N, d) float32, L2-normalised
    scores, idx = m.search(Q, k)                        # Q: (nq, d) float32
    m.memory()                                          # dict of bytes actually stored

query_mode:
    "fp32"       -> queries stay float32, only the corpus is compressed (asymmetric)
    "compressed" -> queries go through the same compression as the corpus (symmetric)

Nothing here looks at qrels, so nothing here can be tuned on test labels.
Compression parameters that are learned (int8 scales, PQ codebooks) are fit on the
corpus embeddings only (unsupervised).
"""
import numpy as np
import faiss

SEED = 42
MB = 2 ** 20  # memory is reported in MB = 2^20 bytes


def _topk(scores, k):
    # stable sort -> deterministic tie-breaking (lower doc index first)
    idx = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    return np.take_along_axis(scores, idx, 1), idx


class FP32:
    """Reference: uncompressed float32 flat search (same as dense.search)."""
    name = "fp32"

    def __init__(self, D, query_mode="fp32"):
        self.D = np.ascontiguousarray(D, dtype="float32")
        self.query_mode = "fp32"

    def search(self, Q, k=100):
        return _topk(Q @ self.D.T, k)

    def memory(self):
        return {"codes": self.D.nbytes, "overhead": 0}


class Int8:
    """Per-dimension symmetric scalar quantisation to int8 (scale fit on corpus)."""
    name = "int8"

    def __init__(self, D, query_mode="fp32"):
        self.query_mode = query_mode
        self.scale = (np.abs(D).max(axis=0) / 127.0).astype("float32")
        self.scale[self.scale == 0] = 1.0
        self.codes = self._enc(D)

    def _enc(self, X):
        return np.clip(np.rint(X / self.scale), -127, 127).astype("int8")

    def search(self, Q, k=100):
        if self.query_mode == "compressed":
            Q = self._enc(Q).astype("float32") * self.scale  # quantise + dequantise
        # dequantise on the fly: <q, s*c> = <q*s, c>
        return _topk((Q * self.scale) @ self.codes.T.astype("float32"), k)

    def memory(self):
        return {"codes": self.codes.nbytes, "overhead": self.scale.nbytes}


class Binary:
    """1 bit per dimension (sign), bit-packed: d/8 bytes per vector.

    fp32 queries      : score = <q, sign(d)>  (asymmetric, numpy, docs unpacked on the fly)
    compressed queries: Hamming distance via faiss IndexBinaryFlat (popcount);
                        score = 1 - 2*hamming/d  (= cosine between sign vectors)
    """
    name = "binary"

    def __init__(self, D, query_mode="fp32"):
        self.query_mode = query_mode
        self.d = D.shape[1]
        self.codes = np.packbits(D > 0, axis=1)  # (N, ceil(d/8)) uint8
        if query_mode == "compressed":
            assert self.d % 8 == 0, "faiss binary index needs d % 8 == 0"
            self.index = faiss.IndexBinaryFlat(self.d)
            self.index.add(self.codes)

    def search(self, Q, k=100):
        if self.query_mode == "compressed":
            qb = np.ascontiguousarray(np.packbits(Q > 0, axis=1))
            ham, idx = self.index.search(qb, k)
            return 1.0 - 2.0 * ham.astype("float32") / self.d, idx
        bits = np.unpackbits(self.codes, axis=1)[:, :self.d].astype("float32")
        # <q, 2b-1> = 2<q,b> - sum(q)
        scores = 2.0 * (Q @ bits.T) - Q.sum(axis=1, keepdims=True)
        return _topk(scores, k)

    def memory(self):
        return {"codes": self.codes.nbytes, "overhead": 0}


class PQ:
    """Product quantisation (faiss IndexPQ, inner product, asymmetric distance)."""
    name = "pq"

    def __init__(self, D, query_mode="fp32", M=48, nbits=8):
        d = D.shape[1]
        assert d % M == 0, f"d={d} not divisible by M={M}"
        self.query_mode, self.M, self.nbits = query_mode, M, nbits
        D = np.ascontiguousarray(D, dtype="float32")
        self.index = faiss.IndexPQ(d, M, nbits, faiss.METRIC_INNER_PRODUCT)
        self.index.pq.cp.seed = SEED
        self.index.train(D)
        self.index.add(D)

    def search(self, Q, k=100):
        Q = np.ascontiguousarray(Q, dtype="float32")
        if self.query_mode == "compressed":
            Q = self.index.pq.decode(self.index.pq.compute_codes(Q))
        scores, idx = self.index.search(Q, k)
        return scores, idx

    def memory(self):
        return {"codes": faiss.vector_to_array(self.index.codes).nbytes,
                "overhead": faiss.vector_to_array(self.index.pq.centroids).nbytes}


def build(method, D, query_mode="fp32", **params):
    cls = {"fp32": FP32, "int8": Int8, "binary": Binary, "pq": PQ}[method]
    return cls(D, query_mode=query_mode, **params)


def label(method, query_mode="fp32", **params):
    """Name used for run files / result keys, e.g. int8, binary, pq_m48, pq_m48_symq."""
    s = method
    if method == "pq":
        s = f"pq_m{params['M']}" + ("" if params.get("nbits", 8) == 8 else f"b{params['nbits']}")
    return s + ("_symq" if query_mode == "compressed" and method != "fp32" else "")


def to_run(scores, idx, qids, doc_ids):
    """(scores, idx) -> {qid: {docid: score}} with strictly decreasing scores per query,
    so the rank column in the .run file agrees with any tie-breaking the evaluator uses."""
    run = {}
    for i, q in enumerate(qids):
        s = scores[i].astype("float64").copy()
        if np.any(np.diff(s) >= 0):
            s = s - 2e-6 * np.arange(len(s))
        run[q] = {doc_ids[j]: float(v) for j, v in zip(idx[i], s)}
    return run


def latency_ms(m, Q, k=100, repeats=3, warmup=5):
    """Median over `repeats` of mean single-query search time (ms).

    Measures the vector search only (single query, CPU). It does NOT include the neural
    query encoder. int8/binary(fp32 queries) run on numpy and PQ/binary(symmetric) on faiss,
    so latencies are indicative, not a like-for-like kernel benchmark."""
    import time
    n = len(Q)
    for i in range(min(warmup, n)):
        m.search(Q[i:i + 1], k)
    runs = []
    for _ in range(repeats):
        t = time.perf_counter()
        for i in range(n):
            m.search(Q[i:i + 1], k)
        runs.append((time.perf_counter() - t) / n * 1000)
    return float(np.median(runs))
