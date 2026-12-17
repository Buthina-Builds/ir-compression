"""Choose PQ settings on the DEV split only (never touches test).

    python src/tune_compression.py scifact     # tunes on train (SciFact has no dev)
    python src/tune_compression.py nfcorpus    # tunes on dev

Needs embeddings/{name}_{split}_queries.npy + _qids.txt for the tuning split
(the corpus embeddings are reused from the test files, the BEIR corpus is shared).
Writes dev_results/{name}_tuning.json and updates compression_config.json.

Selection rule (change --tol if the proposal says otherwise): the smallest PQ whose dev nDCG@10
is within TOL (relative) of the dev fp32 nDCG@10.
"""
import argparse
import json


import os
import sys
sys.path.append("src")

import evaluate
import ir_measures

import compress as C
from emb_io import load_embeddings

TUNE_SPLIT = {"scifact": "train", "nfcorpus": "dev", "fiqa": "dev"}  # same as run_baselines.py
GRID_M = [8, 16, 32, 48, 96, 192]
GRID_NBITS = [8]


def main(name, query_mode, tol, config_path="compression_config.json"):
    from data import load
    split = TUNE_SPLIT[name]
    D, Q, doc_ids, qids = load_embeddings(name, split)
    _, queries, qrels = load(name, split)
    assert qids == list(queries), "qids file order != BEIR query order"

    def ndcg(m):
        s, i = m.search(Q, 100)
        return evaluate.evaluate(qrels, C.to_run(s, i, qids, doc_ids))[ir_measures.nDCG @ 10]

    ref = ndcg(C.build("fp32", D))
    print(f"[{name}/{split}] fp32 nDCG@10 = {ref:.4f}")
    rows = []
    for method in ("int8", "binary"):
        m = C.build(method, D, query_mode)
        rows.append({"method": method, "nDCG@10": ndcg(m), "bytes": sum(m.memory().values())})
    for M in GRID_M:
        for nb in GRID_NBITS:
            m = C.build("pq", D, query_mode, M=M, nbits=nb)
            rows.append({"method": "pq", "M": M, "nbits": nb, "nDCG@10": ndcg(m),
                         "bytes": sum(m.memory().values())})
    for r in rows:
        r["rel_to_fp32"] = r["nDCG@10"] / ref
        print(f"  {C.label(r['method'], 'fp32', **{k: r[k] for k in ('M','nbits') if k in r}):10s} "
              f"nDCG@10={r['nDCG@10']:.4f} ({r['rel_to_fp32']*100:.1f}%)  {r['bytes']/C.MB:.2f} MB")

    ok = [r for r in rows if r["method"] == "pq" and r["rel_to_fp32"] >= 1 - tol]
    best = min(ok, key=lambda r: r["bytes"]) if ok else max(
        (r for r in rows if r["method"] == "pq"), key=lambda r: r["nDCG@10"])
    print(f"-> selected PQ M={best['M']} nbits={best['nbits']}"
          + ("" if ok else "  (nothing within tol, took best dev nDCG@10)"))

    os.makedirs("dev_results", exist_ok=True)
    json.dump({"dataset": name, "split": split, "query_mode": query_mode, "tol": tol,
               "fp32_dev_nDCG@10": ref, "rows": rows,
               "selected": {"M": best["M"], "nbits": best["nbits"]}},
              open(f"dev_results/{name}_tuning.json", "w"), indent=2)  # noqa: SIM115
    cfg = json.load(open(config_path)) if os.path.exists(config_path) else {}  # noqa: SIM115
    cfg[name] = {"pq": {"M": best["M"], "nbits": best["nbits"]},
                 "pq_curve": [[r["M"], r["nbits"]] for r in rows if r["method"] == "pq"]}
    json.dump(cfg, open(config_path, "w"), indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()

    ap.add_argument("name")
    ap.add_argument("--query-mode", default="fp32", choices=["fp32", "compressed"])
    ap.add_argument("--tol", type=float, default=0.02)
    a = ap.parse_args()
    main(a.name, a.query_mode, a.tol)
