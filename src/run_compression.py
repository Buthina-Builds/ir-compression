"""Run compressed retrieval on the TEST split (run this once per dataset).

    python src/run_compression.py scifact
    python src/run_compression.py nfcorpus --query-mode compressed   # if the proposal says so

Reads embeddings/{name}_test_*.npy, compresses the corpus (int8, binary, PQ), and for each method:
  - writes runs/{name}_{method}.run   (TREC format, same convention as the baselines)
  - measures nDCG@10 / R@100 / RR@10 with src/evaluate.py
  - measures memory (MB, total and codes-only ratio) and single-query search latency (ms, single thread,
    vector search only, no neural query encoding)
and saves everything to runs/{name}_compression.json.

Nothing is tuned here: PQ settings come from compression_config.json (written by
tune_compression.py on dev). Existing run files are never overwritten unless --force.
"""
import sys, json, os, argparse
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"          # must be set before numpy is imported (compress imports it)
sys.path.append("src")
import compress as C
import faiss
faiss.omp_set_num_threads(1)      # single-threaded search -> latencies are comparable and less noisy
from emb_io import load_embeddings
from evaluate import evaluate, write_run

K = 100


def env_info():
    cpu = "unknown"
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {"cpu": cpu, "threads": 1, "faiss": faiss.__version__}


def run_methods(D, Q, doc_ids, qids, qrels, specs, query_mode, runs_dir="runs", name="x",
                force=False, with_latency=True):
    results = []
    base_mb = D.nbytes / C.MB
    if not force:  # check everything first so we never half-write a test run
        for method, params in specs:
            path = f"{runs_dir}/{name}_{C.label(method, query_mode, **params)}.run"
            if method != "fp32" and os.path.exists(path):
                sys.exit(f"{path} already exists - test is run once. Use --force only if you must redo it.")
    for method, params in specs:
        lab = C.label(method, query_mode, **params)
        path = f"{runs_dir}/{name}_{lab}.run"
        m = C.build(method, D, query_mode, **params)
        scores, idx = m.search(Q, K)
        run = C.to_run(scores, idx, qids, doc_ids)
        if method != "fp32":  # fp32 reference already exists as runs/{name}_dense_fp32.run
            write_run(run, path, lab)
        met = {str(k): float(v) for k, v in evaluate(qrels, run).items()}
        mem = m.memory()
        total_mb = sum(mem.values()) / C.MB
        r = {"method": lab, "query_mode": m.query_mode, "params": params, **met,
             "corpus_codes_mb": mem["codes"] / C.MB, "overhead_mb": mem["overhead"] / C.MB,
             "total_mb": total_mb, "compression_ratio": base_mb / total_mb,
             "codes_compression_ratio": D.nbytes / mem["codes"],
             "latency_ms_per_query": C.latency_ms(m, Q, K) if with_latency else None}
        results.append(r)
        print(f"{lab:14s} nDCG@10={r['nDCG@10']:.4f} R@100={r['R@100']:.4f} RR@10={r['RR@10']:.4f} "
              f"| {total_mb:7.2f} MB (x{r['compression_ratio']:.1f}) "
              f"| {r['latency_ms_per_query'] if with_latency else float('nan'):.2f} ms/q")
    return results


def main(name, query_mode, pq_override, curve, force, config_path="compression_config.json"):
    from data import load
    D, Q, doc_ids, qids = load_embeddings(name, "test")
    _, queries, qrels = load(name, "test")
    assert qids == list(queries), "qids file order != BEIR query order"

    pqs = []
    if pq_override:
        pqs = [tuple(map(int, p.split(","))) for p in pq_override]
    elif os.path.exists(config_path) and name in json.load(open(config_path)):
        c = json.load(open(config_path))[name]
        pqs = [(c["pq"]["M"], c["pq"]["nbits"])]
        if curve:
            pqs = [tuple(x) for x in c["pq_curve"]]
    else:
        sys.exit("No PQ config. Run src/tune_compression.py first (dev only) or pass --pq M,nbits")

    specs = [("fp32", {}), ("int8", {}), ("binary", {})] + \
            [("pq", {"M": M, "nbits": nb}) for M, nb in pqs]
    res = run_methods(D, Q, doc_ids, qids, qrels, specs, query_mode, name=name, force=force)

    ref = res[0]  # fp32 sanity check against Person 1's baseline
    bp = f"runs/{name}_baselines.json"
    if os.path.exists(bp):
        b = json.load(open(bp))["dense_fp32"]
        print(f"sanity: fp32 nDCG@10 here {ref['nDCG@10']:.4f} vs baselines.json {b['nDCG@10']:.4f}")
        assert abs(ref["nDCG@10"] - b["nDCG@10"]) < 1e-3, "fp32 does not reproduce the baseline!"
    out = f"runs/{name}_compression{'_symq' if query_mode == 'compressed' else ''}.json"
    json.dump({"dataset": name, "query_mode": query_mode, "k": K, "env": env_info(), "results": res},
              open(out, "w"), indent=2)
    print("saved", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--query-mode", default="fp32", choices=["fp32", "compressed"])
    ap.add_argument("--pq", action="append", help="override PQ as M,nbits (repeatable)")
    ap.add_argument("--curve", action="store_true", help="also run the whole dev PQ grid (for the trade-off plot)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    main(a.name, a.query_mode, a.pq, a.curve, a.force)
