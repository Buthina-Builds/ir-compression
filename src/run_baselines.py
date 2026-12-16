import sys, itertools, json, logging
sys.path.append("src")
logging.getLogger("bm25s").setLevel(logging.WARNING)

from data import load
from evaluate import evaluate, write_run
from bm25_run import run_bm25
import dense
from ir_measures import nDCG

TUNE_SPLIT = {"scifact": "train", "nfcorpus": "dev", "fiqa": "dev"}
GRID = list(itertools.product([0.6, 0.9, 1.2, 1.5, 1.8], [0.4, 0.6, 0.75, 0.9]))

def main(name):
   
    corpus, q_dev, rel_dev = load(name, TUNE_SPLIT[name])
    scores = {p: evaluate(rel_dev, run_bm25(corpus, q_dev, *p))[nDCG@10] for p in GRID}
    best = max(scores, key=scores.get)
    print(name, "best (k1, b):", best, "dev nDCG@10:", round(scores[best], 4))

    corpus, q_test, rel_test = load(name, "test")
    bm25 = run_bm25(corpus, q_test, *best)
    write_run(bm25, f"runs/{name}_bm25.run", "bm25")

    D, Q, doc_ids, qids = dense.embed_and_save(corpus, q_test, f"{name}_test")
    dn = dense.search(Q, D, doc_ids, qids)
    write_run(dn, f"runs/{name}_dense_fp32.run", "dense_fp32")

    res = {"dataset": name, "bm25_params": best,
           "bm25": {str(k): v for k, v in evaluate(rel_test, bm25).items()},
           "dense_fp32": {str(k): v for k, v in evaluate(rel_test, dn).items()}}
    json.dump(res, open(f"runs/{name}_baselines.json", "w"), indent=2)
    print(json.dumps(res, indent=2))

if __name__ == "__main__":
    main(sys.argv[1])
