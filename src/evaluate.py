import ir_measures
from ir_measures import nDCG, R, RR

MEASURES = [nDCG@10, R@100, RR@10]


def evaluate(qrels, run):
    # qrels: {qid: {docid: rel}}, run: {qid: {docid: score}}
    return ir_measures.calc_aggregate(MEASURES, qrels, run)


def per_query(qrels, run):
    # per-query scores, used for the significance tests
    return list(ir_measures.iter_calc(MEASURES, qrels, run))


def write_run(run, path, name):
    with open(path, "w") as f:
        for qid, docs in run.items():
            ranked = sorted(docs.items(), key=lambda x: -x[1])
            for rank, (d, s) in enumerate(ranked, 1):
                f.write(f"{qid} Q0 {d} {rank} {s:.6f} {name}\n")
