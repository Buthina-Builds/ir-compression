"""Paired significance tests on per-query scores (TREC run files vs. a reference run).

    python src/significance.py scifact runs/scifact_dense_fp32.run \
        runs/scifact_bm25.run runs/scifact_int8.run runs/scifact_binary.run runs/scifact_pq_m48.run

The first run is the reference (e.g. uncompressed fp32); every other run is compared to it on
the same test queries. For each comparison we report the mean difference, win/loss/tie counts,
a paired t-test and a paired randomisation (sign-flip) test, each also with Holm correction
over all comparisons of the call. Significance markers use the Holm-adjusted randomisation p:
** p<0.01, * p<0.05, ns otherwise.

Writes significance/{dataset}_{metric}.csv and significance/{dataset}_{metric}_per_query.csv
(per-query scores of all systems, handy for the error analysis).
"""
import os
import sys
import csv
import argparse
import numpy as np
from scipy import stats
import ir_measures
from ir_measures import nDCG, R, RR

METRICS = {"nDCG@10": nDCG @ 10, "R@100": R @ 100, "RR@10": RR @ 10}
SEED = 42


def per_query_scores(qrels, run_path, measure):
    run = list(ir_measures.read_trec_run(run_path))
    return {m.query_id: m.value for m in ir_measures.iter_calc([measure], qrels, run)}


def randomisation_test(d, n_perm=100_000, seed=SEED, chunk=5000):
    """Two-sided paired randomisation test on the mean of differences d (random sign flips)."""
    d = np.asarray(d, dtype="float64")
    if not np.any(d):
        return 1.0
    rng = np.random.default_rng(seed)
    obs, n, count, done = abs(d.mean()), len(d), 0, 0
    while done < n_perm:
        b = min(chunk, n_perm - done)
        signs = rng.choice((-1.0, 1.0), size=(b, n))
        count += int((np.abs(signs @ d / n) >= obs - 1e-12).sum())
        done += b
    return (count + 1) / (n_perm + 1)


def holm(pvals):
    p = np.asarray(pvals, dtype="float64")
    order = np.argsort(p)
    adj = np.empty(len(p))
    prev = 0.0
    for rank, i in enumerate(order):
        prev = max(prev, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = prev
    return adj


def marker(p):
    return "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def compare(qrels, ref_path, other_paths, metric="nDCG@10", n_perm=100_000):
    measure = METRICS[metric]
    qids = sorted(qrels)
    ref = per_query_scores(qrels, ref_path, measure)
    x = np.array([ref.get(q, 0.0) for q in qids])          # query missing from run -> 0
    cols, rows = {"reference": x}, []
    for path in other_paths:
        s = per_query_scores(qrels, path, measure)
        y = np.array([s.get(q, 0.0) for q in qids])
        d = y - x
        t_p = 1.0 if not np.any(d) else float(stats.ttest_rel(y, x).pvalue)
        r_p = randomisation_test(d, n_perm)
        name = os.path.basename(path).replace(".run", "")
        cols[name] = y
        rows.append({"system": name, "mean": y.mean(), "ref_mean": x.mean(), "diff": d.mean(),
                     "wins": int((d > 1e-12).sum()), "losses": int((d < -1e-12).sum()),
                     "ties": int((np.abs(d) <= 1e-12).sum()), "t_p": t_p, "rand_p": r_p})
    for key, out in (("t_p", "t_p_holm"), ("rand_p", "rand_p_holm")):
        adj = holm([r[key] for r in rows])
        for r, a in zip(rows, adj):
            r[out] = float(a)
    for r in rows:
        r["marker"] = marker(r["rand_p_holm"])
    return qids, cols, rows


def main(dataset, ref, others, metric, n_perm, outdir):
    from data import load                      # imported here so compare() can be tested offline
    _, _, qrels = load(dataset, "test")
    qids, cols, rows = compare(qrels, ref, others, metric, n_perm)
    os.makedirs(outdir, exist_ok=True)
    print(f"reference: {os.path.basename(ref)}  {metric}={cols['reference'].mean():.4f}  (n={len(qids)} queries)")
    for r in rows:
        print(f"{r['system']:28s} {metric}={r['mean']:.4f} diff={r['diff']:+.4f} "
              f"W/L/T={r['wins']}/{r['losses']}/{r['ties']} t-p={r['t_p']:.4g} (Holm {r['t_p_holm']:.4g}) "
              f"rand-p={r['rand_p']:.4g} (Holm {r['rand_p_holm']:.4g}) {r['marker']}")
    base = f"{outdir}/{dataset}_{metric.replace('@', 'at')}"
    with open(base + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    with open(base + "_per_query.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["qid"] + list(cols))
        for i, q in enumerate(qids):
            w.writerow([q] + [f"{cols[c][i]:.6f}" for c in cols])
    print("saved", base + ".csv", "and", base + "_per_query.csv")


if __name__ == "__main__":
    sys.path.append("src")
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("reference_run")
    ap.add_argument("other_runs", nargs="+")
    ap.add_argument("--metric", default="nDCG@10", choices=list(METRICS))
    ap.add_argument("--n-perm", type=int, default=100_000)
    ap.add_argument("--outdir", default="significance")
    a = ap.parse_args()
    main(a.dataset, a.reference_run, a.other_runs, a.metric, a.n_perm, a.outdir)
