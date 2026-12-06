#!/usr/bin/env python3
"""
Compare methods the way the plan says (sections 8-9 of "Phase 1 re-run Methods and dataset"):

1. Paired by seed: for every dataset, H setting and seed, Delta = method - baseline, using the same
   test images (all methods share the split for a given dataset, seed and H1/H2).
   Baselines: FedAvg (all settings) and Local-only (H3-off settings).
2. Uncertainty: 95% bootstrap CI of the seed-averaged Delta. Each bootstrap draw resamples the test
   images inside every client (stratified by class) for every seed, scores both runs on the same
   draw, and averages Delta over seeds.
3. Verdict per score (mean and worst-client balanced accuracy):
   help = Delta > 0 on every seed and CI above 0; hurt = the opposite; otherwise tie.
   Overall verdict: help if both scores help, hurt if either hurts and none helps, else tie/mixed.
4. Across datasets: no significance test (4 datasets cannot reach p < 0.05). A win/tie/loss table
   with effect sizes instead.

Outputs (in --out):
  deltas_per_seed.csv    one row per dataset x setting x method x seed
  summary.csv            one row per dataset x setting x method x baseline, with CIs and verdicts
  win_tie_loss.csv       per method and baseline: help/tie/hurt counts over dataset x setting
  summary.md             readable tables

  python analyze_results.py --out_dir outputs --out analysis
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.utils.metrics import scored_classes


def method_label(r):
    if r["local_only"]:
        return "Local-only"
    parts = [n for n in ["P1", "P2", "P3"] if r[n]]
    return "+".join(parts) if parts else "FedAvg"


def setting_label(r):
    return f"H1={'on' if r['H1'] else 'off'} H2={'on' if r['H2'] else 'off'} H3={'on' if r['H3'] else 'off'}"


def load_runs(out_dir: Path):
    runs = []
    for res in sorted(out_dir.glob("*/results/*.json")):
        r = json.loads(res.read_text())
        logit_file = res.parent.parent / "logits" / f"{r['run_name']}.npz"
        r["_logits"] = logit_file if logit_file.exists() else None
        r["method"] = method_label(r)
        r["setting"] = setting_label(r)
        runs.append(r)
    return runs


def load_preds(path: Path):
    z = np.load(path)
    return z["logits"].argmax(axis=1), z["labels"], z["client"]


def make_draws(y, client, n_boot, rng, min_test):
    """
    Stratified resampling inside each client. Only classes that are scored (>= min_test test images)
    affect balanced accuracy, so only those are resampled: {client: {class: (n_boot, n_class) indices}}.
    """
    draws = {}
    for c in np.unique(client):
        in_client = client == c
        draws[c] = {}
        for k in scored_classes(y[in_client], min_test):
            idx = np.where(in_client & (y == k))[0]
            draws[c][k] = idx[rng.integers(0, len(idx), size=(n_boot, len(idx)))]
    return draws


def bootstrap_scores(pred, y, draws, n_boot):
    """Mean and worst-client balanced accuracy (in %) for every bootstrap draw, vectorised."""
    correct = (pred == y).astype(float)
    per_client = []
    for c, classes in draws.items():
        if not classes:
            continue
        recalls = [correct[idx].mean(axis=1) for idx in classes.values()]
        per_client.append(np.mean(recalls, axis=0) * 100.0)
    if not per_client:
        nan = np.full(n_boot, np.nan)
        return nan, nan
    per_client = np.vstack(per_client)
    return per_client.mean(axis=0), per_client.min(axis=0)


def verdict(per_seed, lo, hi):
    if len(per_seed) and np.all(per_seed > 0) and lo > 0:
        return "help"
    if len(per_seed) and np.all(per_seed < 0) and hi < 0:
        return "hurt"
    return "tie"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--out", default="analysis")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--min_test_per_class", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    runs = load_runs(Path(args.out_dir))
    if not runs:
        raise SystemExit(f"No results found under {args.out_dir}/*/results/")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # index: (dataset, setting) -> method -> seed -> run
    table = defaultdict(lambda: defaultdict(dict))
    for r in runs:
        table[(r["dataset"], r["setting"])][r["method"]][r["seed"]] = r

    seed_rows, summary_rows = [], []
    for (dataset, setting), by_method in sorted(table.items()):
        for baseline in ["FedAvg", "Local-only"]:
            if baseline not in by_method:
                continue
            base_runs = by_method[baseline]
            for method, by_seed in sorted(by_method.items()):
                if method == baseline:
                    continue
                seeds = sorted(set(by_seed) & set(base_runs))
                if not seeds:
                    continue
                d_mean, d_worst, d_auc, boot_mean, boot_worst = [], [], [], [], []
                for s in seeds:
                    m, b = by_seed[s], base_runs[s]
                    dm = m["summary"]["mean_bacc"] - b["summary"]["mean_bacc"]
                    dw = m["summary"]["worst_bacc"] - b["summary"]["worst_bacc"]
                    da = m["summary"]["mean_auroc"] - b["summary"]["mean_auroc"]
                    d_mean.append(dm); d_worst.append(dw); d_auc.append(da)
                    seed_rows.append(dict(dataset=dataset, setting=setting, method=method, baseline=baseline, seed=s,
                                          delta_mean_bacc=round(dm, 3), delta_worst_bacc=round(dw, 3),
                                          delta_mean_auroc=round(da, 3)))
                    if m["_logits"] is not None and b["_logits"] is not None and args.n_boot > 0:
                        pm, y, c = load_preds(m["_logits"])
                        pb, yb, cb = load_preds(b["_logits"])
                        if not (np.array_equal(y, yb) and np.array_equal(c, cb)):
                            print(f"[WARN] {dataset} {setting} seed {s}: {method} and {baseline} were tested on different images; no CI")
                            continue
                        draws = make_draws(y, c, args.n_boot, rng, args.min_test_per_class)
                        mm, mw = bootstrap_scores(pm, y, draws, args.n_boot)
                        bm, bw = bootstrap_scores(pb, y, draws, args.n_boot)
                        boot_mean.append(mm - bm); boot_worst.append(mw - bw)
                d_mean, d_worst = np.array(d_mean), np.array(d_worst)
                if boot_mean and len(boot_mean) == len(seeds):
                    bmean = np.nanmean(np.vstack(boot_mean), axis=0)
                    bworst = np.nanmean(np.vstack(boot_worst), axis=0)
                    ci_m = np.nanpercentile(bmean, [2.5, 97.5])
                    ci_w = np.nanpercentile(bworst, [2.5, 97.5])
                else:
                    ci_m = ci_w = np.array([np.nan, np.nan])
                v_m = verdict(d_mean, *ci_m)
                v_w = verdict(d_worst, *ci_w)
                if v_m == "help" and v_w == "help":
                    overall = "help"
                elif "hurt" in (v_m, v_w) and "help" not in (v_m, v_w):
                    overall = "hurt"
                elif "help" in (v_m, v_w) and "hurt" in (v_m, v_w):
                    overall = "mixed"
                else:
                    overall = "tie"
                summary_rows.append(dict(
                    dataset=dataset, setting=setting, method=method, baseline=baseline, n_seeds=len(seeds),
                    delta_mean_bacc=round(d_mean.mean(), 2), delta_mean_min=round(d_mean.min(), 2),
                    delta_mean_max=round(d_mean.max(), 2), ci_mean_lo=round(ci_m[0], 2), ci_mean_hi=round(ci_m[1], 2),
                    verdict_mean=v_m,
                    delta_worst_bacc=round(d_worst.mean(), 2), delta_worst_min=round(d_worst.min(), 2),
                    delta_worst_max=round(d_worst.max(), 2), ci_worst_lo=round(ci_w[0], 2), ci_worst_hi=round(ci_w[1], 2),
                    verdict_worst=v_w,
                    delta_mean_auroc=round(float(np.nanmean(d_auc)), 2),
                    verdict=overall))

    def write(name, rows):
        if not rows:
            return
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    write("deltas_per_seed.csv", seed_rows)
    write("summary.csv", summary_rows)

    # Win/tie/loss across dataset x setting, split by real hospitals (H2 on) and pooled (H2 off)
    wtl = defaultdict(lambda: defaultdict(int))
    for r in summary_rows:
        group = "H2 on (real hospitals)" if "H2=on" in r["setting"] else "H2 off (pooled)"
        for g in [group, "all"]:
            key = (r["method"], r["baseline"], g)
            wtl[key][r["verdict"]] += 1
            wtl[key]["sum_delta_mean"] += r["delta_mean_bacc"]
            wtl[key]["sum_delta_worst"] += r["delta_worst_bacc"]
            wtl[key]["n"] += 1
    wtl_rows = []
    for (method, baseline, group), c in sorted(wtl.items()):
        wtl_rows.append(dict(method=method, baseline=baseline, group=group, help=c["help"], tie=c["tie"],
                             hurt=c["hurt"], mixed=c["mixed"], settings=c["n"],
                             avg_delta_mean_bacc=round(c["sum_delta_mean"] / c["n"], 2),
                             avg_delta_worst_bacc=round(c["sum_delta_worst"] / c["n"], 2)))
    write("win_tie_loss.csv", wtl_rows)

    # Readable markdown
    lines = ["# Phase 1 re-run results", "",
             "Delta = method minus baseline in balanced-accuracy points, averaged over seeds; [CI] is the 95% bootstrap interval.",
             "help/hurt need the same sign on every seed and a CI that excludes 0, for the mean and the worst client.", ""]
    for (dataset, setting) in sorted({(r["dataset"], r["setting"]) for r in summary_rows}):
        lines += [f"## {dataset}, {setting}", "",
                  "| Method | vs | Δ mean bAcc [CI] | Δ worst bAcc [CI] | Δ AUROC | Verdict |",
                  "|---|---|---|---|---|---|"]
        for r in summary_rows:
            if r["dataset"] == dataset and r["setting"] == setting:
                lines.append(f"| {r['method']} | {r['baseline']} | {r['delta_mean_bacc']:+.2f} [{r['ci_mean_lo']:+.2f}, {r['ci_mean_hi']:+.2f}] "
                             f"| {r['delta_worst_bacc']:+.2f} [{r['ci_worst_lo']:+.2f}, {r['ci_worst_hi']:+.2f}] "
                             f"| {r['delta_mean_auroc']:+.2f} | {r['verdict']} |")
        lines.append("")
    lines += ["## Win / tie / loss across datasets and settings", "",
              "| Method | vs | Group | help | tie | hurt | mixed | avg Δ mean | avg Δ worst |", "|---|---|---|---|---|---|---|---|---|"]
    for r in wtl_rows:
        lines.append(f"| {r['method']} | {r['baseline']} | {r['group']} | {r['help']} | {r['tie']} | {r['hurt']} | {r['mixed']} "
                     f"| {r['avg_delta_mean_bacc']:+.2f} | {r['avg_delta_worst_bacc']:+.2f} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print(f"{len(runs)} runs read. Wrote {out}/summary.csv, win_tie_loss.csv, deltas_per_seed.csv, summary.md")


if __name__ == "__main__":
    main()
