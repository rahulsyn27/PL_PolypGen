#!/usr/bin/env python3
"""
Runs the Phase 1 re-run matrix and collects one CSV row per run.

Per dataset (102 runs):
  H settings : H1 on/off x H3 on/off (H2 fixed by the dataset: on for PolypGen and Fed-ISIC2019,
               off for HyperKvasir and BloodMNIST)
  Methods    : the 8 P1/P2/P3 combinations (all off = FedAvg) in every H setting,
               plus local-only in the H3-off settings only
  Seeds      : 42, 100, 999
  = 4 x 8 x 3 + 2 x 3 = 102 runs; 4 datasets = 408 runs.

Optional: --include_h2_off adds the pooled (H2 off) version of a sites dataset, as a within-dataset
control for H2 (another 102 runs per dataset).

Each run writes outputs/<dataset>/results/<run>.json and logits/<run>.npz (see main.py). This script
adds a row to results_<dataset>.csv after each run, so it can be stopped and resumed: runs whose
JSON already exists are skipped. Full output of each run goes to logs/<dataset>/<run>.log.

  python run_matrix.py --dataset polypgen
  python run_matrix.py --dataset all --dry_run
"""
import argparse
import csv
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.absolute()
sys.path.insert(0, str(PROJECT_ROOT))
from src.utils.datasets import DATASETS, dataset_kind  # noqa: E402

SEEDS = [42, 100, 999]
ALL_DATASETS = ["polypgen", "fed_isic2019", "hyperkvasir", "bloodmnist"]
SUMMARY_FIELDS = ["mean_bacc", "worst_bacc", "gap_bacc", "weighted_acc", "mean_acc", "mean_auroc", "worst_auroc",
                  "clients_scored", "excluded_class_count"]


def parse_args():
    p = argparse.ArgumentParser(description="Phase 1 re-run matrix")
    p.add_argument("--dataset", type=str, default="polypgen", help=f"One of {ALL_DATASETS}, a comma list, or 'all'")
    p.add_argument("--data_dir", type=str, default=None, help="Dataset root (only with a single dataset)")
    p.add_argument("--gpu_id", type=str, default="0", help="CUDA_VISIBLE_DEVICES for the runs")
    p.add_argument("--global_epoch", type=int, default=20)
    p.add_argument("--local_epoch", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--num_clients", type=int, default=6, help="Clients for pooled datasets")
    p.add_argument("--seeds", type=str, default=",".join(map(str, SEEDS)))
    p.add_argument("--pretrained", action="store_true", default=False)
    p.add_argument("--include_h2_off", action="store_true", default=False, help="Also run sites datasets pooled (H2 off)")
    p.add_argument("--out_dir", type=str, default="outputs")
    p.add_argument("--extra", type=str, default="", help="Extra arguments passed to main.py, e.g. \"--num_workers 4\"")
    p.add_argument("--dry_run", action="store_true", default=False, help="Check data, print the commands, run nothing")
    return p.parse_args()


def matrix(dataset: str, seeds, include_h2_off: bool):
    """List of run settings (dicts) for one dataset, in a stable order."""
    h2_values = [True] if dataset_kind(dataset) == "sites" else [False]
    if include_h2_off and dataset_kind(dataset) == "sites":
        h2_values.append(False)
    runs = []
    for h2, seed, h1, h3 in itertools.product(h2_values, seeds, [False, True], [False, True]):
        for p1, p2, p3 in itertools.product([False, True], repeat=3):
            runs.append(dict(seed=seed, H1=h1, H2=h2, H3=h3, P1=p1, P2=p2, P3=p3, local_only=False))
        if not h3:
            runs.append(dict(seed=seed, H1=h1, H2=h2, H3=h3, P1=False, P2=False, P3=False, local_only=True))
    return runs


def name_of(r):
    method = "local" if r["local_only"] else f"P{int(r['P1'])}{int(r['P2'])}{int(r['P3'])}"
    return f"seed{r['seed']}_H{int(r['H1'])}{int(r['H2'])}{int(r['H3'])}_{method}"


def method_label(r):
    if r["local_only"]:
        return "Local-only"
    parts = [n for n, on in [("P1", r["P1"]), ("P2", r["P2"]), ("P3", r["P3"])] if on]
    return "+".join(parts) if parts else "FedAvg"


def command(args, dataset, r):
    cmd = [sys.executable, str(PROJECT_ROOT / "main.py"), f"--dataset={dataset}", f"--seed={r['seed']}",
           f"--global_epoch={args.global_epoch}", f"--local_epoch={args.local_epoch}",
           f"--batch_size={args.batch_size}", f"--lr={args.lr}", f"--num_clients={args.num_clients}",
           f"--out_dir={args.out_dir}", f"--h2_feature_shift={r['H2']}"]
    if args.data_dir:
        cmd.append(f"--data_dir={args.data_dir}")
    if args.pretrained:
        cmd.append("--pretrained")
    if r["H1"]: cmd.append("--h1_label_skew")
    if r["H3"]: cmd.append("--h3_system_heterogeneity")
    if r["local_only"]: cmd.append("--local_only")
    if r["P1"]: cmd.append("--p1_fedper")
    if r["P2"]: cmd.append("--p2_fedbn")
    if r["P3"]: cmd.append("--p3_fednova")
    return cmd + args.extra.split()


def csv_row(dataset, r, record, status, duration, max_clients):
    row = {"dataset": dataset, "run_name": name_of(r), "method": method_label(r), "seed": r["seed"],
           "H1": r["H1"], "H2": r["H2"], "H3": r["H3"], "P1_fedper": r["P1"], "P2_fedbn": r["P2"],
           "P3_fednova": r["P3"], "local_only": r["local_only"], "status": status, "duration_sec": duration}
    summary = (record or {}).get("summary", {})
    for k in SUMMARY_FIELDS:
        row[k] = summary.get(k, "")
    row["js_divergence"] = (record or {}).get("js_divergence", "")
    row["bn_distance"] = (record or {}).get("bn_distance", "")
    clients = (record or {}).get("clients", [])
    for cid in range(max_clients):
        c = clients[cid] if cid < len(clients) else {}
        row[f"client_{cid+1}_bacc"] = c.get("bacc", "")
        row[f"client_{cid+1}_auroc"] = c.get("auroc", "")
        row[f"client_{cid+1}_n_test"] = c.get("n_test", "")
        row[f"client_{cid+1}_excluded"] = " ".join(map(str, c.get("excluded_classes", [])))
    return row


def fieldnames(max_clients):
    names = ["dataset", "run_name", "method", "seed", "H1", "H2", "H3", "P1_fedper", "P2_fedbn", "P3_fednova",
             "local_only", "status", "duration_sec"] + SUMMARY_FIELDS + ["js_divergence", "bn_distance"]
    for cid in range(1, max_clients + 1):
        names += [f"client_{cid}_bacc", f"client_{cid}_auroc", f"client_{cid}_n_test", f"client_{cid}_excluded"]
    return names


def run_dataset(args, dataset, env, seeds):
    runs = matrix(dataset, seeds, args.include_h2_off)
    max_clients = max(6, args.num_clients)
    print(f"\n=== {dataset}: {len(runs)} runs ({dataset_kind(dataset)} dataset) ===")

    # Load the data once first, so a wrong path fails here and not in every run
    check = [sys.executable, str(PROJECT_ROOT / "main.py"), f"--dataset={dataset}", "--check_data",
             f"--num_clients={args.num_clients}"] + ([f"--data_dir={args.data_dir}"] if args.data_dir else []) + args.extra.split()
    res = subprocess.run(check, capture_output=True, text=True, env=env)
    print(res.stdout[-3000:])
    if res.returncode != 0:
        print(f"[ERROR] Data check failed for {dataset}, nothing was run.\n{res.stderr[-1500:]}")
        return False

    log_dir = PROJECT_ROOT / "logs" / dataset
    log_dir.mkdir(parents=True, exist_ok=True)
    csv_path = PROJECT_ROOT / f"results_{dataset}.csv"
    names = fieldnames(max_clients)
    if not csv_path.exists():
        with open(csv_path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=names).writeheader()

    done = 0
    for i, r in enumerate(runs, 1):
        name = name_of(r)
        result_json = Path(args.out_dir) / dataset / "results" / f"{name}.json"
        if result_json.exists():
            done += 1
            print(f"[{i:03d}/{len(runs)}] SKIP (done): {name}")
            continue
        cmd = command(args, dataset, r)
        if args.dry_run:
            print(f"[{i:03d}/{len(runs)}] {' '.join(cmd)}")
            continue
        print(f"[{i:03d}/{len(runs)}] {name} ({method_label(r)}) ...", flush=True)
        start = time.time()
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
        duration = round(time.time() - start, 1)
        (log_dir / f"{name}.log").write_text(proc.stdout + "\n--- STDERR ---\n" + proc.stderr)
        record, status = None, "SUCCESS"
        if proc.returncode != 0:
            status = f"FAILED_EXIT_{proc.returncode}"
            print(f"  [ERROR] exit {proc.returncode}, see {log_dir / (name + '.log')}\n{proc.stderr[-600:]}")
        elif not result_json.exists():
            status = "NO_RESULT_FILE"
        else:
            record = json.loads(result_json.read_text())
            done += 1
            s = record["summary"]
            print(f"  done in {duration}s | mean bAcc {s['mean_bacc']:.2f} | worst {s['worst_bacc']:.2f} | AUROC {s['mean_auroc']:.2f}")
        with open(csv_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=names).writerow(csv_row(dataset, r, record, status, duration, max_clients))
    print(f"=== {dataset}: {done}/{len(runs)} runs have results. CSV: {csv_path} ===")
    return True


def main():
    args = parse_args()
    datasets = ALL_DATASETS if args.dataset == "all" else [d.strip() for d in args.dataset.split(",")]
    for d in datasets:
        if d not in DATASETS:
            sys.exit(f"Unknown dataset {d}. Choose from {ALL_DATASETS}.")
    if args.data_dir and len(datasets) > 1:
        sys.exit("--data_dir only works with a single dataset; use the default data/<dataset> folders otherwise.")
    seeds = [int(s) for s in args.seeds.split(",")]
    env = os.environ.copy()
    if args.gpu_id is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
    total = sum(len(matrix(d, seeds, args.include_h2_off)) for d in datasets)
    print(f"Datasets: {datasets} | seeds {seeds} | total runs: {total}")
    for d in datasets:
        run_dataset(args, d, env, seeds)


if __name__ == "__main__":
    main()
