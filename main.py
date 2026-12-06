#!/usr/bin/env python3
"""
One federated run: one dataset, one H setting, one method (P combination or local-only), one seed.

Writes, under --out_dir/<dataset>/:
  results/<run_name>.json   all scores (per client and per run)
  logits/<run_name>.npz     raw test logits, labels and client ids (reused by analyze_results.py
                            for bootstrap CIs, and by Phase 2 for calibration)
and prints the FINAL_* / CLIENT_* lines kept from Phase 1.
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader, Subset

CURRENT_DIR = Path(__file__).parent.absolute()
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from src.utils.datasets import DATASETS, DEFAULT_DATA_DIRS, dataset_kind, load_center_datasets, get_labels
from src.utils.models import create_model
from src.utils.heterogeneity import (
    center_label_skew_partition,
    dirichlet_partition,
    stratified_train_test_split,
    HeterogeneousClientTrainer,
)
from src.utils.metrics import client_metrics, run_summary
from src.utils.weight_packaging import package_client_weights, unpack_server_weights
from src.utils.statistical_distances import jensen_shannon_divergence, calculate_bn_distance
from src.server.fedavg import FedAvgServer
from src.server.fednova import FedNovaServer


def set_seed(seed: int, use_cuda: bool = False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if use_cuda and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        # Deterministic cuDNN kernels, so a rerun with the same seed gives the same result
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def str2bool(x) -> bool:
    return str(x).lower() in ["true", "1", "t", "yes"]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Personalized Federated Learning on multi-site data")
    parser.add_argument("--dataset", type=str, default="polypgen", choices=sorted(DATASETS), help="Dataset to run on")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--global_epoch", type=int, default=20, help="Number of communication rounds")
    parser.add_argument("--local_epoch", type=int, default=5, help="Base local training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.01, help="Learning rate")
    parser.add_argument("--momentum", type=float, default=0.9, help="SGD momentum (FedNova's normaliser accounts for it)")
    parser.add_argument("--model", type=str, default="resnet18", choices=["resnet18", "resnet34", "simplecnn"])
    parser.add_argument("--pretrained", action="store_true", default=False, help="Start from ImageNet weights (default: from scratch, as in Phase 1)")
    parser.add_argument("--data_dir", type=str, default=None, help="Path to the dataset root (default depends on --dataset)")
    parser.add_argument("--check_data", action="store_true", default=False, help="Load the data, print each client's split and exit")
    parser.add_argument("--device", type=str, default=None, help="Compute device (cuda / cpu). Defaults to cuda if available.")
    parser.add_argument("--amp", type=str2bool, default=True, help="Mixed precision on CUDA (bf16 when supported, else fp16)")
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader workers per client loader")

    # Clients and splits
    parser.add_argument("--num_clients", type=int, default=6, help="Clients for pooled datasets (sites datasets use one client per hospital)")
    parser.add_argument("--dirichlet_alpha", type=float, default=0.1, help="H1 Dirichlet concentration")
    parser.add_argument("--min_client_samples", type=int, default=20, help="Minimum images per client after the H1 split")
    parser.add_argument("--min_test_per_class", type=int, default=5, help="A class is scored in a client only with at least this many test images")
    parser.add_argument("--min_class_images", type=int, default=100, help="HyperKvasir: keep classes with at least this many images")
    parser.add_argument("--split_dir", type=str, default="splits", help="Where client splits are saved (reused, never regenerated)")
    parser.add_argument("--out_dir", type=str, default="outputs", help="Where per-run results and logits go")
    parser.add_argument("--save_logits", type=str2bool, default=True)

    # Heterogeneity switches (the problems)
    parser.add_argument("--h1_label_skew", action="store_true", default=False, help="H1: Dirichlet label skew")
    parser.add_argument("--h2_feature_shift", type=str2bool, default=None,
                        help="H2: each client keeps its own hospital. Default: on for sites datasets; pooled datasets cannot turn it on")
    parser.add_argument("--h3_system_heterogeneity", action="store_true", default=False, help="H3: 1x/2x/4x local epochs")

    # PFL fixes (the solutions)
    parser.add_argument("--p1_fedper", "--p1_fedrep", dest="p1_fedper", action="store_true", default=False,
                        help="P1: FedPer, classification head stays local (--p1_fedrep kept as an old alias)")
    parser.add_argument("--p2_fedbn", action="store_true", default=False, help="P2: FedBN, all BatchNorm layers stay local")
    parser.add_argument("--p3_fednova", action="store_true", default=False, help="P3: FedNova, step-normalised aggregation")
    parser.add_argument("--local_only", action="store_true", default=False, help="Baseline: every client trains alone, no federation")

    # Phase 1 style flags (--H1 true ...), still accepted
    for flag in ["H1", "H2", "H3", "P1", "P2", "P3"]:
        parser.add_argument(f"--{flag}", type=str2bool, default=None)

    args = parser.parse_args(argv)
    if args.H1 is not None: args.h1_label_skew = args.H1
    if args.H2 is not None: args.h2_feature_shift = args.H2
    if args.H3 is not None: args.h3_system_heterogeneity = args.H3
    if args.P1 is not None: args.p1_fedper = args.P1
    if args.P2 is not None: args.p2_fedbn = args.P2
    if args.P3 is not None: args.p3_fednova = args.P3
    if args.data_dir is None: args.data_dir = DEFAULT_DATA_DIRS[args.dataset]

    kind = dataset_kind(args.dataset)
    if args.h2_feature_shift is None:
        args.h2_feature_shift = kind == "sites"
    if kind == "pooled" and args.h2_feature_shift:
        parser.error(f"{args.dataset} has no hospitals, so H2 cannot be on.")
    if args.local_only and (args.p1_fedper or args.p2_fedbn or args.p3_fednova):
        parser.error("--local_only cannot be combined with P1/P2/P3.")
    return args


def run_name(args) -> str:
    method = "local" if args.local_only else f"P{int(args.p1_fedper)}{int(args.p2_fedbn)}{int(args.p3_fednova)}"
    h = f"H{int(args.h1_label_skew)}{int(args.h2_feature_shift)}{int(args.h3_system_heterogeneity)}"
    return f"seed{args.seed}_{h}_{method}"


def split_file(args, num_clients: int) -> Path:
    extra = f"_k{args.min_class_images}" if args.dataset == "hyperkvasir" else ""
    name = (f"c{num_clients}_seed{args.seed}_H1{int(args.h1_label_skew)}_H2{int(args.h2_feature_shift)}"
            f"_a{args.dirichlet_alpha}_min{args.min_client_samples}_t{args.min_test_per_class}{extra}.json")
    return Path(args.split_dir) / args.dataset / name


def prepare_datasets(args):
    """
    Each client's train/test split according to H1 (label skew) and H2 (feature shift).
    H2 on : client i is hospital i (sites datasets). H1 then subsamples each hospital to a Dirichlet
            label mix, so the hospital difference stays.
    H2 off: all images pooled and divided into clients: equal random piles (H1 off) or a Dirichlet
            split (H1 on).
    Splits are stratified per label inside each client, and saved to --split_dir on first use.
    Every method with the same dataset, seed and H1/H2 uses the same split (H3 does not change it),
    so runs are paired.
    """
    sources_raw, class_names = load_center_datasets(args.dataset, args.data_dir, args.min_class_images)
    source_labels_raw = [get_labels(ds) for ds in sources_raw]
    num_classes = len(class_names)

    if args.h2_feature_shift:
        num_clients = len(sources_raw)
        sources, source_labels = sources_raw, source_labels_raw
    else:
        num_clients = args.num_clients
        pooled = ConcatDataset(sources_raw) if len(sources_raw) > 1 else sources_raw[0]
        pooled_labels = np.concatenate(source_labels_raw)
        sources, source_labels = [pooled] * num_clients, [pooled_labels] * num_clients

    path = split_file(args, num_clients)
    if path.exists():
        with open(path) as f:
            saved = json.load(f)
        splits = [(c["train"], c["test"]) for c in saved["clients"]]
        print(f"Using saved split {path}")
    else:
        if args.h2_feature_shift:
            if args.h1_label_skew:
                part = center_label_skew_partition(source_labels, beta=args.dirichlet_alpha,
                                                   min_samples_per_client=args.min_client_samples, seed=args.seed)
            else:
                part = {cid: list(range(len(labels))) for cid, labels in enumerate(source_labels)}
        else:
            if args.h1_label_skew:
                part = dirichlet_partition(source_labels[0], num_clients=num_clients, beta=args.dirichlet_alpha,
                                           min_samples_per_client=args.min_client_samples, seed=args.seed)
            else:
                order = np.random.RandomState(args.seed).permutation(len(source_labels[0]))
                part = {cid: chunk.tolist() for cid, chunk in enumerate(np.array_split(order, num_clients))}
        splits = [stratified_train_test_split(part[cid], source_labels[cid], seed=args.seed,
                                              min_test_per_class=args.min_test_per_class)
                  for cid in range(num_clients)]
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {"dataset": args.dataset, "classes": class_names, "clients": []}
        for cid, (tr, te) in enumerate(splits):
            record["clients"].append({
                "train": [int(i) for i in tr], "test": [int(i) for i in te],
                "train_counts": np.bincount(source_labels[cid][tr], minlength=num_classes).tolist(),
                "test_counts": np.bincount(source_labels[cid][te], minlength=num_classes).tolist(),
            })
        with open(path, "w") as f:
            json.dump(record, f)
        print(f"Saved split {path}")

    client_train, client_test, train_label_arrays = [], [], []
    for cid, (tr, te) in enumerate(splits):
        client_train.append(Subset(sources[cid], tr))
        client_test.append(Subset(sources[cid], te))
        train_label_arrays.append(source_labels[cid][tr])
        test_counts = np.bincount(source_labels[cid][te], minlength=num_classes)
        low = [int(c) for c in np.where((test_counts > 0) & (test_counts < args.min_test_per_class))[0]]
        print(f"Client {cid+1}: train={len(tr)} test={len(te)} "
              f"train labels={np.bincount(train_label_arrays[-1], minlength=num_classes).tolist()} "
              f"test labels={test_counts.tolist()}"
              + (f"  [classes {low} have < {args.min_test_per_class} test images and are not scored]" if low else ""))

    js_divergence = jensen_shannon_divergence(train_label_arrays, num_classes=num_classes)
    return client_train, client_test, js_divergence, class_names


def collect_logits(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    logits, targets = [], []
    with torch.no_grad():
        for data, target in loader:
            logits.append(model(data.to(device)).float().cpu())
            targets.append(target)
    if not targets:
        return np.zeros((0, 1), dtype=np.float32), np.zeros(0, dtype=np.int64)
    return torch.cat(logits).numpy(), torch.cat(targets).numpy().astype(np.int64)


def main(argv=None):
    args = parse_args(argv)

    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("[WARN] CUDA requested but not available on this machine. Falling back to CPU.")
        device = torch.device("cpu")

    set_seed(args.seed, use_cuda=(device.type == "cuda"))
    name = run_name(args)
    method = "local-only" if args.local_only else f"P1={args.p1_fedper} P2={args.p2_fedbn} P3={args.p3_fednova}"
    print(f"=== Starting FL Run {name}: Dataset={args.dataset} Seed={args.seed} | H1={args.h1_label_skew} "
          f"H2={args.h2_feature_shift} H3={args.h3_system_heterogeneity} | {method} ===")

    # 1. Data
    train_datasets, test_datasets, js_div, class_names = prepare_datasets(args)
    num_clients = len(train_datasets)
    if args.check_data:
        print(f"Data check passed: {num_clients} clients, {len(class_names)} classes, JSD={js_div:.6f}")
        return None

    pin = device.type == "cuda"
    loader_kw = dict(num_workers=args.num_workers, pin_memory=pin, persistent_workers=args.num_workers > 0)
    train_loaders = [DataLoader(ds, batch_size=min(args.batch_size, max(1, len(ds))), shuffle=True, **loader_kw) for ds in train_datasets]
    test_loaders = [DataLoader(ds, batch_size=max(1, args.batch_size * 2), shuffle=False, **loader_kw) for ds in test_datasets]

    # 2. Models and server
    num_classes = len(class_names)
    global_model = create_model(args.model, args.dataset, pretrained=args.pretrained, num_classes=num_classes).to(device)
    server = FedNovaServer(global_model, momentum=args.momentum) if args.p3_fednova else FedAvgServer(global_model)
    client_models = [create_model(args.model, args.dataset, pretrained=args.pretrained, num_classes=num_classes).to(device)
                     for _ in range(num_clients)]
    for m in client_models:
        m.load_state_dict(global_model.state_dict())

    amp_dtype, scaler = None, None
    if args.amp and device.type == "cuda":
        if torch.cuda.is_bf16_supported():
            amp_dtype = torch.bfloat16
        else:
            amp_dtype = torch.float16
            scaler = torch.amp.GradScaler("cuda")

    trainer = HeterogeneousClientTrainer(base_local_epochs=args.local_epoch, seed=args.seed,
                                         enabled=args.h3_system_heterogeneity)
    criterion = nn.CrossEntropyLoss()

    # 3. Training
    for round_idx in range(1, args.global_epoch + 1):
        client_packages = []
        round_start = time.time()
        for cid in range(num_clients):
            client_start = time.time()
            model = client_models[cid]
            # New optimizer every round: momentum restarts, which FedNova's normaliser assumes
            optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum)
            train_res = trainer.train(client_id=cid, model=model, train_loader=train_loaders[cid],
                                      optimizer=optimizer, criterion=criterion, device=device,
                                      amp_dtype=amp_dtype, scaler=scaler)
            if not args.local_only:
                client_packages.append(package_client_weights(
                    model=model, client_id=cid, sample_count=len(train_datasets[cid]),
                    steps_completed=train_res["steps_completed"],
                    p1_fedrep=args.p1_fedper, p2_fedbn=args.p2_fedbn))
            print(f"  [Round {round_idx}] Client {cid+1}: epochs={train_res['effective_epochs']} "
                  f"steps={train_res['steps_completed']} loss={train_res['avg_loss']:.4f} "
                  f"time={time.time() - client_start:.1f}s", flush=True)

        if not args.local_only:
            if args.p3_fednova:
                server.aggregate(client_packages, p1_fedrep=args.p1_fedper, p2_fedbn=args.p2_fedbn)
            else:
                server.aggregate(client_packages, use_fednova=False)
            for cid in range(num_clients):
                unpack_server_weights(model=client_models[cid], server_params=server.global_model.state_dict(),
                                      p1_fedrep=args.p1_fedper, p2_fedbn=args.p2_fedbn)

        print(f"=== Round {round_idx}/{args.global_epoch} done in {time.time() - round_start:.1f}s ===", flush=True)

    # 4. Evaluation: each client scores its own final model on its own test images
    all_logits, all_labels, all_clients, clients = [], [], [], []
    for cid in range(num_clients):
        logits, y = collect_logits(client_models[cid], test_loaders[cid], device)
        clients.append(client_metrics(logits, y, args.min_test_per_class))
        all_logits.append(logits)
        all_labels.append(y)
        all_clients.append(np.full(len(y), cid, dtype=np.int64))
    summary = run_summary(clients)
    bn_distance = calculate_bn_distance(client_models)

    out = Path(args.out_dir) / args.dataset
    (out / "results").mkdir(parents=True, exist_ok=True)
    record = {
        "run_name": name, "dataset": args.dataset, "seed": args.seed,
        "H1": args.h1_label_skew, "H2": args.h2_feature_shift, "H3": args.h3_system_heterogeneity,
        "P1": args.p1_fedper, "P2": args.p2_fedbn, "P3": args.p3_fednova, "local_only": args.local_only,
        "num_clients": num_clients, "classes": class_names,
        "js_divergence": js_div, "bn_distance": bn_distance,
        "summary": summary, "clients": clients,
        "config": {k: v for k, v in vars(args).items() if k not in ["H1", "H2", "H3", "P1", "P2", "P3"]},
    }
    with open(out / "results" / f"{name}.json", "w") as f:
        json.dump(record, f, indent=1)
    if args.save_logits:
        (out / "logits").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / "logits" / f"{name}.npz", logits=np.concatenate(all_logits).astype(np.float32),
                            labels=np.concatenate(all_labels), client=np.concatenate(all_clients))

    print("\n--- EXPERIMENT RESULTS ---")
    print(f"RESULT_FILE: {out / 'results' / (name + '.json')}")
    print(f"FINAL_MEAN_BALANCED_ACCURACY: {summary['mean_bacc']:.4f}")
    print(f"FINAL_WORST_BALANCED_ACCURACY: {summary['worst_bacc']:.4f}")
    print(f"FINAL_GAP_BALANCED_ACCURACY: {summary['gap_bacc']:.4f}")
    print(f"FINAL_WEIGHTED_ACCURACY: {summary['weighted_acc']:.4f}")
    print(f"FINAL_MEAN_AUROC: {summary['mean_auroc']:.4f}")
    print(f"FINAL_JS_DIVERGENCE: {js_div:.6f}")
    print(f"FINAL_BN_DISTANCE: {bn_distance:.6f}")
    for cid, r in enumerate(clients):
        print(f"CLIENT_{cid+1}: n_test={r['n_test']} acc={r['acc']:.2f} bacc={r['bacc']:.2f} auroc={r['auroc']:.2f} "
              f"excluded_classes={r['excluded_classes']}")
    print("---------------------------\n")
    return record


if __name__ == "__main__":
    main()
