# PL_PolypGen — How to Run (Phase 1 re-run, 4 datasets)

All commands run from the repo root on the Linux GPU server. The plan behind this code is
"Phase 1 re-run Methods and dataset" (methods, datasets, run count and scoring rules).

---

## 0 · One-time setup

```bash
python3 -m venv PLenv && source PLenv/bin/activate
nvidia-smi                                   # note the CUDA version the driver supports
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121   # match your driver
pip install -r requirements.txt
python -m pytest tests -q                    # unit tests for the switches and scoring (CPU, < 1 min)
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 1 · Data

See **DATASETS.md** for downloads and `prepare_data.py`. Then check each dataset (prints every
client's train/test size and class counts, and which classes are too small to score):

```bash
python main.py --dataset polypgen --check_data
python main.py --dataset fed_isic2019 --check_data
python main.py --dataset hyperkvasir --check_data
python main.py --dataset bloodmnist --check_data
```

## 2 · What gets run

| | |
|---|---|
| Datasets | polypgen, fed_isic2019 (real hospitals, H2 on) · hyperkvasir, bloodmnist (pooled, H2 off, 6 clients) |
| H settings | H1 on/off × H3 on/off |
| Methods | FedAvg, P1, P2, P3, P1+P2, P1+P3, P2+P3, P1+P2+P3 in every setting; Local-only only with H3 off |
| Seeds | 42, 100, 999 |
| Runs | 102 per dataset, **408 total** |

P1 = FedPer (head stays local) · P2 = FedBN (all BatchNorm layers stay local) ·
P3 = FedNova (step-normalised averaging, now with the momentum correction) ·
Local-only = each client trains alone.

## 3 · Timing run first

Run one of the slowest settings (H3 on, so some clients train 4x) for 2 rounds on each dataset and
multiply up, before submitting 408 runs:

```bash
python main.py --dataset fed_isic2019 --h3_system_heterogeneity --global_epoch 2 --out_dir outputs_timing
```

Each round prints its time. A full run is 20 rounds.

## 4 · Single run

```bash
python main.py --dataset polypgen --seed 42                      # FedAvg, real hospitals
python main.py --dataset polypgen --seed 42 --p2_fedbn           # FedBN
python main.py --dataset fed_isic2019 --h1_label_skew --h3_system_heterogeneity --p1_fedper --p3_fednova
python main.py --dataset bloodmnist --h1_label_skew --local_only  # local-only baseline
```

Outputs of a run named e.g. `seed42_H110_P010` (H1 H2 H3, then P1 P2 P3, or `local`):
- `outputs/<dataset>/results/<run>.json` — every score, per client and per run
- `outputs/<dataset>/logits/<run>.npz` — raw test logits, labels, client ids (for the CIs and Phase 2 calibration)
- `splits/<dataset>/...json` — the client split, created once and reused. Commit this folder after the first runs.

## 5 · Full matrix

```bash
python run_matrix.py --dataset all            # 408 runs, or one dataset: --dataset polypgen
python run_matrix.py --dataset all --dry_run  # check data and print commands only
sbatch submit_matrix.sh                       # SLURM, all datasets
sbatch submit_matrix.sh fed_isic2019          # SLURM, one dataset per job (can run in parallel)
```

Stopping is safe: re-running skips every run whose result JSON exists. Per-dataset CSV:
`results_<dataset>.csv`; full output of each run: `logs/<dataset>/<run>.log`.

Optional: `--include_h2_off` adds a pooled (H2 off) version of PolypGen and Fed-ISIC2019 as a
within-dataset control for H2 (+102 runs each). `--pretrained` starts from ImageNet weights
(Phase 1 trained from scratch; keep the same choice for all 408 runs).

## 6 · Scoring and comparison

```bash
python analyze_results.py --out_dir outputs --out analysis
```

- Per client: **balanced accuracy** over classes with at least 5 test images (smaller classes are
  excluded and listed), plus **macro-AUROC** from the logits (no 0.5 threshold).
- Per run: **mean** (each client equal) and **worst** client balanced accuracy, their **gap**, and
  **sample-weighted accuracy**.
- Against FedAvg (and against Local-only in H3-off settings): **paired by seed**, Delta = method − baseline
  on the same test images, with a **95% bootstrap CI** (test images resampled inside each client).
- Verdict per dataset and setting: **help** if Delta > 0 on all 3 seeds and the CI is above 0, for both
  the mean and the worst client; **hurt** for the opposite; otherwise **tie**.
- Across datasets: a **win/tie/loss table** with effect sizes, split into real hospitals (H2 on) and
  pooled (H2 off). No cross-dataset significance test (4 datasets cannot reach p < 0.05).

Files: `analysis/summary.md` (readable), `summary.csv`, `win_tie_loss.csv`, `deltas_per_seed.csv`.

## 7 · Argument reference (main.py)

| Flag | Default | Description |
|---|---|---|
| `--dataset` | polypgen | polypgen, fed_isic2019, hyperkvasir, bloodmnist |
| `--data_dir` | `data/<dataset>` (`data/PolypGen`) | Dataset folder |
| `--seed` | 42 | Seed (also fixes the split) |
| `--global_epoch` / `--local_epoch` | 20 / 5 | Rounds / base local epochs |
| `--batch_size` / `--lr` / `--momentum` | 32 / 0.01 / 0.9 | SGD settings |
| `--model` | resnet18 | resnet18, resnet34, simplecnn |
| `--pretrained` | off | ImageNet weights |
| `--amp` | true | Mixed precision on CUDA (bf16 if supported, else fp16) |
| `--num_clients` | 6 | Clients for pooled datasets |
| `--dirichlet_alpha` | 0.1 | H1 strength |
| `--min_client_samples` | 20 | Minimum images per client after the H1 split |
| `--min_test_per_class` | 5 | Classes with fewer test images in a client are not scored |
| `--min_class_images` | 100 | HyperKvasir: drop classes with fewer images |
| `--h1_label_skew` / `--h3_system_heterogeneity` | off | H1 / H3 |
| `--h2_feature_shift` | on for sites datasets | `--h2_feature_shift false` pools a sites dataset |
| `--p1_fedper` (`--p1_fedrep`) / `--p2_fedbn` / `--p3_fednova` | off | P1 / P2 / P3 |
| `--local_only` | off | No federation |
| `--check_data` | off | Print the split and exit |
| `--out_dir` / `--split_dir` | outputs / splits | Where results and splits go |

## 8 · What changed from Phase 1

- Three new datasets (Fed-ISIC2019, HyperKvasir, BloodMNIST) and `prepare_data.py`.
- FedNova normalises by the momentum-aware step count (Phase 1 used the raw step count with momentum 0.9).
- Local-only baseline; P1 renamed FedPer (what it always was: the head stays local).
- H1 on pooled data no longer gives an empty client a copy of other clients' images; it redraws or stops with an error.
- Train/test split keeps at least 5 test images per class when the class has 10 or more images.
- New scores (above), result JSON + logits per run, splits saved and reused, analysis script.
- Mixed precision on GPU.

## 9 · Server Notes

```bash
cd /home/rahulr/PL_PolypGen/
source PLenv/bin/activate
rm results_matrix.csv
srun --partition=h100 --gres=gpu:1 --time=24:00:00 --pty bash -i
python3 run_matrix.py --gpu_id=0 --global_epoch=20 --local_epoch=5 --batch_size=32


tmux ls
tmux attach -t 0
tmux kill-session -t 0

rsync -avz rahulr@10.100.36.74:/home/rahulr/PL_PolypGen ~/Desktop/
```
