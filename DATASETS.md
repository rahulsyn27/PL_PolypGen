# Datasets for the Phase 1 re-run

Four datasets, all used as image classification. Run every command from the repo root on the Linux
server. Raw downloads can go anywhere; `data/raw/` is used below and is git-ignored.

| Dataset | Clients | Classes | Size to download | Folder main.py reads |
|---|---|---|---|---|
| PolypGen | 6 real hospitals | 2 (polyp / no polyp) | already on the server | `data/PolypGen` |
| Fed-ISIC2019 | 6 real hospitals (FLamby split) | 8 | about 9.8 GB | `data/fed_isic2019` |
| HyperKvasir (labelled images) | pooled, split into 6 | 23 (small ones dropped, see below) | several GB | `data/hyperkvasir` |
| BloodMNIST | pooled, split into 6 | 8 | about 60 MB at 64 px | `data/bloodmnist` |

`prepare_data.py` resizes every image once and saves it as `images.npy`, so the 408 runs do not
decode JPEGs again and again. After preparing, check each dataset:

```bash
python main.py --dataset <name> --check_data
```

---

## 1. PolypGen (no change)

Synapse `syn26376615` (PolypGen2021_MultiCenterData_v3), unzipped so that
`data/PolypGen/data_C1/images_C1/` ... `data_C6/` exist. See RUN.md. No preparation step.

---

## 2. Fed-ISIC2019

The images come from the ISIC 2019 challenge. The assignment of images to the 6 hospitals comes from
FLamby (Owkin's federated benchmark), which ships it as one CSV file.

1. Accept the ISIC licence (CC BY-NC) at https://challenge.isic-archive.com/data/ (2019 section).
2. Download the training images (about 9.8 GB) and unzip:
   ```bash
   mkdir -p data/raw/isic2019 && cd data/raw/isic2019
   wget https://isic-archive.s3.amazonaws.com/challenges/2019/ISIC_2019_Training_Input.zip
   unzip -q ISIC_2019_Training_Input.zip      # creates ISIC_2019_Training_Input/
   ```
3. Download FLamby's hospital split file into the same folder:
   ```bash
   wget -O train_test_split https://raw.githubusercontent.com/owkin/FLamby/main/flamby/datasets/fed_isic2019/dataset_creation_scripts/train_test_split
   cd ../../..
   ```
   It lists 23,247 images with their class (`target`, 0-7) and hospital (`center`, 0-5).
   FLamby's own train/test column is ignored; main.py makes its own split inside each hospital.
4. Prepare (resizes to 224 x 224 with a centre crop; takes a while, uses all CPU cores):
   ```bash
   python prepare_data.py fed_isic2019 --raw_dir data/raw/isic2019
   ```

Expected: 23,247 images; images per hospital 12,413 / 3,954 / 3,363 / 2,259 / 819 / 439.
Classes: MEL, NV, BCC, AK, BKL, DF, VASC, SCC.

Cite: ISIC 2019 (Tschandl et al. 2018, Codella et al. 2017, Combalia et al. 2019) and FLamby
(Ogier du Terrail et al., NeurIPS 2022 Datasets and Benchmarks).

---

## 3. HyperKvasir (labelled images)

From Simula, Norway (Bærum Hospital). Licence CC BY 4.0.

1. Download the labelled images (several GB) from https://datasets.simula.no/hyper-kvasir/
   (file `hyper-kvasir-labeled-images.zip`), or directly:
   ```bash
   mkdir -p data/raw && cd data/raw
   wget https://datasets.simula.no/downloads/hyper-kvasir/hyper-kvasir-labeled-images.zip
   unzip -q hyper-kvasir-labeled-images.zip   # creates labeled-images/
   cd ../..
   ```
   Folder layout: `labeled-images/<lower|upper>-gi-tract/<category>/<class>/*.jpg`. The class is the
   last folder name.
2. Prepare (keeps all 23 classes on disk):
   ```bash
   python prepare_data.py hyperkvasir --raw_dir data/raw/labeled-images
   ```
3. Small classes: main.py keeps only classes with at least `--min_class_images` images
   (default 100) and prints which ones it dropped. Look at that list once and keep the same value for
   all runs. This is the open item "decide which HyperKvasir classes to keep" in the plan.

Overlap note: HyperKvasir and Kvasir-SEG come from the same hospital. PolypGen's centres are other
hospitals, so it does not overlap with the four datasets used here.

Cite: Borgli et al., "HyperKvasir", Scientific Data 7, 283 (2020).

---

## 4. BloodMNIST

From MedMNIST (blood cell microscopy, 17,092 images, 8 classes). Licence CC BY 4.0.
The 64 x 64 version is used (the 28 x 28 one is too small for ResNet-18).

Either let the script download it:
```bash
python prepare_data.py bloodmnist --raw_dir data/raw/bloodmnist --download
```
or download `bloodmnist_64.npz` yourself from https://zenodo.org/records/10519652 into
`data/raw/bloodmnist/` and run the same command without `--download`.
The official train/val/test splits are merged into one pool; main.py re-splits it per client.

Cite: Yang et al., "MedMNIST v2", Scientific Data 10, 41 (2023); Acevedo et al., Data in Brief 2020.

---

## Disk space

Prepared files: Fed-ISIC2019 about 3.5 GB, HyperKvasir about 1.6 GB, BloodMNIST about 0.2 GB (150 KB per 224 px image).
The raw zips can be deleted after preparing.
