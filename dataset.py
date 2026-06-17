import os
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "BRCA")

MODALITY_FILES = {
    "mrna": ("1_tr.csv", "1_te.csv"),
    "meth": ("2_tr.csv", "2_te.csv"),
    "mirna": ("3_tr.csv", "3_te.csv"),
}

CLASS_NAMES = ["Normal-like", "Basal-like", "HER2-enriched", "Luminal A", "Luminal B"]


def load_csv(path):
    return np.loadtxt(path, delimiter=",")


def load_labels(path):
    return np.loadtxt(path, delimiter=",").astype(np.int64)


def load_raw():
    modalities_tr = {}
    modalities_te = {}
    for name, (tr_file, te_file) in MODALITY_FILES.items():
        modalities_tr[name] = load_csv(os.path.join(DATA_DIR, tr_file))
        modalities_te[name] = load_csv(os.path.join(DATA_DIR, te_file))
    y_tr = load_labels(os.path.join(DATA_DIR, "labels_tr.csv"))
    y_te = load_labels(os.path.join(DATA_DIR, "labels_te.csv"))
    return modalities_tr, y_tr, modalities_te, y_te


def build_splits(val_ratio=0.15, seed=42):
    modalities_tr, y_tr, modalities_te, y_te = load_raw()
    idx_all = np.arange(len(y_tr))
    idx_train, idx_val = train_test_split(
        idx_all, test_size=val_ratio, random_state=seed, stratify=y_tr
    )

    scalers = {}
    splits = {"train": {}, "val": {}, "test": {}}
    for name in modalities_tr:
        scaler = StandardScaler()
        scaler.fit(modalities_tr[name][idx_train])
        scalers[name] = scaler
        splits["train"][name] = scaler.transform(modalities_tr[name][idx_train]).astype(np.float32)
        splits["val"][name] = scaler.transform(modalities_tr[name][idx_val]).astype(np.float32)
        splits["test"][name] = scaler.transform(modalities_te[name]).astype(np.float32)

    splits["train"]["label"] = y_tr[idx_train]
    splits["val"]["label"] = y_tr[idx_val]
    splits["test"]["label"] = y_te

    return splits, scalers


def to_tensors(split, device):
    tensors = {}
    for name in MODALITY_FILES:
        tensors[name] = torch.tensor(split[name], dtype=torch.float32, device=device)
    tensors["label"] = torch.tensor(split["label"], dtype=torch.long, device=device)
    return tensors
