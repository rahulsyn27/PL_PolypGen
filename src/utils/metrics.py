import numpy as np
import torch
from sklearn import metrics


def to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    elif isinstance(x, list):
        return np.array(x)
    elif isinstance(x, np.ndarray):
        return x
    else:
        return np.array(x)


class Metrics:
    def __init__(self, loss=None, predicts=None, targets=None):
        self._loss = float(loss) if loss is not None else 0.0
        self._targets = list(to_numpy(targets)) if targets is not None else []
        self._predicts = list(to_numpy(predicts)) if predicts is not None else []

    def update(self, other):
        if other is not None:
            self._predicts.extend(to_numpy(other._predicts))
            self._targets.extend(to_numpy(other._targets))
            self._loss += other._loss

    def _calculate(self, metric, **kwargs):
        if len(self._targets) == 0 or len(self._predicts) == 0:
            return 0.0
        return metric(self._targets, self._predicts, **kwargs)

    @property
    def loss(self):
        if len(self._targets) > 0:
            return self._loss / len(self._targets)
        return 0.0

    @property
    def accuracy(self):
        return self._calculate(metrics.accuracy_score) * 100

    @property
    def macro_precision(self):
        return self._calculate(metrics.precision_score, average="macro", zero_division=0) * 100

    @property
    def macro_recall(self):
        return self._calculate(metrics.recall_score, average="macro", zero_division=0) * 100

    @property
    def macro_f1(self):
        return self._calculate(metrics.f1_score, average="macro", zero_division=0) * 100


# ---------------------------------------------------------------------------------------------
# Phase 1 re-run scoring (see "Phase 1 re-run Methods and dataset", sections 8-9)
# ---------------------------------------------------------------------------------------------

def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def scored_classes(y_true: np.ndarray, min_test_per_class: int = 5) -> np.ndarray:
    """Classes with at least min_test_per_class test images in this client."""
    labels, counts = np.unique(y_true, return_counts=True)
    return labels[counts >= min_test_per_class]


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray, classes: np.ndarray) -> float:
    """Mean recall over the given classes, in %. NaN when no class qualifies."""
    if len(classes) == 0:
        return float("nan")
    return float(np.mean([np.mean(y_pred[y_true == c] == c) for c in classes])) * 100.0


def macro_auroc(y_true: np.ndarray, probs: np.ndarray, classes: np.ndarray) -> float:
    """
    Threshold-free check, in %. One-vs-rest AUROC per scored class, averaged, on the test images
    whose label is a scored class. For a binary dataset this is the ordinary AUROC.
    NaN when fewer than 2 classes qualify.
    """
    if len(classes) < 2:
        return float("nan")
    keep = np.isin(y_true, classes)
    y, p = y_true[keep], probs[keep]
    if probs.shape[1] == 2:
        return float(metrics.roc_auc_score(y == 1, p[:, 1])) * 100.0
    return float(np.mean([metrics.roc_auc_score(y == c, p[:, c]) for c in classes])) * 100.0


def client_metrics(logits: np.ndarray, y_true: np.ndarray, min_test_per_class: int = 5) -> dict:
    """All per-client scores. Classes below min_test_per_class are excluded and listed."""
    y_true = np.asarray(y_true, dtype=np.int64)
    if len(y_true) == 0:
        return {"n_test": 0, "acc": float("nan"), "bacc": float("nan"), "auroc": float("nan"),
                "n_correct": 0, "scored_classes": [], "excluded_classes": []}
    y_pred = logits.argmax(axis=1)
    classes = scored_classes(y_true, min_test_per_class)
    present = np.unique(y_true)
    return {
        "n_test": int(len(y_true)),
        "n_correct": int(np.sum(y_pred == y_true)),
        "acc": float(np.mean(y_pred == y_true)) * 100.0,
        "bacc": balanced_accuracy(y_true, y_pred, classes),
        "auroc": macro_auroc(y_true, softmax_np(logits), classes),
        "scored_classes": [int(c) for c in classes],
        "excluded_classes": [int(c) for c in present if c not in set(classes.tolist())],
    }


def run_summary(clients: list) -> dict:
    """
    Combine client scores into run scores:
    mean (unweighted) and worst balanced accuracy, their gap, sample-weighted accuracy,
    mean and worst AUROC. Clients with no scored class (NaN) are left out and counted.
    """
    bacc = np.array([c["bacc"] for c in clients], dtype=float)
    auroc = np.array([c["auroc"] for c in clients], dtype=float)
    valid = ~np.isnan(bacc)
    mean_bacc = float(np.mean(bacc[valid])) if valid.any() else float("nan")
    worst_bacc = float(np.min(bacc[valid])) if valid.any() else float("nan")
    valid_auc = ~np.isnan(auroc)
    total = sum(c["n_test"] for c in clients)
    return {
        "mean_bacc": mean_bacc,
        "worst_bacc": worst_bacc,
        "gap_bacc": mean_bacc - worst_bacc,
        "weighted_acc": 100.0 * sum(c["n_correct"] for c in clients) / total if total else float("nan"),
        "mean_acc": float(np.nanmean([c["acc"] for c in clients])),
        "mean_auroc": float(np.mean(auroc[valid_auc])) if valid_auc.any() else float("nan"),
        "worst_auroc": float(np.min(auroc[valid_auc])) if valid_auc.any() else float("nan"),
        "clients_scored": int(valid.sum()),
        "excluded_class_count": int(sum(len(c["excluded_classes"]) for c in clients)),
    }
