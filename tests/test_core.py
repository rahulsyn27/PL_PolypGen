"""Unit tests for the switches and scoring rules. Run: python -m pytest tests -q"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.server.fedavg import fedavg_aggregate  # noqa: E402
from src.server.fednova import fednova_aggregate, fednova_normalizer  # noqa: E402
from src.utils.heterogeneity import dirichlet_partition, stratified_train_test_split  # noqa: E402
from src.utils.metrics import client_metrics, run_summary  # noqa: E402
from src.utils.models import create_model  # noqa: E402
from src.utils.weight_packaging import get_bn_keys, package_client_weights, unpack_server_weights  # noqa: E402


def test_p2_fedbn_keeps_every_batchnorm_local():
    model = create_model("resnet18", "polypgen", num_classes=2)
    bn_keys = get_bn_keys(model)
    n_bn_layers = sum(isinstance(m, torch.nn.BatchNorm2d) for m in model.modules())
    assert len(bn_keys) == n_bn_layers * 5  # weight, bias, running_mean, running_var, num_batches_tracked
    sent = package_client_weights(model, 0, 10, 1, p2_fedbn=True)["model_params"]
    assert not (set(sent) & bn_keys)


def test_p1_fedper_keeps_head_local_and_body_shared():
    model = create_model("resnet18", "polypgen", num_classes=3)
    sent = package_client_weights(model, 0, 10, 1, p1_fedrep=True)["model_params"]
    assert not any(k.startswith("head.") for k in sent)
    assert any(k.startswith("base.") for k in sent)
    before = model.head.weight.clone()
    server = {k: torch.zeros_like(v) for k, v in model.state_dict().items()}
    unpack_server_weights(model, server, p1_fedrep=True)
    assert torch.equal(model.head.weight, before)  # head untouched
    assert torch.count_nonzero(model.base[0].weight) == 0  # body overwritten


def test_fednova_normalizer():
    assert fednova_normalizer(10, 0.0) == 10
    rho = 0.9
    expected = sum((1 - rho ** t) / (1 - rho) for t in range(1, 11))
    assert abs(fednova_normalizer(10, rho) - expected) < 1e-9
    assert fednova_normalizer(10, rho) < 10 / (1 - rho)


def test_fednova_equals_fedavg_when_steps_equal():
    g = {"w": torch.zeros(4)}
    clients = [{"w": torch.full((4,), 1.0)}, {"w": torch.full((4,), 3.0)}]
    for mom in [0.0, 0.9]:
        nova = fednova_aggregate(clients, [5, 5], [1.0, 3.0], global_model_params=g, momentum=mom)
        avg = fedavg_aggregate(clients, [1.0, 3.0])
        assert torch.allclose(nova["w"], avg["w"])


def test_fednova_rescales_fast_clients():
    g = {"w": torch.zeros(1)}
    # client 1 did 4x the steps and moved 4x as far: FedNova treats both as the same per-step direction
    clients = [{"w": torch.tensor([1.0])}, {"w": torch.tensor([4.0])}]
    nova = fednova_aggregate(clients, [5, 20], [1.0, 1.0], global_model_params=g, momentum=0.0)
    avg = fedavg_aggregate(clients, [1.0, 1.0])
    assert abs(nova["w"].item() - 2.5) < 1e-6 and abs(avg["w"].item() - 2.5) < 1e-6
    clients = [{"w": torch.tensor([1.0])}, {"w": torch.tensor([2.0])}]
    nova = fednova_aggregate(clients, [5, 20], [1.0, 1.0], global_model_params=g, momentum=0.0)
    # per-step: 0.2 and 0.1 -> mean 0.15 * tau_eff 12.5 = 1.875 (FedAvg gives 1.5)
    assert abs(nova["w"].item() - 1.875) < 1e-6


def test_dirichlet_partition_no_duplicates_and_min_size():
    labels = np.random.RandomState(0).randint(0, 8, 5000)
    part = dirichlet_partition(labels, num_clients=6, beta=0.1, min_samples_per_client=20, seed=1)
    all_idx = np.concatenate([np.array(v) for v in part.values()])
    assert len(all_idx) == len(labels) == len(np.unique(all_idx))
    assert min(len(v) for v in part.values()) >= 20


def test_split_gives_at_least_5_test_images_per_class_when_possible():
    labels = np.array([0] * 12 + [1] * 30 + [2] * 3)
    train, test = stratified_train_test_split(list(range(len(labels))), labels, seed=0, min_test_per_class=5)
    test_counts = np.bincount(labels[test], minlength=3)
    assert test_counts[0] >= 5 and test_counts[1] >= 6
    assert not (set(train) & set(test)) and len(train) + len(test) == len(labels)


def test_scoring_excludes_small_classes():
    y = np.array([0] * 10 + [1] * 10 + [2] * 2)
    logits = np.zeros((len(y), 3))
    logits[np.arange(len(y)), y] = 5.0  # all correct
    logits[:5, 0], logits[:5, 1] = 0.0, 5.0  # half of class 0 wrong
    m = client_metrics(logits, y, min_test_per_class=5)
    assert m["excluded_classes"] == [2] and m["scored_classes"] == [0, 1]
    assert abs(m["bacc"] - 75.0) < 1e-9
    s = run_summary([m, dict(m, bacc=50.0)])
    assert s["worst_bacc"] == 50.0 and abs(s["gap_bacc"] - 12.5) < 1e-9
