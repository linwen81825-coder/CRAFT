"""Offline CPU integration test. Uses the project's real client and server code."""

import argparse
import json
from pathlib import Path
import math
import tempfile
import torch
import base
from expert_semantic_bias import ExpertSemanticBias
from port_evidence import FedEMoE, FedMoE, egca
from port_routing import UBSMoE, FedWeave
from port_fedtar import FedTAR, coefficients, clustered

DEFAULTS = dict(
    seed=77,
    T=500,
    m=200,
    frac=20,
    E=1,
    bs=20,
    optimizer="sgd",
    lr=0.005,
    lr_decay=0.999,
    lr_schedule="exp",
    dir_alpha=0.1,
    partition="dir",
    balance=False,
    min_samples=5,
    dim=128,
    embedding_dim=128,
    depth=6,
    num_heads=4,
    mlp_ratio=4,
    num_experts=8,
    top_k=1,
    moe_layers=[1, 3, 5],
    max_length=64,
    aux_loss_coef=0.01,
    server_lr=1.0,
    shared_server_lr=1.0,
)


def check(method, variant, ds, root):
    base.set_seed(77)
    keys = {UBSMoE: "ub_smoe", FedMoE: "fed_moe"}
    name = (
        "expert_semantic_bias"
        if method == ExpertSemanticBias
        else "expert_" + keys.get(method, method.__name__.lower()) + "_" + variant
    )
    cfg = base.load_cfg(argparse.Namespace(dataset=ds), name)
    for k, v in DEFAULTS.items():
        assert cfg[k] == v, (ds, k, cfg[k])
    cfg.update(
        dict(
            device="cpu",
            output_dir=root,
            port_rank=4,
            port_variant=variant,
            dim=16,
            embedding_dim=16,
            vocab_size=128,
            depth=2,
            moe_layers=[1],
            input_size=8,
            bs=3,
            m=4,
            frac=3,
            T=2,
        )
    )
    server = base.Server(cfg, method)
    if variant == "mechanism":
        reference = base.SwitchSmall8(cfg) if ds == "subj" else base.SwitchViT(cfg)
        assert set(server.state) == set(reference.state_dict())

    def sample(i):
        data = (
            torch.randint(1, 100, (i % 4 + 2,))
            if ds == "subj"
            else torch.randn(3, 8, 8)
        )
        return data, i % cfg.num_classes

    dataset = dict(
        train=[sample(i) for i in range(20)],
        server_test=[sample(i) for i in range(5)],
        split_dict={
            "train": {
                0: [0, 1],
                1: [2, 3, 4, 5],
                2: list(range(6, 12)),
                3: list(range(12, 20)),
            }
        },
    )
    cfg.data_train = 20
    cfg.sample_weights = base.cal_sample_weights(cfg, dataset)
    clients = base.Clients(cfg, dataset)
    clients.local_policy = server.algorithm.local_policy

    class Samples(list):
        @property
        def labels(self):
            return [label for _, label in self]

    dataset["train"] = Samples(dataset["train"])
    old = {k: v.clone() for k, v in server.state.items() if ".experts." in k}
    base.FL_train(cfg, server, clients, dataset)
    assert any(not torch.equal(v, server.state[k]) for k, v in old.items()), name
    assert all(torch.isfinite(p).all() for p in server.state.values())
    if method is not ExpertSemanticBias:
        policy = server.algorithm
        torch.testing.assert_close(policy.shared_weights("head.weight"), policy.sample)
        assert not torch.allclose(policy.sample, policy.uniform)
        if variant == "architecture" and method in (UBSMoE, FedWeave, FedTAR):
            assert any(
                ".base.weight" in k and not torch.equal(v, server.state[k])
                for k, v in old.items()
            )
    result = json.loads((Path(cfg.dir_res) / "summary.json").read_text())
    rounds = result["round_results"]
    assert [r["round_id"] for r in rounds] == [1, 2]
    assert math.isclose(rounds[1]["lr"], 0.005 * 0.999)
    for r in rounds:
        assert r["train_metrics"]["avg_train_aux_loss"] > 0
        assert math.isfinite(r["test_metrics"]["test_loss"])
        assert 0 <= r["test_metrics"]["test_acc"] <= 100
    print("PASS", ds, name, flush=True)


def math_checks():
    signature = torch.tensor([[[3.0, 1.0]], [[1.0, 3.0]]])
    feat, cls = egca(signature)
    torch.testing.assert_close(feat, torch.full((2, 1), 0.5))
    torch.testing.assert_close(cls, signature / 4)
    torch.manual_seed(42)
    x = torch.randn(10, 12, dtype=torch.double)
    d = torch.randn(31, 10, dtype=torch.double)
    sizes = torch.arange(1, 11, dtype=torch.double)
    xc = x - x.mean(0)
    z = xc @ torch.linalg.svd(xc, full_matrices=False).Vh[:8].T
    reg = torch.eye(8, dtype=x.dtype) * 1e-4
    u = d @ z @ torch.linalg.inv(z.T @ z + reg)
    w = clustered(z, sizes, torch.Generator())
    projected = u @ torch.linalg.solve(u.T @ u + reg, u.T @ d @ w)
    direct = 0.5 * (d @ (sizes / sizes.sum()) + projected)
    torch.testing.assert_close(
        d @ coefficients(x, sizes, d.T @ d, torch.Generator()), direct
    )
    for ds in ("cifar10", "cifar100", "cinic10", "subj", "trec6", "agnews"):
        for alg in ("expert_semantic_bias", "expert_fedtar_mechanism"):
            cfg = base.load_cfg(argparse.Namespace(dataset=ds), alg)
            for k, v in DEFAULTS.items():
                assert cfg[k] == v, (ds, k, cfg[k])


def control_checks():
    from types import SimpleNamespace
    from moe_ports import Control

    cfg = base.load_cfg(argparse.Namespace(dataset="trec6"), "control")
    cfg.update(
        dict(
            dim=16,
            embedding_dim=16,
            vocab_size=128,
            depth=2,
            moe_layers=[1],
            port_variant="ss",
            sample_weights=[0.1, 0.6, 0.3],
            data_train=100,
        )
    )
    for mode in ("ss", "uu", "su", "us"):
        cfg.control = mode
        model = base.SwitchSmall8(cfg)
        a = Control(cfg, model)
        a.prepare_round(model)
        old = {k: p.clone() for k, p in model.state_dict().items()}
        res = {
            "models": {
                i: {k: v + offset for k, v in old.items()}
                for i, offset in [(2, 4.0), (0, 0.0)]
            },
            "port_stats": {0: {}, 2: {}},
        }
        a.aggregate(SimpleNamespace(model=model), res)
        for key, val in model.state_dict().items():
            ch = mode[int(".experts." in key)]
            torch.testing.assert_close(val, old[key] + (3.0 if ch == "s" else 2.0))


if __name__ == "__main__":
    torch.set_num_threads(1)
    control_checks()
    math_checks()
    with tempfile.TemporaryDirectory() as root:
        for ds in ("subj", "cifar10"):
            for variant in ("mechanism", "architecture"):
                for method in (FedEMoE, UBSMoE, FedMoE, FedTAR, FedWeave):
                    check(method, variant, ds, root)
            check(ExpertSemanticBias, "mechanism", ds, root)
