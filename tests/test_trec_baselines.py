"""Offline tests, without downloading TREC or the frozen encoder."""
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "algorithms"))
import base
import trec_baselines as tb
from somfed_adapted import assess, cosine_peers


def test_trec_preset():
    c = base.load_cfg(Namespace(dataset='trec-6'), 'fedmoe_da')
    assert (c.m, c.frac, c.bs, c.T, c.E, c.seed) == (200, 20, 20, 500, 1, 77)
    assert (c.dim, c.top_k, c.num_experts, c.optimizer, c.lr) == (128, 1, 8, 'sgd', .005)


def test_eda():
    counts = torch.tensor([[1, 0], [3, 0], [0, 1]])
    torch.testing.assert_close(tb.eda_weights(counts), torch.tensor([.4, .4, .2]))
    torch.testing.assert_close(tb.eda_weights(counts*0), torch.ones(3)/3)


def test_proxy_cross_index():
    u = torch.tensor([[1., 0], [0., 1], [0., 1], [1., 0]])
    w = tb.proxy_weights(u, 1, 1.)
    torch.testing.assert_close(w[0], torch.tensor([.5, 0, 0, .5]))
    torch.testing.assert_close(tb.proxy_weights(u, 0, 1.), torch.eye(4))
    torch.testing.assert_close(w.sum(1), torch.ones(4))


def test_private_restore_after_absence():
    c = base.load_cfg(Namespace(dataset='trec6', dim=8, device='cpu'), 'fedmoe_da')
    c.peers, c.temperature, c.refresh = 1, 1., 5
    model = base.SwitchSmall8(c).eval()
    alg = tb.FedMoEDA(c, model, None)
    server = SimpleNamespace(model=model)
    initial = model.head.bias.detach().clone()
    for cid in [7, 3]:
        state = tb.snapshot(model.state_dict())
        state['head.bias'].fill_(cid)
        alg.aggregate(server, {'models': {cid: state}})
    torch.testing.assert_close(model.head.bias, initial)
    alg.restore_client(model, 7)
    assert model.head.bias.tolist() == [7.]*6
    alg.restore_client(model, 9)
    torch.testing.assert_close(model.head.bias, initial)


def test_disjoint_public_split():
    cfg = SimpleNamespace(m=2, min_samples=5, seed=77, public_size=6, num_classes=2)
    split = {0: list(range(10)), 1: list(range(10, 20))}
    data = dict(train=SimpleNamespace(labels=[0]*10+[1]*10), split_dict={'train': split})
    subset = tb.reserve(cfg, data)
    local = set(split[0]+split[1])
    assert cfg.public_counts == [3, 3]
    assert len(local) == 14 and min(map(len, split.values())) >= 5
    assert local.isdisjoint(subset.indices) and local.union(subset.indices) == set(range(20))


def test_fed_moe_server_ema_and_normalized_downlink():
    alg = tb.FedMoE.__new__(tb.FedMoE)
    alg.cfg = SimpleNamespace(moving=.5)
    alg.bank = [torch.nn.Linear(1, 1, bias=False) for _ in range(2)]
    for m in alg.bank:
        m.weight.data.zero_()
    alg.clients, alg.alpha = {}, torch.tensor(.5)
    uploads = {c: {'weight': torch.tensor([[float(c)]])} for c in (2, 4)}
    corr = torch.tensor([[0., 1.]])
    alg.update_bank(uploads, corr)
    assert alg.bank[1].weight.item() == 1.5
    assert alg.bank[0].weight.item() > 1.5
    alg.sync(uploads, corr)
    assert 1.5 < alg.clients[2]['weight'].item() < 2
    torch.testing.assert_close(alg.clients[2]['weight'], alg.clients[4]['weight'])


def test_ddome_selected_only():
    a = tb.DDOME.__new__(tb.DDOME)
    a.rank = torch.nn.Linear(1, 1)
    a.bank = [torch.nn.Linear(1, 1) for _ in range(2)]
    original = a.bank[1].weight.clone()
    acc = {}
    for i in [1, 2]:
        local = torch.nn.Linear(1, 1)
        local.weight.data.fill_(i)
        tb.online_mean(acc, 0, local, i)
    a.aggregate(None, dict(models=acc))
    assert a.bank[0].weight.item() == 1.5
    torch.testing.assert_close(a.bank[1].weight, original)


def test_somfed_peer_and_pretext():
    states = [{'w': torch.tensor([v])} for v in [1., 3., -1.]]
    w = cosine_peers(states, .6)
    torch.testing.assert_close(w[0], torch.tensor([.5, .5, 0.]))
    features = torch.ones(2, 16, 3)
    features[1, 8:] *= -1
    assert assess(features) == 1


def test_comparison_queue_preserves_base_defaults(monkeypatch):
    import run_comparisons as runs
    args = Namespace(dataset_root=None, encoder=None, output_dir='test', preset='source')
    assert set(runs.METHODS) == {'fedmoe_da', 'fed_moe', 'ddome', 'fedvla_eda', 'somfed_adapted'}
    for ds in ('subj', 'trec6'):
        for method in runs.METHODS + runs.SWITCH_METHODS:
            monkeypatch.setattr(sys, 'argv', runs.command(args, ds, method)[2:])
            cfg = base.load_cfg(base.args_parser(configure=tb.options), method)
            expected = base.load_cfg(Namespace(dataset=ds), method)
            for name in expected:
                if name not in ('output_dir', 'run_name'):
                    assert cfg[name] == expected[name], (ds, method, name)
            if method == 'somfed_adapted':
                assert cfg.clusters == expected.num_classes


def test_refresh_one_uses_current_proxies(monkeypatch):
    cfg = base.load_cfg(Namespace(dataset='subj', dim=8, device='cpu'), 'fedmoe_da')
    cfg.refresh, cfg.peers, cfg.temperature = 1, 3, .5
    model = base.SwitchSmall8(cfg)
    algo = tb.FedMoEDA(cfg, model, None)
    server = SimpleNamespace(model=model)
    for i in cfg.moe_layers:
        algo.proxies[5, i] = torch.zeros(8, 8)
    rows = []
    original = tb.proxy_weights

    def observe(u, peers, temperature):
        rows.append(u)
        return original(u, peers, temperature)

    monkeypatch.setattr(tb, 'proxy_weights', observe)
    res = {'models': {5: tb.snapshot(model.state_dict())}}
    algo.aggregate(server, res)
    assert len(rows) == len(cfg.moe_layers)
    for i, u in zip(cfg.moe_layers, rows):
        torch.testing.assert_close(u, model.blocks[i].ffn.router.weight)
        assert 0 <= res['method_stats'][f'layer_{i}']['cross_index_mass'] <= 1


def test_somfed_threshold_diagnostics():
    stats = {}
    cosine_peers([{'a': torch.tensor([v])} for v in (1., 1., -1.)], .6, stats)
    assert stats['cosine_min'] == -1 and stats['cosine_max'] == 1
    assert abs(stats['peer_fraction'] - 1/3) < 1e-6


def test_sent140_downlink_all_clients_and_optional_main():
    from fedmoe_sent140 import server_to_client
    for n in [1, 3, 5, 10, 20]:
        c = torch.randn(3, n)
        a = torch.tensor(.4)
        w = c.softmax(0)
        torch.testing.assert_close(server_to_client(c), w)
        expected = torch.cat([a*w, (1-a).expand(1, n)]).softmax(0)
        torch.testing.assert_close(server_to_client(c, a), expected)
        algo = tb.FedMoE.__new__(tb.FedMoE)
        algo.clients, algo.alpha = {}, None
        algo.bank = [torch.nn.Linear(1, 1, bias=False) for _ in range(3)]
        uploads = {3*i+1: {} for i in range(n)}
        algo.sync(uploads, c)
        assert list(algo.clients) == list(uploads)
        for j, cid in enumerate(uploads):
            target = sum(w[i, j]*net.weight for i, net in enumerate(algo.bank))
            torch.testing.assert_close(algo.clients[cid]['weight'], target)


def test_source_class_entropy_and_routing():
    from fedmoe_sent140 import class_entropy, routing
    x = torch.tensor([[4., 0., 0.], [0., 3., 0.], [0., 2., 0.]])
    gate, _ = routing(x, None, 1, 0)
    assert gate.argmax(1).tolist() == [0, 1, 1]
    hist = torch.tensor([[1., 0.], [1., 1.], [0., 0.]])
    ref = torch.distributions.Categorical(logits=hist).entropy().mean()
    torch.testing.assert_close(class_entropy(gate, torch.tensor([0, 1, 0]), 2), ref)


def test_server_training_updates_experts_and_gate():
    from fedmoe_sent140 import FedMoE
    torch.manual_seed(77)
    cfg = base.load_cfg(Namespace(dataset='subj', dim=8, device='cpu', bs=4), 'fed_moe')
    cfg.routed, cfg.main_expert, cfg.infer_k = 3, 0, 1
    cfg.gate_lr, cfg.server_epochs, cfg.gate_entropy = .003, 1, .1
    ds = [(torch.tensor([1, 2+i, 3]), i%2) for i in range(7)]
    algo = FedMoE(cfg, base.SwitchSmall8(cfg), ds)
    confidence = algo.confidence({42: algo.initial})
    assert confidence.shape == (7, 1)
    assert algo.correlation(confidence).sum().allclose(confidence.sum())
    old = [net.head.weight.detach().clone() for net in [algo.gate, *algo.bank]]
    algo.fit_server()
    assert not torch.equal(old[0], algo.gate.head.weight)
    assert any(not torch.equal(prev, net.head.weight) for prev, net in zip(old[1:], algo.bank))


def test_eda_matches_numpy_reference():
    import numpy as np
    counts = np.random.default_rng(77).integers(0, 30, (10, 3, 8))
    counts[0, 1] = 0
    norm = np.linalg.norm(counts, axis=-1, keepdims=True)
    u = counts / np.maximum(norm, 1e-12)
    mass = np.einsum('nlk,mlk->lnm', u, u).sum(2)
    weights = tb.eda_weights(torch.tensor(counts))
    np.testing.assert_allclose(weights, mass/mass.sum(1, keepdims=True), atol=1e-12)
    x = torch.randn(10, 8, 4, dtype=torch.float64)
    for w in weights:
        np.testing.assert_allclose(tb.aggregate_trunk(list(x), w),
                                   np.tensordot(w, x, axes=(0, 0)), atol=1e-12)


def test_ddome_subset_uses_probabilities():
    logits = torch.tensor([[100., 0.], [0., 5.], [0., 5.]])
    assert tb.ranked_subset(logits, 1).tolist() == [1]
