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
    assert (c.m, c.frac, c.bs, c.T, c.E, c.seed) == (100, 10, 20, 500, 1, 77)
    assert (c.dim, c.top_k, c.num_experts, c.optimizer, c.lr) == (128, 1, 8, 'adamw', .0003)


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
    cfg = SimpleNamespace(m=2, min_samples=5, seed=77, public_size=6)
    split = {0: list(range(10)), 1: list(range(10, 20))}
    data = dict(train=list(range(20)), split_dict={'train': split})
    subset = tb.reserve(cfg, data)
    local = set(split[0]+split[1])
    assert len(local) == 14 and min(map(len, split.values())) >= 5
    assert local.isdisjoint(subset.indices) and local.union(subset.indices) == set(range(20))


def test_fed_moe_bidirectional_ema():
    alg = tb.FedMoE.__new__(tb.FedMoE)
    alg.cfg = SimpleNamespace(moving=.5)
    alg.bank = [torch.nn.Linear(1, 1, bias=False) for _ in range(2)]
    for m in alg.bank:
        m.weight.data.zero_()
    alg.clients, alg.alpha = {}, torch.tensor(.5)
    uploads = {c: {'weight': torch.tensor([[float(c)]])} for c in (2, 4)}
    corr = torch.tensor([[0., 1.]])
    alg.update_bank(uploads, corr)
    assert alg.bank[0].weight.item() == 1.5
    assert alg.bank[1].weight.item() > 1.5
    alg.sync(uploads, corr)
    assert 1.5 < alg.clients[2]['weight'].item() < 2
    assert 2 < alg.clients[4]['weight'].item() < 4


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
    args = Namespace(dataset_root=None, encoder=None, output_dir='test', preset='v2')
    assert set(runs.METHODS) == {'fedmoe_da', 'fed_moe', 'ddome', 'fedvla_eda', 'somfed_adapted'}
    for ds in ('subj', 'trec6'):
        for method in runs.METHODS:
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
