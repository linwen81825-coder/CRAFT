"""Numerical comparisons against pinned, locally cloned author repositories."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'algorithms'))
import base
from fedmoe_sent140 import routing
from source_recheck import Balanced, Sent140, Evidential
from switch_comparisons import edl_penalty

PINS = {'FedMoE_IJCAI_2025': '26a979d5751991b6559de09847f48f3233e2a92d',
        'FedEMoE-CIKM': 'e2d6bad39b75a39e4e018d943c3470fe5b992091',
        'UB-SMoE': '1cadde4e6a57d2490aa522074d215c85e6f5db5c'}


def upstream(repo, file):
    if not os.environ.get('AUTHOR_ROOT'):
        pytest.skip('set AUTHOR_ROOT to pinned checkouts')
    path = Path(os.environ['AUTHOR_ROOT'])/repo
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=path, text=True).strip() == PINS[repo]
    spec = importlib.util.spec_from_file_location('reference', path/file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tiny():
    cfg = base.load_cfg(NS(dataset='trec6', device='cpu', dim=8, depth=1,
                           moe_layers=[0], pg_scale=.1, preserve_top_n=0, egca_tau=.5,
                           sample_weights=[.25, .75]), 'test')
    cfg.vocab_size = 32
    return cfg, base.SwitchSmall8(cfg)


def test_author_gate_dispatch_gradients():
    # Only the unused constructor imports BERT. Exercise actual gates and dispatch.
    with patch.dict(sys.modules, {'model_bert': NS(bert=None)}):
        ref = upstream('FedMoE_IJCAI_2025', 'fed_moe_sent140/moe_bert.py')
    z = torch.tensor([[2., 1., 0.], [0., 3., 1.]], requires_grad=True)
    x = torch.tensor([[1., 2.], [2., 1.]])
    for k in (1, 2):
        obj = NS(w_gate=lambda x: (z, None), noisy_gating=False, random_gate=False, epsilon=0.,
                 k=k, num_experts=3, softmax=torch.nn.Softmax(1),
                 _gates_to_load=lambda g: (g > 0).sum(0))
        expected = ref.MoE.noisy_top_k_gating(obj, x, False)[0]
        gates, _ = routing(z, None, k, 0.)
        torch.testing.assert_close(gates, expected)
        bank = [lambda a, j=j: a.roll(j, 1)*(j+1) for j in range(3)]
        dispatcher = ref.SparseDispatcher(3, expected)
        target = dispatcher.combine([expert(part) for expert, part in zip(bank, dispatcher.dispatch(x))])
        logits = Sent140.dispatch(NS(cfg=NS(infer_k=k, routed=3, num_classes=2),
                                     bank=bank, alpha=None), x, gates)
        torch.testing.assert_close(logits, target)
        def grad(t):
            return torch.autograd.grad(F.cross_entropy(t, torch.tensor([1, 0])), z)[0]
        actual = grad(logits)
        torch.testing.assert_close(actual, grad(target))
        assert bool(actual.norm() > 0) == (k == 2)


def test_uplink_and_downlink():
    net = lambda: torch.nn.Linear(1, 1, bias=False)
    bank = [net(), net()]
    for e in bank:
        e.weight.data.zero_()
    alg = Sent140.__new__(Sent140)
    alg.bank, alg.alpha, alg.clients, alg.cfg = bank, None, {}, NS(moving=.1)
    uploads = {8: {'weight': torch.tensor([[2.]])}, 3: {'weight': torch.tensor([[4.]])}}
    corr = torch.tensor([[2., .1], [.5, 1.]])
    alg.update_bank(uploads, corr)
    up = .1 * (corr.softmax(1) @ torch.tensor([2., 4.]))
    torch.testing.assert_close(torch.stack([e.weight.squeeze() for e in bank]), up)
    alg.sync(uploads, corr)
    bank[0].weight.data.fill_(100.)  # Synchronization must snapshot the original bank.
    for cid, expected in zip(uploads, corr.softmax(0).T @ up):
        m = net()
        alg.initial = {}
        alg.restore_client(m, cid)
        torch.testing.assert_close(m.weight.squeeze(), expected)


def test_author_ub_and_local_phi():
    ref = upstream('UB-SMoE', 'ub_smoe/aggregator.py')
    c, model = tiny()
    a = Balanced(c, model, None)
    from copy import deepcopy
    clone = deepcopy(model)
    a.begin_client(clone)
    a.begin_batch(None, None)
    clone(torch.tensor([[1, 2, 3]])).sum().backward()
    a.after_backward(clone)
    assert a.phi_steps == 1 and not torch.equal(a.local[0], a.phi[0])
    states = [{k: torch.full_like(v, i) for k, v in model.state_dict().items()} for i in (2., 4.)]
    counts = torch.tensor([[2., 0.]+[0.]*6, [1., 1.]+[0.]*6])
    key = 'layers.0.mlp'
    def rename(k):
        return k.replace('blocks.0.ffn', key)
    before = {rename(k): v.clone() for k, v in model.state_dict().items()}
    before[key+'.phi'] = a.phi[0].clone()
    expected = dict(before)
    wrapper = NS(parameters=model.parameters, to=lambda device: None, cpu=lambda: None, state_dict=lambda: expected, load_state_dict=expected.update)
    ref.aggregate_ubsmoe(wrapper, [{rename(k): v for k,v in st.items()} for st in states],
        client_data_sizes=[1,3], client_top_k_values=[1,1],
        client_expert_utilizations=[{key: v/v.sum()} for v in counts])
    a.aggregate(NS(model=model), dict(selected_clients=[0,1], models=states,
        expert_token_counts={i:{0:v.tolist()} for i,v in enumerate(counts)}))
    torch.testing.assert_close(a.phi[0], expected[key+'.phi'])
    for k, v in model.state_dict().items():
        torch.testing.assert_close(v, expected[rename(k)])
    pg = ref.compute_pseudo_gradient(before, expected, eta=.0001)
    for k, v in a.pg.items():
        torch.testing.assert_close(v, pg[rename(k)]*.0001)


def test_author_edl():
    ref = upstream('FedEMoE-CIKM', 'utils/edl_loss.py')
    x = torch.randn(4, 6, requires_grad=True)
    labels = torch.arange(4)
    for epoch in (0, 4, 10):
        expected = ref.EDLLoss(6)(x, None, labels, epoch)['loss']
        actual = F.cross_entropy(x, labels) + edl_penalty(x, labels, epoch/10)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual,x)[0], torch.autograd.grad(expected,x)[0])


def test_author_egca():
    ref = upstream('FedEMoE-CIKM', 'experiments/egca.py')
    c, model = tiny()
    a = Evidential(c, model, None)
    sig = torch.rand(3, 1, 8, 6)
    parents, proxies = [], []
    for i in range(3):
        p = {k: torch.randn_like(v) for k,v in model.state_dict().items()}
        parents.append(p)
        obj = torch.nn.Module()
        obj.backbone = torch.nn.Linear(1,1)
        obj.router = torch.nn.Module()
        obj.router.evidence_network = torch.nn.Linear(8,8)
        obj.router.evidence_network.weight.data.copy_(p['blocks.0.ffn.router.weight'])
        obj.experts = torch.nn.Module()
        obj.experts.experts = torch.nn.ModuleList()
        for e in range(8):
            unit = torch.nn.Module()
            unit.network = torch.nn.Sequential(torch.nn.Linear(8,32,bias=False), torch.nn.Linear(32,6))
            unit.network[0].weight.data.copy_(p[f'blocks.0.ffn.experts.{e}.fc1.weight'])
            obj.experts.experts.append(unit)
        proxies.append(obj)
    for fuse, op in [(True, ref.WeightedParameterFusion), (False, ref.ComponentRecombination)]:
        expected = op(8,6).aggregate(proxies, [dict(enumerate(x[0])) for x in sig])
        actual = a.child(parents, sig, fuse)
        torch.testing.assert_close(actual['blocks.0.ffn.router.weight'], expected.router.evidence_network.weight)
        for e in range(8):
            torch.testing.assert_close(actual[f'blocks.0.ffn.experts.{e}.fc1.weight'],
                                       expected.experts.experts[e].network[0].weight)


def test_pool_downlink_and_expert_signatures():
    torch.manual_seed(77)
    cfg, model = tiny()
    ds = [(torch.tensor([1, 2, 3, 4, 5, 6]), 1)]
    a = Evidential(cfg, model, dict(train=ds, split_dict={'train': {4:[0]}}))
    a.restore_client(model, 4)
    a.begin_client(model)
    res = {}
    a.finish_client(model, 4, res)
    sig = res['signatures'][4][0]
    active = sig[sig.sum(1) > 0]
    assert len(active) > 1 and not torch.allclose(active[0], active[1])
    # Single participating client must be passed through exactly.
    res.update(selected_clients=[4], models={4: {k:v.clone() for k,v in model.state_dict().items()}})
    a.aggregate(NS(model=model), res)
    clone = base.SwitchSmall8(cfg)
    a.restore_client(clone, 4)
    x = ds[0][0][None]
    torch.testing.assert_close(model.eval()(x), clone.eval()(x))


def test_ub_reload_eval():
    cfg, model = tiny()
    a = Balanced(cfg, model, None)
    a.phi[0].fill_(0)
    a.phi[0][2] = 1
    b = Balanced(cfg, base.SwitchSmall8(cfg), None)
    b.load_checkpoint(a.checkpoint())
    x = torch.tensor([[1,2,3], [4,5,0]])
    torch.testing.assert_close(model.eval()(x), b.model.eval()(x))
