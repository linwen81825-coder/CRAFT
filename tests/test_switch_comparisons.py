"""Exercise both Switch ports with no external downloads."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'algorithms'))
import base
import trec_baselines as tb
from switch_comparisons import evidence_weights, matches, ub_weights, UBSMoE


def test_weighting():
    w, u = ub_weights(torch.tensor([[2, 0, 0], [1, 1, 0]]), torch.tensor([1., 2.]))
    torch.testing.assert_close(w, torch.tensor([[.5, 0., 1/3], [.5, 1., 2/3]]))
    torch.testing.assert_close(u, torch.tensor([2/3, 1/3, 0.]))
    sig = torch.tensor([[[4., 0.], [0., 0.]], [[1., 1.], [0., 0.]]])
    torch.testing.assert_close(evidence_weights(sig), torch.tensor([[.4, .5], [.6, .5]]))


def test_component_matching():
    import random
    sig = torch.tensor([[[0., 0.], [1., 0.]], [[0., 1.], [1., 0.]]])
    assert matches(sig, random.Random(0)) == [(1, 0), (0, 1)]


def test_pseudo_gradient_only_for_idle():
    from types import SimpleNamespace
    model = torch.nn.Linear(2, 2)
    model.weight.grad = torch.ones_like(model.weight)
    policy = SimpleNamespace(pg={'weight': torch.ones_like(model.weight),
                                 'bias': torch.tensor([3., 4.])},
                             cfg=SimpleNamespace(pg_scale=.1), injected=0)
    UBSMoE.after_backward(policy, model)
    torch.testing.assert_close(model.weight.grad, torch.ones_like(model.weight))
    torch.testing.assert_close(model.bias.grad, torch.tensor([.12, .16]))


@pytest.mark.parametrize('dataset', ['trec6', 'subj'])
@pytest.mark.parametrize('method', ['fedemoe_adapted', 'ub_smoe_adapted'])
def test_two_round_cli(monkeypatch, tmp_path, dataset, method):
    class Fixture:
        labels = np.arange(9) % 2

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, index):
            if index >= len(self):
                raise IndexError
            return torch.arange(1, 3 + index % 3), int(self.labels[index])

    def data(cfg):
        ds = Fixture()
        cfg.sample_weights = [1/3]*3
        cfg.data_train = cfg.data_test = len(ds)
        return dict(train=ds, test=ds, server_test=ds,
                    split_dict={'train': {i: list(range(3*i, 3*i+3)) for i in range(3)}})

    monkeypatch.setattr(base, 'init_dataset', data)
    monkeypatch.setattr(base, 'select_device', lambda c: setattr(c, 'device', 'cpu'))
    monkeypatch.setattr(sys, 'argv', ['trec_baselines.py', '--dataset', dataset, '--method', method,
        '--T', '1', '--m', '3', '--frac', '3', '--dim', '8', '--bs', '2',
        '--output_dir', str(tmp_path), '--run_name', 'trial'])
    tb.main()
    root = tmp_path / 'trial'
    rounds = json.loads((root/'summary.json').read_text())['round_results']
    assert len(rounds) == 2
    state = torch.load(root/'final.pt', map_location='cpu', weights_only=True)
    assert all(torch.isfinite(p).all() for p in state['server'].values())
    if method == 'fedemoe_adapted':
        assert len(state['pool']) == 3
        for key, value in state['server'].items():
            torch.testing.assert_close(value, torch.stack([x[key] for x in state['pool']]).mean(0))
    else:
        assert any(v.abs().sum() > 0 for v in state['phi'].values())
        assert rounds[-1]['aggregation_info']['pg_parameter_injections'] > 0
