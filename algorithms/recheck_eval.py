"""Re-evaluate an audited inference checkpoint on the official split."""
import argparse
import json
from pathlib import Path

import torch
from omegaconf import OmegaConf

import base
from source_recheck import PORTS


@torch.inference_mode()
def evaluate(folder, dataset_root=None):
    cfg = OmegaConf.load(folder/'config_used.yaml')
    if dataset_root:
        cfg.dataset_root = dataset_root
    base.select_device(cfg)
    base.set_seed(cfg.seed)
    data = base.init_dataset(cfg)
    model = base.SwitchSmall8(cfg).to(cfg.device).eval()
    state = torch.load(folder/'final.pt', map_location='cpu', mmap=True, weights_only=True)
    predict = model
    if cfg.method == 'fed_moe':
        public = torch.utils.data.Subset(data['train'], cfg.public_indices)
        alg = PORTS[cfg.method](cfg, model, public)
        alg.bank.load_state_dict(state['bank'])
        alg.gate.load_state_dict(state['gate'])
        predict = alg.predict
    elif cfg.method == 'ub_smoe':
        PORTS[cfg.method](cfg, model, data).load_checkpoint(state)
    else:
        model.load_state_dict(state['server'])
    loader = torch.utils.data.DataLoader(data['server_test'], batch_size=cfg.server_eval_bs,
                                         collate_fn=base._pad_text)
    correct = total = 0
    for batch in loader:
        x, y = base.move_batch_to_device(batch, cfg.device)
        pred = predict(x)
        if not torch.isfinite(pred).all():
            raise ValueError('Non-finite prediction')
        correct += int((pred.argmax(1) == y).sum())
        total += len(y)
    summary = json.loads((folder/'summary.json').read_text())
    rounds = summary['round_results']
    if len(rounds) != cfg.T or rounds[-1]['round_id'] != cfg.T - 1:
        raise ValueError('Incomplete training run')
    expected = rounds[-1]['test_metrics']['test_acc']
    print(folder, correct, total, 'recorded', expected, 'reloaded', 100*correct/total)
    if correct != round(expected*total/100):
        raise ValueError('Checkpoint accuracy did not reproduce on this device')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--dataset_root')
    args = parser.parse_args()
    evaluate(args.folder, args.dataset_root)
