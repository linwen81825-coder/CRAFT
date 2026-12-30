"""TREC-6 comparison methods. See TREC6.md for protocol differences."""
import copy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import base
from somfed_adapted import SOMFedAdapted


def snapshot(state, keys=None):
    return {k: state[k].detach().to('cpu', copy=True) for k in
            (state if keys is None else keys)}


def mix(values, weights):
    matrix = torch.stack(values)
    return (weights @ matrix.flatten(1)).reshape(*weights.shape[:-1], *matrix.shape[1:])


def eda_weights(counts):
    unit = F.normalize(counts.float(), dim=1)
    scores = (unit @ unit.T).sum(1)
    return scores / scores.sum() if scores.sum() > 0 else torch.full_like(scores, 1 / len(scores))


def proxy_weights(proxies, peers, temperature):
    """Eqs. 8–10, including self and ties at rank P+1."""
    unit = F.normalize(proxies.float(), dim=1)
    similarity = unit @ unit.T
    similarity.fill_diagonal_(1.)
    if peers == 0:
        return torch.eye(len(unit), device=unit.device)
    floor = similarity.topk(min(peers+1, len(unit))).values[:, -1:]
    return (similarity / temperature).masked_fill(similarity < floor, -torch.inf).softmax(1)


class PrivateState:
    """Local parameters are never initialized from an evaluation mixture."""
    def __init__(self, cfg, model, data):
        self.cfg, self.model = cfg, model
        self.clients = {}
        self.active = []
        self.initial = snapshot(model.state_dict(), [k for k in model.state_dict() if self.private(k)])

    def restore_client(self, model, cid):
        model.load_state_dict(self.clients.get(cid, self.initial), strict=False)

    def checkpoint(self):
        return dict(server=self.model.state_dict(), clients=self.clients, initial=self.initial,
                    active=self.active)

    def predict(self, x):
        if not self.active:
            return self.model(x)
        # Average predictive distributions only. No private parameters enter the server state.
        total = x.new_zeros((len(x), self.cfg.num_classes), dtype=torch.float32)
        for cid in self.active:
            private = {k: v.to(x.device) for k, v in self.clients[cid].items()}
            total += torch.func.functional_call(self.model, private, (x,)).softmax(1)
        return (total / len(self.active)).clamp_min(1e-12).log()


class FedVLAEDA(PrivateState):
    requires_activation_counts = True

    def private(self, key):
        return key.startswith(('embedding.', 'embedding_proj.', 'head.'))

    @torch.no_grad()
    def aggregate(self, server, res):
        uploads = res['models']
        self.active = list(uploads)
        device = self.cfg.device
        by_block = {i: eda_weights(torch.tensor([res['expert_token_counts'][c][i]
                                                for c in uploads], device=device))
                    for i in self.cfg.moe_layers}
        res['method_stats'] = {'layer_weights': {i: w.tolist() for i, w in by_block.items()}}
        uniform = torch.full((len(uploads),), 1 / len(uploads), device=device)
        for c, state in uploads.items():
            self.clients[c] = snapshot(state, self.initial)
        for k, target in server.model.state_dict().items():
            if k in self.initial:
                continue
            # Dense blocks have no selection vector.
            block = int(k.split('.')[1]) if k.startswith('blocks.') else None
            target.copy_(mix([s[k] for s in uploads.values()], by_block.get(block, uniform)))


class FedMoEDA(PrivateState):
    def __init__(self, cfg, model, data):
        super().__init__(cfg, model, data)
        self.proxies = {}
        self.round = 0

    def private(self, key):
        return '.router.' in key or '.experts.' in key or key.startswith('head.')

    @torch.no_grad()
    def aggregate(self, server, res):
        uploads = res['models']
        states = list(uploads.values())
        n, e = len(states), self.cfg.num_experts
        stats = res.setdefault('method_stats', {})
        for layer in self.cfg.moe_layers:
            prefix = f'blocks.{layer}.ffn.'
            router = prefix + 'router.weight'
            # Re-index stale proxy rows by client ID as the participating set changes.
            current = [s[router] for s in states]
            rows = current if self.cfg.refresh == 1 else [
                self.proxies.get((cid, layer), w).to(w.device)
                for cid, w in zip(uploads, current)]
            weights = proxy_weights(torch.cat(rows), self.cfg.peers, self.cfg.temperature)
            ids = torch.arange(n*e, device=weights.device) % e
            cross = ids[:, None] != ids[None, :]
            stats[f'layer_{layer}'] = {
                'cross_index_mass': float(weights[cross].sum()/len(ids)),
                'self_mass': float(weights.diag().mean()),
                'entropy': float(torch.special.entr(weights).sum(1).mean())}
            if self.cfg.refresh != 1:
                for cid, w in zip(uploads, current):
                    if self.round % self.cfg.refresh == 0 or (cid, layer) not in self.proxies:
                        self.proxies[cid, layer] = w.cpu().clone()
            for suffix in server.model.blocks[layer].ffn.experts[0].state_dict():
                keys = [f'{prefix}experts.{i}.{suffix}' for i in range(e)]
                mixed = mix([s[k] for s in states for k in keys], weights)
                for i, s in enumerate(states):
                    for j, k in enumerate(keys):
                        s[k] = mixed[i*e+j]
        self.round += 1
        for cid, s in uploads.items():
            self.clients[cid] = snapshot(s, self.initial)
        self.active = list(uploads)
        # Eq. 5 for backbone.
        for k, v in server.model.state_dict().items():
            if k not in self.initial:
                v.copy_(torch.stack([s[k] for s in states]).mean(0))


def reserve(cfg, data):
    """Hold out only surplus examples, preserving every client's minimum."""
    split = data['split_dict']['train']
    rng = np.random.default_rng(cfg.seed)
    pool = [int(i) for ids in split.values() for i in rng.permutation(ids)[cfg.min_samples:]]
    if not 0 < cfg.public_size <= len(pool):
        raise ValueError(f'public_size must be in [1,{len(pool)}]')
    public = sorted(map(int, rng.choice(pool, cfg.public_size, replace=False)))
    excluded = set(public)
    for c, ids in split.items():
        split[c] = [int(i) for i in ids if i not in excluded]
    cfg.public_indices = public
    cfg.data_train = sum(map(len, split.values()))
    cfg.sample_weights = base.cal_sample_weights(cfg, data)
    return torch.utils.data.Subset(data['train'], public)


class FedMoE(PrivateState):
    """IJCAI 2025 Alg. 1. Each expert, including the main expert, is a full model."""
    def private(self, key):
        return True

    def __init__(self, cfg, model, data):
        super().__init__(cfg, model, data)
        self.public = reserve(cfg, data)
        self.bank = [model.eval()] + [copy.deepcopy(model) for _ in range(cfg.routed)]
        self.gate = base.SwitchSmall8(cfg)
        self.gate.head = nn.Linear(cfg.dim, cfg.routed)
        self.gate.to(cfg.device)
        self.alpha = nn.Parameter(torch.tensor(.5, device=cfg.device))
        self.opt = torch.optim.AdamW([*self.gate.parameters(), self.alpha],
                                     lr=cfg.gate_lr, weight_decay=0.)
        self.probe = copy.deepcopy(model).eval()

    def checkpoint(self):
        return dict(bank=[m.state_dict() for m in self.bank],
                    gate=self.gate.state_dict(), alpha=self.alpha.detach(), clients=self.clients)

    def combine(self, x, q, inference=False):
        with torch.no_grad():
            p = torch.stack([m(x).softmax(-1) for m in self.bank], 1)
        if inference:
            values, ids = q.topk(self.cfg.infer_k)
            q = torch.zeros_like(q).scatter(1, ids, values.softmax(1))
        pred = (1-self.alpha)*p[:, 0] + self.alpha*(q.unsqueeze(-1)*p[:, 1:]).sum(1)
        return pred.clamp_min(1e-12).log()

    def predict(self, x):
        self.gate.eval()
        return self.combine(x, self.gate(x).softmax(1), True)

    @torch.no_grad()
    def update_bank(self, uploads, correlation):
        weights = torch.cat([correlation.new_full((1, len(uploads)), 1/len(uploads)),
                             correlation.softmax(1)])
        states = [m.state_dict() for m in self.bank]
        for k in states[0]:
            updates = mix([s[k] for s in uploads.values()], weights)
            for state, update in zip(states, updates):
                state[k].lerp_(update, self.cfg.moving)

    @torch.no_grad()
    def sync(self, uploads, correlation):
        weights = torch.cat([(1-self.alpha).expand(1, len(uploads)),
                             self.alpha*correlation]).softmax(0).T
        states = [m.state_dict() for m in self.bank]
        for k in states[0]:
            updates = mix([s[k] for s in states], weights)
            for state, update in zip(uploads.values(), updates):
                state[k].lerp_(update, 1-self.cfg.moving)
        for c, s in uploads.items():
            self.clients[c] = snapshot(s)

    def aggregate(self, server, res):
        uploads = res['models']
        loader = base.init_data_loader(self.cfg, self.public)
        it = iter(loader)
        for _ in range(self.cfg.inner_steps):
            batch = next(it, None)
            if batch is None:
                it = iter(loader)
                batch = next(it)
            x, y = base.move_batch_to_device(batch, self.cfg.device)
            self.gate.train()
            with torch.no_grad():
                scores = []
                for state in uploads.values():
                    self.probe.load_state_dict(state)
                    scores.append(self.probe(x).softmax(1).gather(1, y[:, None]))
                confidence = torch.cat(scores, 1)
            q = self.gate(x).softmax(1)
            self.update_bank(uploads, q.detach().T @ confidence)
            entropy = -(q*q.clamp_min(1e-12).log()).sum(1).mean()
            loss = F.nll_loss(self.combine(x, q), y) + .001*entropy
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            with torch.no_grad():
                self.alpha.clamp_(0, 1)
        self.gate.eval()
        with torch.no_grad():
            corr = self.gate(x).softmax(1).T @ confidence
            self.sync(uploads, corr)
            res['method_stats'] = {
                'alpha': float(self.alpha),
                'client_weight_entropy': float(torch.special.entr(corr.softmax(1)).sum(1).mean()),
                'gate_entropy': float(entropy.detach())}


def anchor_map(cfg, data):
    """Pick diverse existing clients by farthest-first label proportions."""
    labels = np.asarray(data['train'].labels)
    hist = np.stack([np.bincount(labels[ids], minlength=cfg.num_classes)
                     for ids in (data['split_dict']['train'][i] for i in range(cfg.m))])
    probs = hist / hist.sum(1, keepdims=True)
    chosen = [int(hist.sum(1).argmax())]
    while len(chosen) < cfg.outer:
        distance = np.linalg.norm(probs[:, None] - probs[chosen], axis=-1).min(1)
        distance[chosen] = -1
        chosen.append(int(distance.argmax()))
    return {c: i for i, c in enumerate(chosen)}


class DDOME:
    def __init__(self, cfg, model, data):
        from transformers import BertModel
        self.cfg = cfg
        self.bank = [model.eval()] + [base.SwitchSmall8(cfg).to(cfg.device).eval()
                                     for _ in range(cfg.outer-1)]
        self.anchors = anchor_map(cfg, data)
        cfg.anchor_ids = list(self.anchors)
        revision = ('3aae61fd28c4b219e1c8f72f046a00de6b81bf11'
                    if cfg.encoder == 'kallidavidson/TinyBERT_General_4L_312D' else None)
        cfg.encoder_revision = revision
        self.common = BertModel.from_pretrained(cfg.encoder, revision=revision,
                                                add_pooling_layer=False, use_safetensors=True)
        self.common.requires_grad_(False).eval().to(cfg.device)
        self.rank = nn.Sequential(nn.Linear(self.common.config.hidden_size, cfg.dim),
                                  nn.ReLU(), nn.Linear(cfg.dim, cfg.outer)).to(cfg.device)
        self.features = {}
        self.test_features = self.encode_dataset(data['server_test'])
        self.test_ids = None

    @torch.no_grad()
    def encode(self, x):
        return self.common(input_ids=x, attention_mask=x.ne(0)).last_hidden_state[:, 0]

    def encode_dataset(self, dataset):
        return torch.cat([self.encode(x.to(self.cfg.device))
                          for x, _ in base.init_data_loader(self.cfg, dataset, shuffle=False)])

    def predict(self, x):
        # Treat the whole official test split as one unseen client, independent of batch size.
        if self.test_ids is None:
            self.test_ids = self.rank(self.test_features).softmax(1).sum(0).topk(self.cfg.subset).indices
            self.offset = 0
        z = self.test_features[self.offset:self.offset+len(x)]
        self.offset += len(x)
        chosen = self.test_ids[self.rank(z)[:, self.test_ids].argmax(1)]
        out = z.new_empty(len(x), self.cfg.num_classes)
        for j in self.test_ids.tolist():
            mask = chosen == j
            if mask.any():
                out[mask] = self.bank[j](x[mask])
        if self.offset == len(self.test_features):
            self.test_ids = None
        return out

    def select(self, frac):
        n = min(self.cfg.m, int(np.ceil(frac if frac > 1 else frac*self.cfg.m)))
        other = sorted(set(range(self.cfg.m))-self.anchors.keys())
        a = min(n, len(self.anchors), max(n-len(other), self.cfg.anchor_count))
        return np.r_[np.random.choice(list(self.anchors), a, replace=False),
                     np.random.choice(other, n-a, replace=False)].astype(int)

    def checkpoint(self):
        return dict(bank=[m.state_dict() for m in self.bank], rank=self.rank.state_dict(),
                    encoder=self.cfg.encoder)

    @torch.no_grad()
    def aggregate(self, server, res):
        for j, model in [(-1, self.rank), *enumerate(self.bank)]:
            if j in res['models']:
                model.load_state_dict(res['models'][j])


@torch.no_grad()
def online_mean(acc, key, model, n):
    if key not in acc:
        acc[key] = {k: v.clone() for k, v in model.state_dict().items()}
    else:
        for k, v in model.state_dict().items():
            acc[key][k].lerp_(v, 1/n)


class DDOMEClients(base.Clients):
    def __init__(self, cfg, data, alg):
        super().__init__(cfg, data)
        self.alg = alg

    def local_update(self, model_server, selected_clients, round_t):
        a, cfg = self.alg, self.cfg
        metrics, averages, counts, dispatch = {}, {}, {}, {}
        for cid in map(int, selected_clients):
            ds = base.DatasetSplit(self.datasets, cid)
            if cid not in a.features:
                a.features[cid] = a.encode_dataset(ds)
            features = a.features[cid]
            rank = copy.deepcopy(a.rank)
            anchor = a.anchors.get(cid)
            with torch.no_grad():
                ids = ([anchor] if anchor is not None else
                       rank(features).softmax(1).sum(0).topk(cfg.subset).indices.tolist())
            experts = [copy.deepcopy(a.bank[j]).train() for j in ids]
            for m in experts:
                base.enable_dispatch_counting(m, True)
            opt = base.init_optimizer(cfg, nn.ModuleList([rank, *experts]), round_t)
            total = torch.zeros(4, device=cfg.device)
            seen = 0
            for _ in range(cfg.E):
                for rows in torch.randperm(len(ds)).split(cfg.bs):
                    batch = base._pad_text([ds[i] for i in rows.tolist()])
                    x, y = base.move_batch_to_device(batch, cfg.device)
                    logits = rank(features[rows.to(cfg.device)])
                    pred, aux = zip(*(m(x, return_aux=True) for m in experts))
                    if anchor is None:
                        weights = logits.softmax(1)[:, ids]
                        output = (weights.unsqueeze(-1)*torch.stack(pred, 1)).sum(1)
                        task = F.cross_entropy(output, y)
                    else:
                        output = pred[0]
                        task = F.cross_entropy(output, y) + F.cross_entropy(
                            logits, torch.full_like(y, anchor))
                    balance = cfg.aux_loss_coef*torch.stack(aux).mean()
                    loss = task + balance
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    seen += len(y)
                    total += torch.stack([loss.detach(), task.detach(), balance.detach(),
                                          (output.argmax(1) == y).float().mean()])*len(y)
            loss, task, aux, acc = (total/seen).tolist()
            metrics[cid] = dict(train_loss=loss, train_task_loss=task, train_aux_loss=aux,
                                train_acc=100*acc, num_samples=seen)
            for j, m in zip([-1, *ids], [rank, *experts]):
                counts[j] = counts.get(j, 0)+1
                online_mean(averages, j, m, counts[j])
            tables = [base.collect_layer_token_counts(m) for m in experts]
            dispatch[cid] = {i: np.sum([d[i] for d in tables], axis=0).tolist() for i in tables[0]}
        outer_counts = [counts.get(i, 0) for i in range(cfg.outer)]
        return dict(models=averages, method_stats={'outer_counts': outer_counts},
                    selected_clients=list(map(int, selected_clients)),
                    client_train_metrics=metrics, expert_token_counts=dispatch,
                    lr=base.resolve_round_lr(cfg, round_t))


METHODS = {"somfed_adapted": SOMFedAdapted, 'fedmoe_da': FedMoEDA, 'fedvla_eda': FedVLAEDA, 'ddome': DDOME, 'fed_moe': FedMoE}


def options(parser):
    parser.set_defaults(dataset='trec6')
    parser.add_argument("--threshold", type=float, default=.6)
    parser.add_argument("--clusters", type=int, default=4)
    parser.add_argument("--calibration", type=int, default=128)
    parser.add_argument('--method', required=True, choices=METHODS)
    parser.add_argument('--peers', type=int, default=5)
    parser.add_argument('--temperature', type=float, default=1.)
    parser.add_argument('--refresh', type=int, default=5)
    parser.add_argument('--public_size', type=int, default=128)
    parser.add_argument('--moving', type=float, default=.5)
    parser.add_argument('--routed', type=int, default=3)
    parser.add_argument('--infer_k', type=int, default=2)
    parser.add_argument('--inner_steps', type=int, default=3)
    parser.add_argument('--gate_lr', type=float, default=.0003)
    parser.add_argument('--outer', type=int, default=5)
    parser.add_argument('--subset', type=int, default=2)
    parser.add_argument('--anchor_count', type=int, default=2)
    parser.add_argument('--encoder', default='kallidavidson/TinyBERT_General_4L_312D')


def main():
    args = base.args_parser(configure=options)
    cfg = base.load_cfg(args, args.method)
    if cfg.dataset not in ('trec6', 'subj') or min(cfg.bs, cfg.E, cfg.frac) <= 0:
        raise ValueError('Requires trec6 or subj and positive bs, E, frac')
    if cfg.method == 'fedmoe_da' and (cfg.temperature <= 0 or cfg.peers < 0 or cfg.refresh < 1):
        raise ValueError('Invalid temperature, peers or refresh')
    if cfg.method == 'fed_moe' and not (0 < cfg.moving < 1 and 1 <= cfg.infer_k <= cfg.routed
                                        and cfg.inner_steps >= 1 and cfg.gate_lr > 0):
        raise ValueError('Invalid moving, infer_k, routed, inner_steps or gate_lr')
    if cfg.method == 'ddome' and not (1 <= cfg.subset <= cfg.outer < cfg.m
                                      and 0 < cfg.anchor_count <= cfg.outer):
        raise ValueError('Require 1 <= subset <= outer < m and 1 <= anchor_count <= outer')
    if cfg.method == "somfed_adapted" and not (-1 <= cfg.threshold <= 1 and 1 <= cfg.clusters <= cfg.calibration//4 and cfg.calibration <= base.DATASETS[cfg.dataset][1]):
        raise ValueError("Invalid threshold, clusters or calibration")
    base.set_seed(cfg.seed)
    base.select_device(cfg)
    data = base.init_dataset(cfg)
    method = METHODS[cfg.method]
    server = base.Server(cfg, lambda c, model: method(c, model, data))
    if method is DDOME:
        clients = DDOMEClients(cfg, data, server.algorithm)
        server.select_clients = server.algorithm.select
    else:
        clients = base.Clients(cfg, data)
        clients.restore_client = server.algorithm.restore_client
    base.FL_train(cfg, server, clients, data)
    torch.save(server.algorithm.checkpoint(), Path(cfg.dir_res) / 'final.pt')


if __name__ == '__main__':
    main()
