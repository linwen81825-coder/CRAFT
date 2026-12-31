"""Switch port of FancyAI-SCNU/FedMoE_IJCAI_2025, SENT140 at 26a979d.

See TREC6.md for upstream inconsistencies, the no-main path and public data policy.
"""
import copy

import torch
from torch import nn
from torch.nn import functional as F

import base


def server_to_client(correlation, alpha=None):
    """Rows are routed experts, columns are clients. Optional main expert comes last."""
    routed = correlation.softmax(dim=0)
    if alpha is None:
        return routed
    fixed = (1 - alpha).expand(1, routed.size(1))
    return torch.cat([alpha * routed, fixed]).softmax(dim=0)


def class_entropy(gates, labels, classes):
    hist = gates.T @ F.one_hot(labels, classes).to(gates)
    return -(hist.softmax(1) * hist.log_softmax(1)).sum(1).mean()


def cv2(x):
    return x.var() / (x.mean().square() + 1e-10) if x.numel() > 1 else x.new_zeros(())


def routing(clean, std, k, epsilon):
    """SENT140 noisy top-k, per-batch exploration and differentiable expected load."""
    noisy = clean if std is None else clean + std * torch.randn_like(clean)
    probs = noisy.softmax(1)
    values, indices = probs.topk(min(k + 1, probs.size(1)), dim=1)
    chosen = indices[:, :k]
    if std is not None and torch.rand(()) < epsilon:
        chosen = torch.rand_like(probs).topk(k, dim=1).indices
    gates = torch.zeros_like(probs).scatter(1, chosen, values[:, :k].softmax(1))
    if std is not None and k < probs.size(1):
        # Preserve the reference _prob_in_top_k threshold convention.
        cutoff = torch.where(noisy > values[:, k-1:k], values[:, k-1:k], values[:, k:k+1])
        load = torch.special.ndtr((clean - cutoff) / std).sum(0)
    else:
        load = (gates > 0).float().sum(0)
    return gates, cv2(gates.sum(0)) + cv2(load)


def weighted_states(states, weights):
    """Stream one parameter at a time instead of stacking complete models."""
    for key, prototype in states[0].items():
        flat = torch.stack([s[key].flatten() for s in states])
        yield key, (weights @ flat).view(len(weights), *prototype.shape)


class FedMoE:
    def __init__(self, cfg, model, public):
        self.cfg, self.public = cfg, public
        self.clients = {}
        self.initial = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        self.bank = nn.ModuleList([model] + [copy.deepcopy(model)
                                  for _ in range(cfg.routed + cfg.main_expert - 1)])
        self.probe = copy.deepcopy(model).eval().requires_grad_(False)

        def router():
            # Match both server routers to the client's input modality.
            net = type(model)(cfg)
            net.head = nn.Linear(cfg.dim, cfg.routed)
            return net.to(cfg.device)

        self.gate = router()
        # Upstream does not include w_noise in the SGD parameter groups.
        self.noise = router().requires_grad_(False)
        self.epsilon = .5
        self.alpha = None
        groups = [dict(params=self.gate.parameters(), lr=cfg.gate_lr),
                  dict(params=self.bank.parameters(), lr=cfg.lr)]
        if cfg.main_expert:
            self.alpha = nn.Parameter(torch.tensor(.5, device=cfg.device))
            groups.append(dict(params=[self.alpha], lr=1e-5))
        # 2e-7 weight decay gives the gradient of 1e-7 sum ||theta||^2.
        self.opt = torch.optim.SGD(groups, momentum=.9, weight_decay=2e-7)
        self.reference = [base.move_batch_to_device(b, cfg.device)
                          for b in base.init_data_loader(cfg, public, shuffle=False)]
        self.train_loader = base.init_data_loader(cfg, public)

    def restore_client(self, model, cid):
        model.load_state_dict(self.clients.get(cid, self.initial))

    def checkpoint(self):
        return dict(bank=self.bank.state_dict(), gate=self.gate.state_dict(),
                    alpha=None if self.alpha is None else self.alpha.detach(),
                    clients=self.clients, noise=self.noise.state_dict(), epsilon=self.epsilon)

    def dispatch(self, x, gates):
        # Stable log(sum(g * exp(logit))) on only the selected (example, expert) pairs.
        # Each selected example has exactly k contributions. No fixed sequence length.
        idx = gates.topk(self.cfg.infer_k, dim=1).indices
        parts = x.new_zeros((len(x), self.cfg.infer_k, self.cfg.num_classes),
                            dtype=gates.dtype)
        for j in range(self.cfg.routed):
            row, slot = torch.where(idx == j)
            if row.numel():
                parts[row, slot] = self.bank[j](x[row]) + gates[row, j, None].log()
        logits = torch.logsumexp(parts, dim=1)
        if self.alpha is not None:
            logits = self.alpha * logits + (1-self.alpha) * self.bank[-1](x)
        return logits

    def predict(self, x):
        self.bank.eval()
        self.gate.eval()
        gates, _ = routing(self.gate(x), None, self.cfg.infer_k, 0.)
        return self.dispatch(x, gates)

    @torch.no_grad()
    def confidence(self, uploads):
        columns = []
        for state in uploads.values():
            self.probe.load_state_dict(state)
            columns.append(torch.cat([self.probe(x).softmax(1).gather(1, y[:, None])
                                      for x, y in self.reference]))
        return torch.cat(columns, 1)

    @torch.no_grad()
    def correlation(self, confidence):
        self.gate.eval()
        gates = torch.cat([routing(self.gate(x), None, self.cfg.infer_k, 0.)[0]
                           for x, _ in self.reference])
        return gates.T @ confidence

    @torch.no_grad()
    def update_bank(self, uploads, correlation):
        weights = correlation.softmax(dim=1)
        if self.alpha is not None:
            weights = torch.cat([weights, weights.new_full((1, len(uploads)), 1/len(uploads))])
        targets = [net.state_dict() for net in self.bank]
        for key, rows in weighted_states(list(uploads.values()), weights):
            for target, row in zip(targets, rows, strict=True):
                target[key].lerp_(row, self.cfg.moving)

    @torch.no_grad()
    def sync(self, uploads, correlation):
        # Upstream overwrites the selected clients, without a second moving average.
        w = server_to_client(correlation, self.alpha).T
        for cid in uploads:
            self.clients[cid] = {}
        for key, rows in weighted_states([m.state_dict() for m in self.bank], w):
            for cid, row in zip(uploads, rows.cpu(), strict=True):
                self.clients[cid][key] = row.clone()

    def fit_server(self):
        self.bank.train()
        self.gate.train()
        for _ in range(self.cfg.server_epochs):
            for batch in self.train_loader:
                x, y = base.move_batch_to_device(batch, self.cfg.device)
                self.epsilon = max(.01, self.epsilon - .49/10000)
                self.opt.zero_grad(set_to_none=False)
                gates, balance = routing(self.gate(x), F.softplus(self.noise(x)) + .01,
                                         self.cfg.infer_k, self.epsilon)
                logits = self.dispatch(x, gates)
                entropy = class_entropy(gates, y, self.cfg.num_classes)
                loss = F.cross_entropy(logits, y) + balance + self.cfg.gate_entropy * entropy
                loss.backward()
                self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        return float(loss.detach())

    def aggregate(self, server, res):
        uploads = res['models']
        confidence = self.confidence(uploads)
        corr = self.correlation(confidence)
        for _ in range(self.cfg.inner_steps):
            self.update_bank(uploads, corr)
            loss = self.fit_server()
            corr = self.correlation(confidence)
        self.sync(uploads, corr)
        res['method_stats'] = dict(
            reference_samples=len(confidence), server_loss=loss,
            alpha=None if self.alpha is None else self.alpha.detach().item(),
            epsilon=self.epsilon, routed_weights=corr.softmax(1).tolist(),
            downlink=server_to_client(corr, self.alpha).detach().tolist())
