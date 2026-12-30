"""Top-1 Switch adaptations of UB-SMoE and evidential FedEMoE (see TREC6.md)."""
import random
from functools import partial

import torch
from torch.nn import functional as F

import base


def average(values, weights):
    result = torch.zeros_like(values[0])
    for x, w in zip(values, weights, strict=True):
        result.add_(x, alpha=w)
    return result


class SwitchMethod:
    def __init__(self, cfg, model, data):
        self.cfg, self.model, self.data = cfg, model, data
        self.layers = tuple(cfg.moe_layers)
        self.n = cfg.num_experts
        self.experts = {}
        for name in model.state_dict():
            if '.experts.' in name:
                parts = name.split('.')
                self.experts[name] = (int(parts[1]), int(parts[4]))

    def prepare_round(self, model):
        pass

    def restore_client(self, model, cid):
        pass

    def begin_batch(self, data, labels):
        pass


def ub_weights(counts, sizes):
    """Client x expert, with the author's sample-weight fallback for idle experts."""
    p = sizes / sizes.sum()
    u = counts / counts.sum(1, keepdim=True).clamp_min(1)
    raw = p[:, None] * u
    total = raw.sum(0)
    weights = torch.where(total > 0, raw / total.clamp_min(1e-20), p[:, None])
    return weights, total


def modulate(phi, module, inputs, logits):
    return logits + phi


class UBSMoE(SwitchMethod):
    """vantuan5644/UB-SMoE, ub_smoe/{aggregator,trainer,model}.py."""
    requires_activation_counts = True

    def __init__(self, cfg, model, data):
        super().__init__(cfg, model, data)
        self.phi = {i: torch.zeros(self.n, device=cfg.device) for i in self.layers}
        self.pg = {}
        self.injected = 0
        # Top-1 with N_p=0. Phi is server state, not a trainable model parameter.
        for i in self.layers:
            model.blocks[i].ffn.router.register_forward_hook(partial(modulate, self.phi[i]))

    def begin_client(self, model):
        pass

    def penalty(self, model, server):
        return 0.

    @torch.no_grad()
    def after_backward(self, model):
        # base.MoEFFN skips unselected experts and zero_grad sets grads to None.
        if not self.pg or self.cfg.pg_scale == 0:
            return
        params = dict(model.named_parameters())
        idle = [k for k in self.pg if params[k].grad is None]
        if not idle:
            return
        real_norm = torch.stack([p.grad.norm() for p in params.values()
                                 if p.grad is not None]).norm()
        idle_norm = torch.stack([self.pg[k].norm() for k in idle]).norm()
        scale = self.cfg.pg_scale * real_norm / idle_norm.clamp_min(1e-12)
        for k in idle:
            params[k].grad = self.pg[k] * scale
        self.injected += len(idle)

    def finish_client(self, model, cid, res):
        pass

    @torch.no_grad()
    def aggregate(self, server, res):
        ids = res['selected_clients']
        uploads = [res['models'][i] for i in ids]
        sizes = torch.tensor([self.cfg.sample_weights[i] for i in ids], dtype=torch.float64)
        common = (sizes / sizes.sum()).tolist()
        by_layer = {}
        for i in self.layers:
            counts = torch.tensor([res['expert_token_counts'][c][i] for c in ids])
            weights, usage = ub_weights(counts, sizes)
            by_layer[i] = weights.T.tolist()
            target = torch.where(usage > 1e-8, (1 / (self.n * usage.clamp_min(1e-8)) - 1).tanh(), .05)
            self.phi[i].lerp_(target.to(self.phi[i]), .5)
        for k, old in server.model.state_dict().items():
            weights = common
            if k in self.experts:
                layer, expert = self.experts[k]
                weights = by_layer[layer][expert]
            new = average([m[k] for m in uploads], weights)
            if k in self.experts:
                # Uniform K=1 makes rho=1. Common step denominator cancels in norm rescaling.
                self.pg[k] = old - new
            old.copy_(new)
        res['method_stats'] = dict(phi={i: v.tolist() for i, v in self.phi.items()},
                                   pg_parameter_injections=self.injected)
        self.injected = 0

    @torch.no_grad()
    def load_checkpoint(self, state):
        """Restore the tensors in place so the router hooks see the saved bias."""
        self.model.load_state_dict(state['server'])
        for i, phi in self.phi.items():
            phi.copy_(state['phi'][i])
        self.pg = {k: g.to(self.cfg.device) for k, g in state['pseudo_gradients'].items()}

    def checkpoint(self):
        return dict(server=self.model.state_dict(), phi=self.phi, pseudo_gradients=self.pg)


def edl_penalty(logits, labels, anneal):
    """EDL expected MSE plus KL to Dir(1), leaving CE to base.py."""
    y = F.one_hot(labels, logits.size(-1)).to(logits)
    evidence = F.softplus(logits)
    alpha = evidence + 1
    strength = alpha.sum(-1, keepdim=True)
    p = alpha / strength
    mse = ((p-y).square() + p*(1-p)/(strength+1)).sum(-1)
    a = 1 + (1-y)*evidence
    kl = torch.distributions.kl_divergence(
        torch.distributions.Dirichlet(a), torch.distributions.Dirichlet(torch.ones_like(a)))
    return (mse + .1*anneal*kl).mean()


def evidence_weights(sig):
    """Parent x expert x class -> parent x expert, averaging supported classes."""
    total = sig.sum(0)
    weights = (sig / total.clamp_min(1e-12)).sum(-1)
    mass = weights.sum(0)
    return torch.where(mass > 0, weights / mass.clamp_min(1e-12), 1 / len(sig))


def matches(sig, rng):
    """Greedy assignment without reuse. Keep router rows paired with each chosen FFN."""
    m, n, _ = sig.shape
    vectors = F.normalize(sig.flatten(0, 1), dim=1)
    valid = vectors.norm(dim=1) > 0
    available = valid.clone()
    result = []
    for e in range(n):
        anchors = valid[e::n].nonzero().flatten()
        if len(anchors) and available.any():
            scores = vectors @ vectors[int(anchors[0])*n+e]
            j = int(scores.masked_fill(~available, -torch.inf).argmax())
        else:
            j = rng.randrange(m)*n+e
        available[j] = False
        result.append(divmod(j, n))
    return result


class FedEMoE(SwitchMethod):
    """Stephen-Chow1/FedEMoE-CIKM, experiments/{client,egca,server}.py."""
    def __init__(self, cfg, model, data):
        super().__init__(cfg, model, data)
        self.pool = []
        self.slot = self.round = 0
        self.rng = random.Random(cfg.seed)

    def restore_client(self, model, cid):
        if self.pool:
            model.load_state_dict(self.pool[self.slot])
        self.slot += 1
        self.local_size = len(base.DatasetSplit(self.data, cid))

    def begin_client(self, model):
        self.seen = 0
        def capture(module, inputs, logits):
            self.logits = logits
        self.handle = model.head.register_forward_hook(capture)

    def begin_batch(self, data, labels):
        self.labels = labels

    def penalty(self, model, server):
        epoch = self.round * self.cfg.E + self.seen // self.local_size
        self.seen += len(self.labels)
        return edl_penalty(self.logits, self.labels, min(1., epoch / 10))

    @torch.no_grad()
    def finish_client(self, model, cid, res):
        self.handle.remove()
        self.logits = None
        # One vote per routed sentence, even if several of its tokens select the same FFN.
        model.eval()
        ds = base.DatasetSplit(self.data, cid)
        sums = torch.zeros(len(self.layers), self.n, self.cfg.num_classes, device=self.cfg.device)
        counts = torch.zeros_like(sums[..., :1])
        routes = {}
        def observe(i, indices, probs):
            routes[i] = indices.reshape(-1)
        for i in self.layers:
            model.blocks[i].ffn.route_observer = partial(observe, i)
        for start in range(0, len(ds), self.cfg.bs):
            x, _ = base._pad_text([ds[j] for j in range(start, min(start+self.cfg.bs, len(ds)))])
            x = x.to(self.cfg.device)
            evidence = F.softplus(model(x))
            rows = x.ne(0).nonzero()[:, 0]
            for j, i in enumerate(self.layers):
                mask = evidence.new_zeros(len(x), self.n)
                mask[rows, routes[i]] = 1
                sums[j] += mask.T @ evidence
                counts[j, :, 0] += mask.sum(0)
        res.setdefault('signatures', {})[cid] = (sums / counts.clamp_min(1)).cpu()

    def child(self, parents, sig, fuse):
        m = len(parents)
        if fuse:
            shared = [1/m]*m
            weights = {i: evidence_weights(sig[:, j]).T.tolist() for j, i in enumerate(self.layers)}
            classes = sig.sum((1, 2))
            total = classes.sum(0)
            head = torch.where(total > 0, classes/total.clamp_min(1e-12), 1/m).T.tolist()
        else:
            mass = sig.flatten(1).sum(1).tolist()
            backbone = self.rng.choices(parents, weights=mass if sum(mass) else None)[0]
            assignment = {i: matches(sig[:, j], self.rng) for j, i in enumerate(self.layers)}

        child = {}
        for k in parents[0]:
            if k in self.experts:
                i, e = self.experts[k]
                if fuse:
                    child[k] = average([p[k] for p in parents], weights[i][e])
                else:
                    src, idx = assignment[i][e]
                    child[k] = parents[src][k.replace(f'.experts.{e}.', f'.experts.{idx}.')]
            elif k.endswith('.router.weight'):
                i = int(k.split('.')[1])
                if fuse:
                    child[k] = torch.stack([average([p[k][e] for p in parents], w)
                                            for e, w in enumerate(weights[i])])
                else:
                    child[k] = torch.stack([parents[s][k][e] for s, e in assignment[i]])
            elif not fuse:
                child[k] = backbone[k]
            elif k.startswith('head.'):
                child[k] = torch.stack([average([p[k][c] for p in parents], w)
                                        for c, w in enumerate(head)])
            else:
                child[k] = average([p[k] for p in parents], shared)
        return child

    @torch.no_grad()
    def aggregate(self, server, res):
        ids = res['selected_clients']
        uploads = [res['models'][i] for i in ids]
        sig = torch.stack([res['signatures'][i] for i in ids])
        vectors = F.normalize(sig.flatten(1), dim=1)
        diversity = float((1 - vectors @ vectors.T).triu(1).sum()) * 2 / max(1, len(ids)*(len(ids)-1))
        prob = min(1., max(0., diversity / (2*self.cfg.egca_tau)))
        self.pool = []
        fused = 0
        for j in range(len(ids)):
            others = [i for i in range(len(ids)) if i != j]
            if not others:
                self.pool.append(uploads[j])
                continue
            selected = self.rng.sample(others, min(4, len(others)))
            fuse = self.rng.random() < prob
            fused += int(fuse)
            self.pool.append(self.child([uploads[i] for i in selected], sig[selected], fuse))
        for k, target in server.model.state_dict().items():
            target.copy_(average([p[k] for p in self.pool], [1/len(ids)]*len(ids)))
        self.round += 1
        self.slot = 0
        res['method_stats'] = dict(fusion_probability=prob, fused=fused, pool_size=len(ids))

    def checkpoint(self):
        return dict(server=self.model.state_dict(), pool=self.pool, round=self.round,
                    pool_rng=self.rng.getstate())
