"""Shared integration for Switch FL baselines. No changes to base's training loop."""

import argparse
import sys
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

import base


class LowRank(nn.Module):
    """Preserve the initialized FFN at step zero. Only the base projection is frozen."""

    def __init__(self, linear, rank, fixed_a=False):
        super().__init__()
        self.base = linear.requires_grad_(False)
        self.A = nn.Linear(linear.in_features, rank, bias=False).requires_grad_(
            not fixed_a
        )
        self.B = nn.Linear(rank, linear.out_features, bias=False)
        nn.init.zeros_(self.B.weight)
        self.to(linear.weight)

    def forward(self, x):
        return self.base(x) + self.B(self.A(x))


def layers(model):
    return {n: m for n, m in model.named_modules() if isinstance(m, base.MoEFFN)}


def normalize(w):
    total = w.sum(0, keepdim=True)
    return torch.where(
        total > 0, w / total.clamp_min(1e-20), torch.full_like(w, 1 / len(w))
    )


def merge(target, values, weights, step):
    if not step:
        return
    avg = torch.zeros_like(target)
    for v, w in zip(values, weights):
        avg.add_((v - target) * w)
    target.add_(avg, alpha=float(step))


class Port(base.Aggregator):
    adapters = False
    fixed_a = False

    def __init__(self, cfg, model):
        super().__init__(cfg, model)
        self.arch = cfg.port_variant == "architecture"
        self.text = isinstance(model, base.SwitchSmall8)
        self.round = 0
        self.names = list(layers(model))
        if not self.names or getattr(model, "multiple_choice", False):
            raise ValueError(
                "These ports require single-label classification with MoE layers"
            )
        for name, m in layers(model).items():
            if self.arch:
                if self.adapters:
                    for e in m.experts:
                        for attr in ("fc1", "fc2"):
                            setattr(
                                e,
                                attr,
                                LowRank(getattr(e, attr), cfg.port_rank, self.fixed_a),
                            )
                self.adapt(name, m)
        self.trainable = {k for k, p in model.named_parameters() if p.requires_grad}
        self.groups = {}
        for k in sorted(self.trainable):
            if ".experts." in k:
                n, tail = k.split(".experts.")
                self.groups[k] = (n, int(tail.split(".")[0]))
        self.device = next(model.parameters()).device
        self.rng = torch.Generator().manual_seed(cfg.seed)
        self.shared_step_size = cfg.shared_server_lr
        self.expert_step_size = cfg.server_lr

    def adapt(self, name, m):
        pass

    @property
    def local_policy(self):
        return self

    def prepare_round(self, model):
        self.round += 1
        self.index = 0
        self.server_layers = layers(model)

    def begin_client(self, model):
        self.stats = {}
        self.handles = []
        for name, m in layers(model).items():
            self.stats[name] = {}
            self.setup(name, m)
            self.handles.append(
                m.router.register_forward_hook(partial(self.route, name))
            )
        self.index += 1

    def setup(self, name, m):
        pass

    def begin_batch(self, data, labels):
        self.labels = labels
        self.rows = data.ne(0).nonzero(as_tuple=True)[0] if self.text else None
        self.losses = []
        self.batch = {}

    def route(self, name, module, inputs, output):
        scores = output.flatten(0, 1).float()
        rows = (
            self.rows
            if self.text
            else torch.arange(len(self.labels), device=scores.device).repeat_interleave(
                output.shape[1]
            )
        )
        self.observe(name, inputs[0].flatten(0, 1), scores, rows)

    def add(self, n, key, value):
        s = self.stats[n]
        if key in s:
            s[key].add_(value.detach())
        else:
            s[key] = value.detach().clone()

    def penalty(self, local, anchor):
        return sum(self.losses)

    def finish_client(self, model, client_id, uploads):
        for h in self.handles:
            h.remove()
        uploads.setdefault("port_stats", {})[client_id] = self.stats
        self.batch = {}
        self.losses = []

    def stack(self, n, key):
        return torch.stack([s[n][key] for s in self.records])

    def weights(self, k, n, e):
        return self.expert_w[n][:, e]

    def values(self, k):
        return [u[k] for u in self.uploads]

    @torch.no_grad()
    def aggregate(self, server, res):
        ids = list(res["models"])
        self.uploads = [res["models"][i] for i in ids]
        self.records = [res["port_stats"][i] for i in ids]
        self.size = torch.tensor(
            [res["client_train_metrics"][i]["num_samples"] for i in ids],
            device=self.device,
            dtype=torch.float32,
        )
        self.sample = normalize(self.size)
        self.uniform = torch.full_like(self.sample, 1 / len(ids))
        self.state = server.model.state_dict()
        self.expert_w = {}
        self.prepare_weights(res)
        for k in sorted(self.trainable):
            if k in self.groups:
                n, e = self.groups[k]
                w = self.weights(k, n, e)
                if w is None:
                    continue
                step = self.expert_step_size
            else:
                w = self.shared_weights(k)
                step = self.shared_step_size
            merge(self.state[k], self.values(k), w, step)
        self.after_merge(res)
        server.state = server.model.state_dict()
        self.uploads = self.records = self.state = None

    def shared_weights(self, k):
        return self.uniform

    def after_merge(self, res):
        pass


def main():
    from port_evidence import FedEMoE, FedMoE
    from port_routing import UBSMoE, FedWeave
    from port_fedtar import FedTAR

    methods = dict(
        fedemoe=FedEMoE,
        ub_smoe=UBSMoE,
        fed_moe=FedMoE,
        fedtar=FedTAR,
        fedweave=FedWeave,
    )
    parser = argparse.ArgumentParser(
        description="Follow METHOD VARIANT with normal base.py flags",
        allow_abbrev=False,
    )
    parser.add_argument("method", choices=methods)
    parser.add_argument("variant", choices=["mechanism", "architecture"])
    parser.add_argument("--port_rank", type=int, default=8)
    opts, rest = parser.parse_known_args()
    if opts.port_rank < 1:
        parser.error("port_rank must be positive")
    sys.argv[1:] = rest
    name = f"expert_{opts.method}_{opts.variant}"
    args = base.args_parser(name)
    cfg = base.load_cfg(args, name)
    cfg.alg = name
    cfg.port_variant = opts.variant
    cfg.port_rank = opts.port_rank
    base.run_experiment(cfg, methods[opts.method])


if __name__ == "__main__":
    sys.modules["moe_ports"] = sys.modules[__name__]
    main()
