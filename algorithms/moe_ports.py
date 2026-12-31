"""Shared integration for Switch FL baselines. No changes to base's training loop."""

import argparse
import sys
from functools import partial

import torch
from torch import nn
import math

import base


class LowRank(nn.Module):
    """Preserve the initialized FFN at step zero. Train the random base jointly."""

    def __init__(self, linear, rank, fixed_a=False):
        super().__init__()
        self.base = linear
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
    options = {}

    def __init__(self, cfg, model):
        super().__init__(cfg, model)
        self.arch = cfg.port_variant == "architecture"
        for key, (default, low, high) in self.options.items():
            v = cfg.get(key, default)
            if (
                not math.isfinite(v)
                or not low <= v <= high
                or (type(default) == int and type(v) != int)
            ):
                raise ValueError(
                    f"{key} must be in [{low},{high}] with type {type(default).__name__}"
                )
            cfg[key] = v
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
        # Use the exact partition counts used by expert_fedavg, independent of local epochs.
        sizes = self.cfg.get("sample_weights")
        self.size = torch.tensor(
            [
                (
                    sizes[i]
                    if sizes is not None
                    else res["client_train_metrics"][i]["num_samples"]
                )
                for i in ids
            ],
            device=self.device,
            dtype=torch.float32,
        )
        # Preserve sample count scale for task-aware clustering.
        if sizes is not None:
            self.size *= float(self.cfg.get("data_train", 1))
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
        return self.sample

    def after_merge(self, res):
        pass


class Control(Port):
    """First character is shared weighting, second is expert weighting."""

    def begin_client(self, model):
        self.stats = {}
        self.handles = []

    def shared_weights(self, k):
        return self.sample if self.cfg.control[0] == "s" else self.uniform

    def prepare_weights(self, res):
        w = self.sample if self.cfg.control[1] == "s" else self.uniform
        self.expert_w = {
            n: w[:, None].expand(-1, m.num_experts)
            for n, m in self.server_layers.items()
        }


def main():
    from port_evidence import FedEMoE, FedMoE
    from port_routing import UBSMoE, FedWeave
    from port_fedtar import FedTAR

    methods = dict(
        control=Control,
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
    parser.add_argument(
        "variant", choices=["mechanism", "architecture", "ss", "uu", "su", "us"]
    )
    for method in methods.values():
        for key, (default, _, _) in method.options.items():
            parser.add_argument(
                "--" + key,
                type=type(default),
                help=f"{method.__name__}, default {default}",
            )
    parser.add_argument("--port_rank", type=int, default=8)
    opts, rest = parser.parse_known_args()
    control = opts.method == "control"
    if control != (opts.variant in ("ss", "uu", "su", "us")):
        parser.error(
            "control requires ss/uu/su/us; other methods require mechanism/architecture"
        )
    method = methods[opts.method]
    overrides = {
        k: v
        for k, v in vars(opts).items()
        if k not in ("method", "variant", "port_rank") and v is not None
    }
    if overrides.keys() - method.options.keys():
        parser.error("Option does not apply to this method")
    if opts.port_rank < 1:
        parser.error("port_rank must be positive")
    sys.argv[1:] = rest
    name = f"expert_{opts.method}_{opts.variant}_v2"
    args = base.args_parser(name)
    cfg = base.load_cfg(args, name)
    cfg.update(overrides)
    if control:
        cfg.control = opts.variant
    cfg.port_variant = opts.variant
    cfg.port_rank = opts.port_rank
    base.run_experiment(cfg, methods[opts.method])


if __name__ == "__main__":
    sys.modules["moe_ports"] = sys.modules[__name__]
    main()
