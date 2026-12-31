"""UB-SMoE and FedWeave, with fixed common K and local token buckets."""

import torch
from torch import nn
from torch.nn import functional as F
from moe_ports import Port, normalize


def modulate(phi, k, scores):
    # With Top-1 no slot can be pinned without disabling balancing altogether.
    adjusted = scores + phi
    if k > 1:
        best = scores.argmax(-1, keepdim=True)
        adjusted = adjusted.scatter(-1, best, scores.gather(-1, best) + 1.0)
    return adjusted


def global_dmr(module, inputs, out):
    return modulate(module.phi, module.k, out)


class UBSMoE(Port):
    mechanism_options = {
        "ub_sample_power": (1.0, 0.0, 4.0),
        "ub_usage_power": (1.0, 0.0, 4.0),
        "ub_route_strength": (1.0, 0.0, 4.0),
    }
    options = {
        "ub_momentum": (0.5, 0.0, 1.0),
        "ub_pseudo": (1.0, 0.0, 10.0),
        **mechanism_options,
    }
    adapters = True

    def __init__(self, cfg, model):
        if cfg.port_variant == "architecture":
            for key, (default, _, _) in self.mechanism_options.items():
                if cfg.get(key, default) != default:
                    raise ValueError(f"{key} applies only to ub_smoe mechanism")
            self.options = {
                k: v for k, v in self.options.items() if k not in self.mechanism_options
            }
        super().__init__(cfg, model)
        self.alpha = cfg.get("ub_sample_power", 1.0)
        self.beta = cfg.get("ub_usage_power", 1.0)
        self.strength = cfg.get("ub_route_strength", 1.0)
        # Non-persistent in mechanism mode: feedback is optimizer state.
        for m in model.moe_layers():
            self.install(m)

    def install(self, m):
        m.router.register_buffer(
            "phi", m.router.weight.new_zeros(m.num_experts), persistent=self.arch
        )
        m.router.k = m.top_k
        if self.strength > 0:
            m.router.register_forward_hook(global_dmr)

    def prepare_round(self, model):
        super().prepare_round(model)
        if self.round == 1:
            self.pseudo = {}
            self.phi = {
                n: m.router.weight.new_zeros(m.num_experts)
                for n, m in self.server_layers.items()
            }

    @torch.no_grad()
    def observe(self, n, x, scores, rows):
        e = scores.shape[-1]
        picks = scores.softmax(-1).topk(self.cfg.top_k).indices
        self.add(n, "counts", torch.bincount(picks.flatten(), minlength=e).float())

    @torch.no_grad()
    def before_step(self, model):
        # base.MoEFFN skips unselected experts entirely, leaving their gradients None.
        # All clients share K, so sqrt(K_bar/K_i) = 1.
        for k, p in model.named_parameters():
            if k in self.pseudo and p.grad is None:
                p.grad = self.pseudo[k] * self.cfg.ub_pseudo

    def expert_weights(self, u, k):
        # Retain the original arithmetic at the default setting.
        sample = self.sample[:, None]
        if self.alpha == self.beta == 1.0:
            raw = sample * u / k
            return torch.where(raw.sum(0) > 0, normalize(raw), sample)

        # Powers of relative sample sizes give the same normalized weights.
        # beta=0 includes idle clients. Never rely on a library's 0**0 rule.
        prior = sample
        if self.alpha != 1:
            prior = normalize((sample / sample.max()).pow(self.alpha))
        if self.beta == 0:
            return prior.expand_as(u)
        raw = prior * (u / k).pow(self.beta)
        total = raw.sum(0)
        return torch.where(total > 0, raw / total.masked_fill(total == 0, 1), prior)

    def prepare_weights(self, res):
        k = self.cfg.top_k
        for n in self.names:
            counts = self.stack(n, "counts")
            u = counts * k / counts.sum(1, keepdim=True).clamp_min(1)
            self.expert_w[n] = self.expert_weights(u, k)
            usage = self.sample @ u
            target = torch.where(
                usage > 0,
                torch.tanh((k / len(usage)) / usage.clamp_min(1e-9) - 1),
                0.05,
            )
            self.phi[n].lerp_(target, 1 - self.cfg.ub_momentum).clamp_(-1, 1)
            # Scale only the logit correction, never the EMA state itself.
            self.server_layers[n].router.phi.copy_(self.phi[n] * self.strength)
        if not self.arch and self.cfg.ub_pseudo == 0:
            self.pseudo = {}
            return
        self.pseudo = {k: self.state[k].clone() for k in self.groups}

    def after_merge(self, res):
        if res["lr"] <= 0:
            self.pseudo = {}
        for k, p in self.pseudo.items():
            p.sub_(self.state[k]).div_(res["lr"])


class PrototypeRouter(nn.Linear):
    def forward(self, x):
        cosine = F.normalize(x, dim=-1) @ self.prototypes.T
        return super().forward(x) + cosine


class FedWeave(Port):
    options = {"weave_ce": (0.1, 0.0, 10.0), "weave_momentum": (0.5, 0.0, 1.0)}
    adapters = True

    def adapt(self, n, m):
        old = m.router
        router = PrototypeRouter(
            old.in_features, old.out_features, bias=old.bias is not None
        ).to(old.weight)
        router.load_state_dict(old.state_dict())
        router.register_buffer("prototypes", F.normalize(old.weight.detach(), dim=1))
        m.router = router

    def prepare_round(self, model):
        super().prepare_round(model)
        if self.round == 1:
            self.proto = {
                n: F.normalize(m.router.weight.detach(), dim=1)
                for n, m in self.server_layers.items()
            }

    def route(self, name, module, inputs, output):
        # Online spherical clustering provides targets, not forced dispatches.
        x = F.normalize(inputs[0].detach().flatten(0, 1), dim=-1)
        ids = (x @ self.proto[name].T).argmax(1)
        scores = output.flatten(0, 1)
        self.losses.append(
            self.cfg.weave_ce * F.cross_entropy(scores, ids) / len(self.names)
        )
        self.add(name, "sums", torch.zeros_like(self.proto[name]).index_add_(0, ids, x))
        self.add(
            name, "assigned", torch.bincount(ids, minlength=scores.shape[1]).float()
        )
        # Train and evaluate with the same router. Weight experts by real traffic.
        chosen = scores.detach().softmax(-1).topk(self.cfg.top_k).indices
        self.add(
            name,
            "count",
            torch.bincount(chosen.flatten(), minlength=scores.shape[1]).float(),
        )

    def prepare_weights(self, res):
        for n in self.names:
            count = self.stack(n, "count")
            self.expert_w[n] = count / count.sum(0).clamp_min(1)
            observed = F.normalize(self.stack(n, "sums").sum(0), dim=1)
            updated = F.normalize(
                torch.lerp(self.proto[n], observed, 1 - self.cfg.weave_momentum), dim=1
            )
            active = self.stack(n, "assigned").sum(0) > 0
            self.proto[n] = torch.where(active[:, None], updated, self.proto[n])
            if self.arch:
                self.server_layers[n].router.prototypes.copy_(self.proto[n])
