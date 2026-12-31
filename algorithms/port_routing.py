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
    adapters = True

    def adapt(self, n, m):
        m.router.register_buffer("phi", m.router.weight.new_zeros(m.num_experts))
        m.router.k = m.top_k
        m.router.register_forward_hook(global_dmr)

    def prepare_round(self, model):
        super().prepare_round(model)
        if self.round == 1:
            self.pseudo = {}
            self.phi = {
                n: m.router.weight.new_zeros(m.num_experts)
                for n, m in self.server_layers.items()
            }

    def setup(self, n, m):
        if not self.arch:
            self.handles.append(
                m.router.register_forward_hook(
                    lambda module, inputs, out: modulate(self.phi[n], m.top_k, out)
                )
            )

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
                p.grad = self.pseudo[k].clone()

    def prepare_weights(self, res):
        k = self.cfg.top_k
        for n in self.names:
            counts = self.stack(n, "counts")
            u = counts * k / counts.sum(1, keepdim=True).clamp_min(1)
            raw = self.sample[:, None] * u / k
            self.expert_w[n] = torch.where(
                raw.sum(0) > 0, normalize(raw), self.sample[:, None]
            )
            usage = self.sample @ u
            target = torch.where(
                usage > 0,
                torch.tanh((k / len(usage)) / usage.clamp_min(1e-9) - 1),
                0.05,
            )
            self.phi[n].lerp_(target, 0.5).clamp_(-1, 1)
            if self.arch:
                self.server_layers[n].router.phi.copy_(self.phi[n])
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
        # One local optimization bucket per prototype. Restrict expert training to the
        # assigned bucket, while training the unmasked router by cross entropy.
        x = F.normalize(inputs[0].detach().flatten(0, 1), dim=-1)
        ids = (x @ self.proto[name].T).argmax(1)
        scores = output.flatten(0, 1)
        self.losses.append(0.1 * F.cross_entropy(scores, ids) / len(self.names))
        self.add(name, "sums", torch.zeros_like(self.proto[name]).index_add_(0, ids, x))
        self.add(name, "count", torch.bincount(ids, minlength=scores.shape[1]).float())
        # Shift just enough to win Top-1, retaining the softmax task gradient.
        with torch.no_grad():
            shift = scores.amax(1, keepdim=True) - scores.gather(1, ids[:, None]) + 1e-4
        return scores.scatter_add(1, ids[:, None], shift).view_as(output)

    def shared_weights(self, k):
        return self.sample if ".router." in k else self.uniform

    def prepare_weights(self, res):
        for n in self.names:
            count = self.stack(n, "count")
            self.expert_w[n] = count / count.sum(0).clamp_min(1)
            observed = F.normalize(self.stack(n, "sums").sum(0), dim=1)
            self.proto[n] = F.normalize(self.proto[n] + observed, dim=1)
            if self.arch:
                self.server_layers[n].router.prototypes.copy_(self.proto[n])
