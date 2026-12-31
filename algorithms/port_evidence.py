"""Class-conditioned ports of FedEMoE (CIKM) and Fed-MoE (IJCAI)."""

from copy import deepcopy
from functools import partial
import torch
from torch import nn
from torch.nn import functional as F
from moe_ports import Port, normalize, merge


class Confidence(Port):
    def begin_client(self, model):
        super().begin_client(model)
        self.handles.append(model.head.register_forward_hook(self.capture))

    def capture(self, module, inputs, out):
        self.batch["confidence"] = (
            out.detach().softmax(-1).gather(1, self.labels[:, None]).squeeze(1)
        )


def egca(signature):
    # [clients, experts, classes]. Active classes contribute equally.
    total = signature.sum(0)
    by_class = signature / total.clamp_min(1e-12)
    return normalize(by_class.sum(-1)), torch.where(
        total > 0, by_class, 1 / len(signature)
    )


def evidence_router(module, inputs, output):
    # base.MoEFFN subsequently applies softmax. log(alpha) yields alpha / sum(alpha).
    return (1 + F.softplus(output)).log()


class FedEMoE(Port):
    options = {
        "evidence_loss": (0.1, 0.0, 10.0),
        "diversity_threshold": (0.5, 1e-6, 1.0),
    }

    def __init__(self, cfg, model):
        super().__init__(cfg, model)
        for layer in model.moe_layers():
            layer.router.register_forward_hook(evidence_router)

    def adapt(self, n, m):
        for e in m.experts:
            e.evidence = nn.Linear(self.cfg.dim, self.cfg.num_classes).to(
                m.router.weight
            )

    def begin_client(self, model):
        self.readout = model.head
        super().begin_client(model)

    def setup(self, n, m):
        if self.arch and hasattr(self, "pool"):
            m.experts.load_state_dict(self.pool[self.index % len(self.pool)][n])
        for i, e in enumerate(m.experts):
            self.handles.append(
                e.register_forward_hook(partial(self.expert_output, n, i))
            )

    def observe(self, n, x, scores, rows):
        idx = scores.softmax(-1).topk(self.cfg.top_k).indices
        self.batch[n] = (idx, rows)
        bins = idx * self.cfg.num_classes + self.labels[rows, None]
        shape = (self.cfg.num_experts, self.cfg.num_classes)
        self.add(
            n,
            "count",
            torch.bincount(bins.flatten(), minlength=shape[0] * shape[1])
            .view(shape)
            .float(),
        )

    def expert_output(self, n, i, expert, inputs, out):
        idx, rows = self.batch[n]
        labels = self.labels[rows[(idx == i).any(1)]]
        # Same output width as the global classifier. Mechanism mode reuses
        # its detached projection so supervision remains specific to this expert.
        logits = (
            expert.evidence(out)
            if self.arch
            else F.linear(out, self.readout.weight.detach(), self.readout.bias.detach())
        )
        alpha = 1 + F.softplus(logits)
        strength = alpha.sum(-1)
        selected = alpha.gather(1, labels[:, None]).squeeze(1)
        self.losses.append(
            (torch.digamma(strength) - torch.digamma(selected)).sum()
            * self.cfg.evidence_loss
            / (len(rows) * self.cfg.top_k * len(self.names))
        )
        evidence = out.new_zeros(self.cfg.num_experts, self.cfg.num_classes)
        evidence[i].scatter_add_(0, labels, selected.detach() - 1)
        self.add(n, "evidence", evidence)

    def prepare_weights(self, res):
        self.class_w = {}
        signatures = {}
        for n in self.names:
            signatures[n] = self.stack(n, "evidence") / self.stack(
                n, "count"
            ).clamp_min(1)
            self.expert_w[n], self.class_w[n] = egca(signatures[n])
        if not self.arch:
            return
        # Keep a pool of expert banks only. The shared Transformer is always common.
        size = len(self.uploads)
        vectors = F.normalize(
            torch.cat([s.flatten(1) for s in signatures.values()], 1), dim=1
        )
        self.pool = []
        # Partition the entire cohort before padding small parent groups.
        order = torch.randperm(size, generator=self.rng)
        for group in order.tensor_split(min(4, size)):
            ids = group.tolist()
            if len(ids) < 3:
                ids.extend(i for i in order.tolist() if i not in ids)
                ids = ids[:3]
            v = vectors[ids]
            diversity = (
                (1 - v @ v.T).triu(1).sum() * 2 / max(len(ids) * (len(ids) - 1), 1)
            )
            fuse = torch.rand((), generator=self.rng).item() < float(diversity) / (
                2 * self.cfg.diversity_threshold
            )
            bank = {}
            for n, m in self.server_layers.items():
                feat, cls = egca(signatures[n][ids])
                choices = torch.randint(
                    len(ids), (m.num_experts,), generator=self.rng
                ).tolist()
                children = {}
                for key, old in m.experts.state_dict().items():
                    e = int(key.split(".")[0])
                    full = f"{n}.experts.{key}"
                    if fuse:
                        w = cls[:, e] if ".evidence." in key else feat[:, e]
                        if w.ndim == 2 and old.ndim == 2:
                            w = w.unsqueeze(-1)
                        value = old.clone()
                        merge(
                            value,
                            [self.uploads[i][full] for i in ids],
                            w,
                            self.expert_step_size,
                        )
                    else:
                        parent = self.uploads[ids[choices[e]]][full]
                        value = old.lerp(parent, float(self.expert_step_size))
                    children[key] = value
                bank[n] = children
            self.pool.append(bank)
        # Average the pool for global evaluation. Never evaluate a selected client.
        for n, m in self.server_layers.items():
            for key, old in m.experts.state_dict().items():
                old.copy_(torch.stack([b[n][key] for b in self.pool]).mean(0))

    def weights(self, k, n, e):
        if self.arch:
            # Pool has already applied the server step.
            return None
        return super().weights(k, n, e)


def fixed_residual(layer, inputs, out):
    return torch.lerp(layer.fixed(inputs[0]), out, layer.mix.sigmoid())


class FedMoE(Confidence):
    options = {"match_temperature": (0.1, 1e-6, 100.0), "gate_loss": (0.1, 0.0, 10.0)}

    def __init__(self, cfg, model):
        super().__init__(cfg, model)
        self.targets = {}
        self.return_w = {}

    def adapt(self, n, m):
        m.fixed = deepcopy(m.experts[0]).requires_grad_(False)
        m.mix = nn.Parameter(m.router.weight.new_tensor(0.0))
        m.register_forward_hook(fixed_residual)

    def set_client_id(self, i):
        self.client_id = i

    @torch.no_grad()
    def setup(self, n, m):
        if not self.arch:
            return
        # Tie local FFNs to one compact trainable expert. Keep K and router dimensions.
        w = self.return_w.get((self.client_id, n))
        if w is None:
            w = m.router.weight.new_full((m.num_experts,), 1 / m.num_experts)
        compact = deepcopy(m.experts[0])
        for key, t in compact.state_dict().items():
            merge(t, [e.state_dict()[key] for e in m.experts], w, 1)
        m.experts = nn.ModuleList([compact] * m.num_experts)

    def observe(self, n, x, scores, rows):
        if n in self.targets:
            # Distill the server class-to-expert match locally; no public data split.
            target = self.targets[n][self.labels[rows]]
            ce = -(target * scores.log_softmax(-1)).sum(1)
            self.losses.append(self.cfg.gate_loss * ce.mean() / len(self.names))
        with torch.no_grad():
            gates = self.server_layers[n].router(x).softmax(-1)
        self.add(
            n,
            "gate",
            F.one_hot(self.labels[rows], self.cfg.num_classes).float().T @ gates,
        )
        self.add(
            n,
            "tokens",
            torch.bincount(self.labels[rows], minlength=self.cfg.num_classes).float(),
        )

    def penalty(self, local, anchor):
        labels = F.one_hot(self.labels, self.cfg.num_classes).float()
        self.add(self.names[0], "conf", labels.T @ self.batch["confidence"])
        self.add(self.names[0], "samples", labels.sum(0))
        return super().penalty(local, anchor)

    def prepare_weights(self, res):
        n0 = self.names[0]
        confidence = self.stack(n0, "conf") / self.stack(n0, "samples").clamp_min(1)
        for n in self.names:
            gate = (
                self.stack(n, "gate").sum(0)
                / self.stack(n, "tokens").sum(0).clamp_min(1)[:, None]
            )
            # Match only observed classes. Averaging avoids a preference for
            # clients simply because they cover more classes.
            seen = self.stack(n0, "samples") > 0
            relevance = (confidence @ gate) / seen.sum(1, keepdim=True).clamp_min(1)
            relevance = relevance / self.cfg.match_temperature
            self.expert_w[n] = relevance.softmax(0)
            reverse = relevance.softmax(1)
            # Unseen classes have zero target, hence zero auxiliary gradient.
            self.targets[n] = normalize(confidence).T @ reverse
            self.targets[n][~seen.any(0)] = 0
            if self.arch:
                for i, w in zip(res["models"], reverse):
                    self.return_w[i, n] = w.clone()

    def after_merge(self, res):
        # No server pretraining split. Use a frozen first-round client average
        # as the reference branch from round two onward.
        if self.arch and self.round == 1:
            for n, m in self.server_layers.items():
                for k, t in m.fixed.state_dict().items():
                    merge(
                        t,
                        self.values(f"{n}.experts.0.{k}"),
                        self.sample,
                        self.expert_step_size,
                    )
