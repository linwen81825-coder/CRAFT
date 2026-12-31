"""FedTAR adapted from Tingqi0708/FedTAR, fedtar/{routing,aggregation,subspace,runner}.py."""

import torch
from torch.nn import functional as F
from moe_ports import Port, normalize


def clustered(z, size, generator):
    centers = z[torch.randperm(len(z), generator=generator)[:3]]
    for _ in range(20):
        ids = torch.cdist(z, centers).argmin(1)
        new = torch.stack(
            [
                z[ids == j].mean(0) if (ids == j).any() else c
                for j, c in enumerate(centers)
            ]
        )
        if torch.equal(new, centers):
            break
        centers = new
    w = torch.zeros_like(size)
    for j in ids.unique():
        mask = ids == j
        local = z[mask]
        center = local.mean(0)
        intra = (-(local - center).square().sum(1)).softmax(0)
        inter = (-(center - z.mean(0)).square().sum()).exp()
        w[mask] = normalize(intra * size[mask]) * size[mask].sum() * inter
    return normalize(w)


def coefficients(x, size, gram, generator, ridge=1e-4, dim=8, beta=0.5):
    """Compute Δ coefficients using ΔᵀΔ instead of materializing the tall ridge map."""
    xc = x - x.mean(0)
    z = xc @ torch.linalg.svd(xc, full_matrices=False).Vh[:dim].T
    w = clustered(z, size, generator)
    eye = torch.eye(z.size(1), device=z.device, dtype=z.dtype)
    b = torch.linalg.solve(z.T @ z + ridge * eye, z.T).T
    coord = torch.linalg.solve(b.T @ gram @ b + ridge * eye, b.T @ gram @ w)
    return (1 - beta) * normalize(size) + beta * (b @ coord)


class FedTAR(Port):
    adapters = True
    fixed_a = True

    options = {
        "tar_beta": (0.5, 0.0, 1.0),
        "tar_dim": (8, 1, 1024),
        "tar_ridge": (1e-4, 1e-12, 1.0),
    }

    @torch.no_grad()
    def observe(self, n, x, scores, rows):
        p = scores.softmax(-1)
        self.add(n, "mean", p.sum(0))
        e = p.shape[-1]
        pair = p.topk(min(2, e)).indices
        self.add(
            n,
            "pair",
            torch.bincount(pair[:, 0] * e + pair[:, -1], minlength=e * e)
            .float()
            .reshape(e, e),
        )

    def signatures(self, n):
        # Project the same deterministic unit-RMS hidden probes through every
        # uploaded router. Pool no private tokens and consume no training RNG.
        w = torch.stack(self.values(n + ".router.weight"))
        g = torch.Generator().manual_seed(self.cfg.seed + int(n.split(".")[1]))
        probes = torch.randn(128, w.size(-1), generator=g).to(w)
        logits = (
            F.linear(probes, w.flatten(0, 1))
            .reshape(len(probes), len(w), -1)
            .transpose(0, 1)
        )
        if n + ".router.bias" in self.state:
            logits = logits + torch.stack(self.values(n + ".router.bias"))[:, None, :]
        local = self.stack(n, "mean")
        freq = local.sum(1, keepdim=True).clamp_min(1)
        pair = self.stack(n, "pair")
        if pair.size(1) > 1:
            pair = pair + pair.transpose(1, 2)
        # Keep each expert's own usage and top-two co-occurrences.
        return torch.cat(
            [
                local[:, :, None] / freq[:, :, None],
                pair / freq[:, :, None],
                logits.softmax(-1).transpose(1, 2) / len(probes) ** 0.5,
            ],
            dim=2,
        )

    def prepare_weights(self, res):
        # Expert-specific projections. Transfer small Gram matrices only.
        size = self.size.double().cpu()
        for n, m in self.server_layers.items():
            x = F.normalize(self.signatures(n), dim=-1).double().cpu()
            grams = []
            for e in range(m.num_experts):
                gram = self.size.new_zeros(len(size), len(size))
                for key, group in self.groups.items():
                    if group == (n, e):
                        d = (
                            torch.stack(self.values(key)).flatten(1)
                            - self.state[key].flatten()
                        )
                        gram.addmm_(d, d.T)
                grams.append(gram)
            weights = []
            for e, gram in enumerate(torch.stack(grams).double().cpu()):
                z = x[:, e]
                if (z - z.mean(0)).norm() < 1e-8 or gram.trace() <= 0:
                    weights.append(normalize(size))
                else:
                    weights.append(
                        coefficients(
                            z,
                            size,
                            gram,
                            self.rng,
                            self.cfg.tar_ridge,
                            self.cfg.tar_dim,
                            self.cfg.tar_beta,
                        )
                    )
            self.expert_w[n] = torch.stack(weights, 1).to(self.size)
