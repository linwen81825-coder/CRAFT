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


def coefficients(x, size, gram, generator, ridge=1e-4):
    """Compute Δ coefficients using ΔᵀΔ instead of materializing the tall ridge map."""
    xc = x - x.mean(0)
    z = xc @ torch.linalg.svd(xc, full_matrices=False).Vh[:8].T
    w = clustered(z, size, generator)
    eye = torch.eye(z.size(1), device=z.device, dtype=z.dtype)
    b = torch.linalg.solve(z.T @ z + ridge * eye, z.T).T
    coord = torch.linalg.solve(b.T @ gram @ b + ridge * eye, b.T @ gram @ w)
    return 0.5 * (normalize(size) + b @ coord)


class FedTAR(Port):
    adapters = True
    fixed_a = True

    @torch.no_grad()
    def observe(self, n, x, scores, rows):
        p = scores.softmax(-1)
        e = p.size(1)
        pair = p.topk(min(2, e)).indices
        self.add(n, "mean", p.sum(0))
        self.add(
            n,
            "pair",
            torch.bincount(pair[:, 0] * e + pair[:, -1], minlength=e * e)
            .float()
            .view(e, e),
        )

    def prepare_weights(self, res):
        mu = sum(self.stack(n, "mean") for n in self.names)
        pair = sum(self.stack(n, "pair") for n in self.names)
        pair = pair + pair.transpose(1, 2) if pair.size(1) > 1 else pair
        x = F.normalize(torch.cat((mu, pair.flatten(1)), 1), dim=1)
        gram = x.new_zeros(len(x), len(x), dtype=torch.float64)
        for k in self.groups:
            d = torch.stack(self.values(k)).flatten(1) - self.state[k].flatten()
            gram += (d @ d.T).double()
        self.coef = coefficients(
            x.double().cpu(), self.size.double().cpu(), gram.cpu(), self.rng
        ).to(x)
        # The projected coefficients need not sum to one. Apply them to deltas only.
        for n in self.names:
            self.expert_w[n] = self.coef[:, None].expand(-1, self.cfg.num_experts)
