"""SOMFed-inspired synchronous text adaptation, NOT a verified CLA reproduction."""
import torch
from torch.nn import functional as F

import base


def cosine_peers(states, threshold, stats=None):
    # Accumulate the model Gram matrix one parameter tensor at a time.
    gram = next(iter(states[0].values())).new_zeros(len(states), len(states))
    for key in states[0]:
        rows = torch.stack([s[key].flatten() for s in states])
        gram.addmm_(rows, rows.T)
    norm = gram.diag().clamp_min(1e-12).sqrt()
    similarity = gram / norm[:, None] / norm[None, :]
    keep = (similarity >= threshold).fill_diagonal_(True)
    if stats is not None and len(states) > 1:
        mask = ~torch.eye(len(states), dtype=torch.bool, device=gram.device)
        pairs = similarity[mask]
        stats.update(cosine_min=float(pairs.min()), cosine_mean=float(pairs.mean()),
                     cosine_max=float(pairs.max()), peer_fraction=float(keep[mask].float().mean()))
    return keep.float() / keep.sum(1, keepdim=True)


def cluster(z, k):
    centers = z[:k].clone()
    for _ in range(8):
        ids = (z @ centers.T).argmax(1)
        centers = F.normalize(F.one_hot(ids, k).float().T @ z)
    return ids


def probe_score(features, frac, ridge):
    """Independent ridge probes. Paired original/reversed views never cross splits."""
    n = features.size(1)//2
    end = max(1, int(n*.75))
    used = max(1, int(end*frac))
    train = torch.cat([features[:, :used], features[:, n:n+used]], 1)
    test = torch.cat([features[:, end:n], features[:, n+end:]], 1)
    target = train.new_ones(2*used)
    target[used:] = -1
    kernel = train @ train.transpose(1, 2)
    kernel.diagonal(dim1=1, dim2=2).add_(ridge)
    coef = torch.linalg.solve(kernel, target)
    scores = (test @ train.transpose(1, 2) @ coef.unsqueeze(-1)).squeeze(-1)
    left, right = scores.chunk(2, 1)
    return ((left > 0).float().mean(1) + (right <= 0).float().mean(1))/2


def assess(features):
    """Finite-grid Gaussian process UCB maximizing the top-two validation gap."""
    grid = torch.cartesian_prod(torch.linspace(0, 1, 4), torch.linspace(0, 1, 5))
    kernel = torch.exp(-torch.cdist(grid, grid).square() / .25)
    tried, gaps, results = [], [], []
    index = len(grid)-1
    for _ in range(6):
        a, b = grid[index].tolist()
        # Sample-budget search approximates conditional sample selection.
        score = probe_score(features, .25+.75*a, 10**(-4+4*b))
        best = score.topk(2).values
        gaps.append(float(best[0]-best[1]))
        tried.append(index)
        results.append(score)
        cross = kernel[:, tried]
        cov = kernel[tried][:, tried] + .001*torch.eye(len(tried))
        coeff = torch.linalg.solve(cov, cross.T).T
        ucb = coeff @ torch.tensor(gaps) + .2*(1-(coeff*cross).sum(1)).clamp_min(0).sqrt()
        ucb[tried] = -torch.inf
        index = int(ucb.argmax())
    return int(results[gaps.index(max(gaps))].argmax())


class SOMFedAdapted:
    """One persistent model per trainer. The evaluation user has no task labels."""
    def __init__(self, cfg, model, data):
        self.cfg, self.model = cfg, model
        self.clients = {}
        self.initial = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        self.candidates = {}
        self.gate = None
        rng = torch.Generator().manual_seed(cfg.seed)
        idx = torch.randperm(len(data['train']), generator=rng)[:cfg.calibration].tolist()
        cfg.calibration_indices = idx
        tokens = [data['train'][i][0] for i in idx]
        reversed_tokens = [torch.cat([x[:1], x[1:-1].flip(0), x[-1:]]) for x in tokens]
        self.views = torch.nn.utils.rnn.pad_sequence(
            tokens + reversed_tokens, batch_first=True).to(cfg.device)
        self.table = torch.randn(cfg.vocab_size, cfg.dim, generator=rng).to(cfg.device)
        self.table[0] = 0
        self.z = self.embed(self.views[:len(tokens)])
        self.groups = cluster(self.z, cfg.clusters)

    def embed(self, x):
        return F.normalize(self.table[x].sum(1))

    def restore_client(self, model, cid):
        model.load_state_dict(self.clients.get(cid, self.initial))

    @torch.no_grad()
    def aggregate(self, server, res):
        states = list(res['models'].values())
        stats = res.setdefault('method_stats', {})
        w = cosine_peers(states, self.cfg.threshold, stats)
        active = list(res['models'])
        for cid in active:
            self.clients[cid] = {}
        for k in states[0]:
            mixed = w @ torch.stack([s[k].reshape(-1) for s in states])
            for c, row in zip(active, mixed.cpu()):
                self.clients[c][k] = row.view_as(states[0][k]).clone()
        # Use distinct local uploads for MC. Averaging nearly identical models
        # from a common initialization can otherwise erase every difference.
        self.candidates = {cid: {k: v.cpu().clone() for k, v in state.items()}
                           for cid, state in res['models'].items()}
        self.active = active
        self.model.eval()
        features = []
        for cid in active:
            self.model.load_state_dict(self.candidates[cid])
            features.append(torch.cat([self.model(x, return_features=True)
                                       for x in self.views.split(self.cfg.server_eval_bs)]))
        features = F.normalize(torch.stack(features), dim=-1)
        targets = torch.zeros_like(self.groups)
        fallback = None
        if len(active) > 1:
            for i in range(self.cfg.clusters):
                mask = self.groups == i
                if mask.sum() >= 4:
                    targets[mask] = assess(features[:, mask.repeat(2)])
                elif mask.any():
                    # Tiny clusters cannot support a split. Use the pooled unlabeled
                    # pretext task rather than assigning the first client by position.
                    if fallback is None:
                        fallback = assess(features)
                    targets[mask] = fallback
        stats['pooled_fallback'] = fallback
        stats['selected_per_expert'] = torch.bincount(targets, minlength=len(active)).tolist()
        stats['cluster_sizes'] = torch.bincount(self.groups, minlength=self.cfg.clusters).tolist()
        # Fit a linear gate to cluster-to-expert assignments, without task labels.
        gram = self.z.T @ self.z
        gram.diagonal().add_(.1)
        self.gate = torch.linalg.solve(gram, self.z.T @ F.one_hot(targets, len(active)).float())

    def predict(self, x):
        if self.gate is None:
            return self.model(x)
        ids = (self.embed(x) @ self.gate).argmax(1)
        pred = self.gate.new_empty(len(x), self.cfg.num_classes)
        for i in ids.unique().tolist():
            self.model.load_state_dict(self.candidates[self.active[i]])
            pred[ids == i] = self.model(x[ids == i])
        return pred

    def checkpoint(self):
        return dict(clients=self.clients, candidates=self.candidates, gate=self.gate, table=self.table, active=self.active)
