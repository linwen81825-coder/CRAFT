"""Audited Switch ports. Run separately from the original comparison queue."""
from functools import partial
from pathlib import Path

import torch
from torch.nn import functional as F

import base
from fedmoe_sent140 import FedMoE, server_to_client, weighted_states
from switch_comparisons import FedEMoE, SwitchMethod, UBSMoE
from trec_baselines import reserve


class Sent140(FedMoE):
    """Author CLI server rates are independent of the shared local SGD in this port."""
    def __init__(self, cfg, model, public):
        super().__init__(cfg, model, public)
        self.opt.param_groups[1]['lr'] = cfg.bank_lr
        # Each server expert has its own classifier over the common initial trunk.
        for expert in self.bank[1:]:
            expert.head.reset_parameters()
        # Hold out a fixed probe from train only. Never read the official test labels.
        g = torch.Generator().manual_seed(cfg.seed)
        ids = torch.randperm(len(public), generator=g).tolist()
        self.reference = [base.move_batch_to_device(b, cfg.device)
                          for b in base.init_data_loader(cfg, torch.utils.data.Subset(
                              public, ids[:cfg.probe_size]), shuffle=False)]
        self.train_loader = base.init_data_loader(cfg, torch.utils.data.Subset(
            public, ids[cfg.probe_size:]))
        cfg.probe_indices = [int(public.indices[i]) for i in ids[:cfg.probe_size]]
        cfg.server_train_indices = [int(public.indices[i]) for i in ids[cfg.probe_size:]]

    @torch.no_grad()
    def sync(self, uploads, correlation):
        # Store one immutable bank per cohort instead of 20 full copies. Returning
        # clients always read their last downlink, never the current server bank.
        frozen = [{k: t.detach().to('cpu', copy=True) for k, t in m.state_dict().items()}
                  for m in self.bank]
        weights = server_to_client(correlation, self.alpha).T.cpu()
        for cid, row in zip(uploads, weights, strict=True):
            self.clients[cid] = (frozen, row.clone())

    @torch.no_grad()
    def restore_client(self, model, cid):
        if cid not in self.clients:
            model.load_state_dict(self.initial)
            return
        bank, row = self.clients[cid]
        state = model.state_dict()
        for k, tensor in weighted_states(bank, row[None]):
            state[k].copy_(tensor[0])

    def checkpoint(self):
        state = super().checkpoint()
        state['lazy_downlinks'] = state.pop('clients')
        return state

    def update_bank(self, uploads, correlation):
        self.uplink = correlation.softmax(1).tolist()
        super().update_bank(uploads, correlation)

    def aggregate(self, server, res):
        super().aggregate(server, res)
        stats = res['method_stats']
        stats['post_fit_weights'] = stats.pop('routed_weights')
        stats['routed_weights'] = self.uplink


def modulated_router(router, inputs, logits):
    return logits + router.local_phi.clamp(-1., 1.)


class Balanced(UBSMoE):
    def __init__(self, cfg, model, data):
        SwitchMethod.__init__(self, cfg, model, data)
        self.phi, self.pg, self.injected = {}, {}, 0
        self.phi_steps = 0
        for i in self.layers:
            g = torch.Generator().manual_seed(42+i)
            self.phi[i] = (.01*torch.randn(self.n, generator=g)).to(cfg.device)
            router = model.blocks[i].ffn.router
            # Plain tensor copied with the model. No changes to the Switch state dict.
            router.local_phi = self.phi[i]
            if cfg.preserve_top_n == 0:
                router.register_forward_hook(modulated_router)

    def begin_client(self, model):
        self.local = [model.blocks[i].ffn.router.local_phi.requires_grad_()
                      for i in self.layers]
        self.opt = torch.optim.AdamW(self.local, lr=.001, eps=.01, weight_decay=0.)

    def begin_batch(self, data, labels):
        self.opt.zero_grad(set_to_none=True)

    @torch.no_grad()
    def after_backward(self, model):
        super().after_backward(model)
        # Include phi in the reference trainer's global norm clip.
        torch.nn.utils.clip_grad_norm_([*model.parameters(), *self.local], 1.,
                                      error_if_nonfinite=True)
        if any(p.grad is not None for p in self.local):
            self.opt.step()
            self.phi_steps += 1
            for p in self.local:
                p.clamp_(-1, 1)

    def aggregate(self, server, res):
        super().aggregate(server, res)
        res['method_stats']['local_phi_steps'] = self.phi_steps
        self.phi_steps = 0


class Evidential(FedEMoE):
    """Project routed FFN features separately through the existing norm/head."""
    @torch.no_grad()
    def finish_client(self, model, cid, res):
        self.handle.remove()
        self.logits = None
        model.eval()
        ds = base.DatasetSplit(self.data, cid)
        sums = torch.zeros(len(self.layers), self.n, self.cfg.num_classes, device=self.cfg.device)
        counts = torch.zeros_like(sums[..., :1])
        routes = {}
        handles = []

        def observe(j, indices, probs):
            routes[j] = indices.flatten()

        def capture(j, e, module, inputs, outputs):
            features[j][routes[j] == e] = outputs

        try:
            for j, i in enumerate(self.layers):
                layer = model.blocks[i].ffn
                layer.route_observer = partial(observe, j)
                for e, expert in enumerate(layer.experts):
                    handles.append(expert.register_forward_hook(partial(capture, j, e)))
            for start in range(0, len(ds), self.cfg.bs):
                batch = [ds[k] for k in range(start, min(start+self.cfg.bs, len(ds)))]
                x = base._pad_text(batch)[0].to(self.cfg.device)
                rows = x.ne(0).nonzero()[:, 0]
                features = sums.new_empty(len(self.layers), len(rows), self.cfg.dim)
                model(x)
                for j in range(len(self.layers)):
                    # One per sentence/expert, pooling only tokens sent to that expert.
                    idx = rows*self.n + routes[j]
                    pooled = sums.new_zeros(len(x)*self.n, self.cfg.dim)
                    pooled.index_add_(0, idx, features[j])
                    freq = sums.new_zeros(len(pooled), 1)
                    freq.index_add_(0, idx, sums.new_ones(len(idx), 1))
                    logits = model.head(model.norm(pooled / freq.clamp_min(1)))
                    sig = F.softplus(logits) * (freq > 0)
                    sums[j] += sig.reshape(len(x), self.n, -1).sum(0)
                    counts[j] += (freq > 0).reshape(len(x), self.n, 1).sum(0)
        finally:
            for h in handles:
                h.remove()
            for i in self.layers:
                model.blocks[i].ffn.route_observer = None
        res.setdefault('signatures', {})[cid] = (sums / counts.clamp_min(1)).cpu()


PORTS = {'fed_moe': Sent140, 'ub_smoe': Balanced, 'fedemoe': Evidential}


def options(parser):
    parser.add_argument('--method', required=True, choices=PORTS)
    parser.set_defaults(dataset='trec6', routed=3, moving=.1, gate_entropy=.1,
                        bank_lr=.0005, gate_lr=.005, inner_steps=1, server_epochs=2,
                        main_expert=0, pg_scale=.1, egca_tau=.5)
    parser.add_argument('--public_size', type=int, default=1200)
    parser.add_argument('--probe_size', type=int, default=200)
    parser.add_argument('--infer_k', type=int, default=1, choices=[1, 2])
    parser.add_argument('--preserve_top_n', type=int, default=0, choices=[0, 2])


def main():
    args = base.args_parser(configure=options)
    name = args.method + '_recheck'
    cfg = base.load_cfg(args, name)
    supported = ('trec6', 'subj')
    if cfg.method == 'fed_moe':
        supported += ('cifar10', 'cifar100', 'cinic10')
    if cfg.dataset not in supported:
        raise ValueError(f'{cfg.method} supports {supported}, got {cfg.dataset}')
    if min(cfg.E, cfg.bs, cfg.frac, cfg.T) <= 0:
        raise ValueError('Expected positive E, bs, frac and T')
    if not 0 < cfg.probe_size < cfg.public_size:
        raise ValueError('Probe and server training sets must be nonempty')
    base.set_seed(cfg.seed)
    base.select_device(cfg)
    data = base.init_dataset(cfg)
    inputs = reserve(cfg, data) if cfg.method == 'fed_moe' else data
    cfg.exact_rounds = True
    server = base.Server(cfg, lambda c, m: PORTS[c.method](c, m, inputs))
    clients = base.Clients(cfg, data)
    clients.restore_client = server.algorithm.restore_client
    if isinstance(server.algorithm, SwitchMethod):
        clients.local_policy = server.algorithm
    base.FL_train(cfg, server, clients, data)
    torch.save(server.algorithm.checkpoint(), Path(cfg.dir_res)/'final.pt')


if __name__ == '__main__':
    main()
