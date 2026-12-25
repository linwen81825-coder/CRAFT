"""HML-only ablation of ExpertSemanticBias. No routing statistics or CDSC."""
import torch

import base

ALGORITHM_NAME = "expert_hml"


class ExpertHML(base.Aggregator):
    def __init__(self, cfg, model):
        super().__init__(cfg, model)
        if cfg.expert_rho_mode != "uniform":
            raise ValueError("FedACG requires equal client weights")
        self.shared_step_size = float(cfg.shared_server_lr)
        self.expert_step_size = float(cfg.server_lr)
        if (self.shared_step_size, self.expert_step_size) != (1., 1.):
            raise ValueError("Full FedACG requires both server steps to be 1.0")
        if not 0 <= cfg.acg_beta < 1 or cfg.acg_prox < 0:
            raise ValueError("Invalid FedACG momentum or proximal coefficient")
        self.momentum = {k: torch.zeros_like(p) for k, p in model.named_parameters()}
        self.groups = {}
        for name, layer in model.named_modules():
            if isinstance(layer, base.MoEFFN):
                for i, expert in enumerate(layer.experts):
                    prefix = f"{name}.experts.{i}."
                    self.groups[name, i] = [prefix + k for k, _ in expert.named_parameters()]
        self.expert_keys = {k for keys in self.groups.values() for k in keys}
        if not self.groups:
            raise ValueError("ExpertHML requires MoE layers")

    @property
    def local_policy(self):
        return self

    @torch.no_grad()
    def prepare_round(self, model):
        # The broadcast model stays fixed until all local models are uploaded.
        for key, p in model.named_parameters():
            p.add_(self.momentum[key], alpha=self.cfg.acg_beta)

    # The common training loop calls these hooks for every local policy.
    def begin_client(self, model):
        pass

    def begin_batch(self, data, labels):
        pass

    def finish_client(self, model, client_id, uploads):
        pass

    def penalty(self, local, anchor):
        return self.cfg.acg_prox * sum(
            (p - ref.detach()).square().sum()
            for p, ref in zip(local.parameters(), anchor.parameters(), strict=True))

    @torch.no_grad()
    def aggregate(self, server, res_clients):
        models = res_clients["models"]
        ids = res_clients["selected_clients"]
        state = server.model.state_dict()
        # Every client, including idle experts, contributes to the denominator.
        # Reuse the momentum buffers as the next round's momentum.
        for key, velocity in self.momentum.items():
            if key in self.expert_keys:
                continue
            delta = torch.zeros_like(velocity)
            for i in ids:
                delta.add_(models[i].pop(key) - state[key])
            delta.div_(len(ids))
            velocity.mul_(self.cfg.acg_beta).add_(delta)
            state[key].add_(delta)

        # Match the full method's reduction order, including idle experts.
        for keys in self.groups.values():
            rows = torch.stack([
                torch.cat([(models[i].pop(k) - state[k]).flatten() for k in keys])
                for i in ids
            ])
            raw = rows.mean(0)
            del rows
            sizes = [state[k].numel() for k in keys]
            for k, update in zip(keys, raw.split(sizes), strict=True):
                update = update.view_as(state[k])
                state[k].add_(update)
                self.momentum[k].mul_(self.cfg.acg_beta).add_(update)
        server.state = server.model.state_dict()


def build_aggregator(cfg, model):
    return ExpertHML(cfg, model)


def load_config():
    # Reuse the full run's CLI/YAML precedence without changing base.py.
    preset = "expert_semantic_bias"
    cfg = base.load_cfg(base.args_parser(preset), algorithm_name=preset)
    cfg.alg = ALGORITHM_NAME
    for key in list(cfg):
        if key.startswith("semantic_"):
            del cfg[key]
    return cfg


if __name__ == "__main__":
    base.run_experiment(load_config(), build_aggregator)
