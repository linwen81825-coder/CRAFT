"""TREC-6 motivation figures. Run from the repository root.

Install matplotlib and scipy alongside the standard training dependencies.
python -u algorithms/motivation.py
python algorithms/motivation.py --job plot
python -u algorithms/motivation.py --T 2 --interval 1 --output outputs/smoke

The default runs seven jobs sequentially. For separate workers use --job
iid, dir05, p05, p10, p20, p30 or hml with the same options and output root.
Use a fresh --output for changed settings. Completed jobs are skipped by all.
Move aside an incomplete job folder before retrying. See figures/ for PDF
and PNG pairs and individual panels. The training loop indexes rounds 0..T.

HML (a): adjacent expert update cosine, mean over nonzero pairs, then
10-round blocks (unblocked for short tests). All curves use 10% participation.
HML (b): current vs shadow momentum cosine with full participation at fixed
checkpoints on four separate Dirichlet 0.1 FedAvg trajectories. Bars average
checkpoints, whiskers show one SD. Both use FedAvg sample weights, unit steps.
CDSC (a): HML-only within-round, same-expert client pairs, valid gate mass
and nonzero deltas. TV bins, pooled Spearman and round-bootstrap 95% intervals.
CDSC (b): fixed HML broadcast, equal-client mean including idle experts as in
expert_hml.py. Replay 30 draws per sequence from cached client updates.
Scenario 0 is uniform, 1 favors a fixed target class within matched size
strata. Targets rotate across repeats. Check achieved shares in sampling.csv.
This is a controlled stress test, not a measurement of natural bias frequency.
"""

import argparse
import csv
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np

JOBS = {"iid": 10, "dir05": 10, "p05": 5, "p10": 10, "p20": 20, "p30": 30, "hml": 10}
RATES = ["p05", "p10", "p20", "p30"]


def write(path, header, rows):
    new = not path.exists()
    with path.open("a", newline="") as f:
        out = csv.writer(f)
        if new:
            out.writerow(header.split())
        out.writerows(rows)


def cohorts(sizes, shares, k, repeats, rng):
    """Pair uniform cohorts with class-enriched draws matching size strata."""
    m, classes = shares.shape
    strata = np.empty(m, int)
    for s, ids in enumerate(np.array_split(np.argsort(sizes), min(10, m // k))):
        strata[ids] = s
    weights = np.zeros((2, repeats, 30, m))
    targets = np.arange(repeats) % classes
    for r, c in enumerate(targets):
        for j in range(30):
            ids = rng.choice(m, k, replace=False)
            weights[0, r, j, ids] = 1 / k
            for s, n in enumerate(np.bincount(strata[ids])):
                if n:
                    pool = np.flatnonzero(strata == s)
                    p = 0.05 + shares[pool, c]
                    drawn = rng.choice(pool, n, replace=False, p=p / p.sum())
                    weights[1, r, j, drawn] = 1 / k
    return weights, targets


def errors(gram, weights, beta):
    # Evaluate all squared norms in client space, without storing simulated models.
    velocity = np.zeros_like(weights[:, :, 0])
    mass = 0.0
    result = []
    for w in weights.transpose(2, 0, 1, 3):
        velocity = beta * velocity + w
        mass = beta * mass + 1
        d = velocity / mass - 1 / gram.shape[0]
        result.append(np.maximum(((d @ gram) * d).sum(-1), 0) / (gram.mean() + 1e-12))
    return np.stack(result, axis=-1)


def train(args):
    import base
    import torch
    from expert_fedavg import ExpertFedAvg
    from expert_hml import ExpertHML
    from expert_semantic_bias import ExpertSemanticBias

    class ObservedHML(ExpertSemanticBias):
        # Reuse the exact gate observer and local policy, never run regression.
        aggregate = ExpertHML.aggregate

    class FrozenPolicy:
        def __init__(self, policy):
            self.policy = policy

        def prepare_round(self, model):
            pass  # The real cohort already applied the lookahead.

        def __getattr__(self, key):
            return getattr(self.policy, key)

    job = args.job
    folder = args.output / job
    folder.mkdir(parents=True, exist_ok=False)
    hml = job == "hml"
    k = args.clients * JOBS[job] // 100
    cfg = base.load_cfg(
        argparse.Namespace(
            dataset="trec6",
            m=args.clients,
            frac=k,
            T=args.T,
            seed=args.seed,
            output_dir=str(folder),
            run_name="training",
            partition="iid" if job == "iid" else "dir",
            dir_alpha=0.5 if job == "dir05" else 0.1,
            server_lr=1.0,
            shared_server_lr=1.0,
            acg_beta=args.beta,
            **({"dataset_root": args.dataset_root} if args.dataset_root else {}),
        ),
        "expert_semantic_bias" if hml else "expert_fedavg",
    )
    if hml:
        cfg.alg = "expert_hml"
    base.set_seed(cfg.seed)
    base.select_device(cfg)
    data = base.init_dataset(cfg)
    server = base.Server(cfg, ObservedHML if hml else ExpertFedAvg)
    groups = {}
    for name, layer in server.model.named_modules():
        if isinstance(layer, base.MoEFFN):
            for e, expert in enumerate(layer.experts):
                groups[name, e] = [
                    f"{name}.experts.{e}.{key}" for key, _ in expert.named_parameters()
                ]
    if not groups:
        raise ValueError("No expert groups")
    sizes = np.array([len(data["split_dict"]["train"][i]) for i in range(cfg.m)])
    shares = np.array(
        [
            np.bincount(
                np.asarray(data["train"].labels)[ids], minlength=cfg.num_classes
            )
            / len(ids)
            for ids in (data["split_dict"]["train"][i] for i in range(cfg.m))
        ]
    )
    prev, velocity = {}, {}
    points = set(range(args.interval, cfg.T + 1, args.interval)) | {cfg.T}

    def rows(model, uploads, keys):
        state = model.state_dict()
        return torch.stack(
            [
                torch.cat(
                    [(uploads["models"][i][key] - state[key]).flatten() for key in keys]
                )
                for i in uploads["selected_clients"]
            ]
        )

    def pairs(batch, g, x):
        name, e = g
        mass = torch.stack(
            [batch["class_mass"][i][name][e] for i in batch["selected_clients"]]
        )
        valid = (mass.sum(1) > 0) & (x.norm(dim=1).cpu() > 0)
        p = mass[valid]
        p = p / p.sum(1, keepdim=True)
        u = torch.nn.functional.normalize(x[valid.to(x.device)], dim=1, eps=1e-30)
        a, b = torch.triu_indices(len(p), len(p), 1)
        distance = (p[a] - p[b]).abs().sum(1).mul(0.5).clamp(0, 1)
        diff = (1 - (u @ u.T).cpu()[a, b]).clamp(0, 2)
        return zip(distance.tolist(), diff.tolist())

    def probe(model, batch, t, cache):
        # Only train the missing clients. Keep expert deltas on CPU and release
        # each extra upload before moving to the next client.
        other = base.Clients(cfg, data)
        if hml:
            other.local_policy = FrozenPolicy(server.algorithm)
        order = list(batch["selected_clients"])
        missing = sorted(set(range(cfg.m)) - set(order))
        py, npstate = random.getstate(), np.random.get_state()
        try:
            with torch.random.fork_rng(
                devices=[torch.cuda.current_device()]
                if torch.cuda.is_available()
                else []
            ):
                for i in missing:
                    extra = other.local_update(model, [i], t)
                    for g, keys in groups.items():
                        cache[g].append(rows(model, extra, keys).cpu())
                    del extra
                    order.append(i)
        finally:
            random.setstate(py)
            np.random.set_state(npstate)
        if hml:
            weights, targets = cohorts(
                sizes[order],
                shares[order],
                k,
                args.repeats,
                np.random.default_rng(cfg.seed + t),
            )
            enrichment = np.einsum("srjm,mr->srj", weights, shares[order][:, targets])
            sample_size = weights @ sizes[order]
            write(
                folder / "sampling.csv",
                "round scenario repeat class share mean_size",
                (
                    (t, s, r, c, enrichment[s, r].mean(), sample_size[s, r].mean())
                    for s in range(2)
                    for r, c in enumerate(targets)
                ),
            )
            curves = []
        else:
            alignment = []
        for g in groups:
            x = torch.cat(cache.pop(g))
            if hml:
                gram = (x @ x.T).double().numpy()
                if gram.mean() > 1e-12:
                    curves.append(errors(gram, weights, cfg.acg_beta))
            else:
                ref = torch.tensor(sizes[order] / sizes.sum(), dtype=x.dtype) @ x
                if min(ref.norm(), prev[g].norm(), velocity[g].norm()) > 0:
                    alignment.append(
                        [
                            float(
                                torch.nn.functional.cosine_similarity(
                                    ref, y, dim=0, eps=1e-30
                                )
                            )
                            for y in (prev[g], velocity[g])
                        ]
                    )
        if hml:
            if not curves:
                raise ValueError("No nonzero full-cohort references")
            mean = np.mean(curves, axis=0)
            write(
                folder / "error.csv",
                "round scenario repeat step error",
                ((t, s, r, j + 1, mean[s, r, j]) for s, r, j in np.ndindex(mean.shape)),
            )
        elif alignment:
            write(
                folder / "alignment.csv",
                "round current momentum experts",
                [[t, *np.mean(alignment, axis=0), len(alignment)]],
            )

    class Diagnostics(base.Clients):
        def local_update(self, model_server, selected_clients, round_t):
            batch = super().local_update(model_server, selected_clients, round_t)
            t = round_t
            checkpoint = job not in ("iid", "dir05") and t in points
            cache, similarity, observations = {}, [], []
            for g, keys in groups.items():
                x = rows(model_server, batch, keys)
                if checkpoint:
                    cache[g] = [x.cpu()]
                if hml:
                    observations.extend((t, d, u) for d, u in pairs(batch, g, x))
                else:
                    w = sizes[batch["selected_clients"]]
                    delta = (x.new_tensor(w / w.sum()) @ x).cpu()
                    if g in prev and min(prev[g].norm(), delta.norm()) > 0:
                        similarity.append(
                            float(
                                torch.nn.functional.cosine_similarity(
                                    prev[g], delta, dim=0, eps=1e-30
                                )
                            )
                        )
                    prev[g] = delta
                    velocity[g] = cfg.acg_beta * velocity.get(g, 0.0) + delta
                del x
            if hml:
                write(
                    folder / "pairs.csv", "round distance dissimilarity", observations
                )
            elif similarity:
                write(
                    folder / "consistency.csv",
                    "round cosine experts",
                    [[t, np.mean(similarity), len(similarity)]],
                )
            if checkpoint:
                probe(model_server, batch, t, cache)
            return batch

    clients = Diagnostics(cfg, data)
    clients.local_policy = getattr(server.algorithm, "local_policy", None)
    base.FL_train(cfg, server, clients, data)
    (folder / "done.json").write_text(
        json.dumps(
            {
                key: value
                for key, value in vars(args).items()
                if key not in ("job", "output")
            },
            sort_keys=True,
        )
    )


def plot(root):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import spearmanr

    configs = [(root / j / "done.json").read_text() for j in JOBS]
    if len(set(configs)) != 1:
        raise ValueError("Inconsistent run settings")
    cfg = json.loads(configs[0])
    dest = root / "figures"
    dest.mkdir(exist_ok=True)

    def read(job, table):
        x = np.loadtxt(
            root / job / (table + ".csv"), delimiter=",", skiprows=1, ndmin=2
        )
        if not x.size or not np.isfinite(x).all():
            raise ValueError(f"No valid observations for {job}/{table}")
        return x

    def consistency(ax):
        for job, label in zip(
            ["iid", "dir05", "p10"], ["IID", r"$\alpha=0.5$", r"$\alpha=0.1$"]
        ):
            t, v, _ = read(job, "consistency").T
            # Non-overlapping blocks, never join the last and first round.
            block = (t - 1) // (10 if len(t) >= 20 else 1)
            ax.plot(
                [t[block == i].mean() for i in np.unique(block)],
                [v[block == i].mean() for i in np.unique(block)],
                marker="o" if len(t) < 20 else None,
                markersize=3,
                label=label,
            )
        ax.set(xlabel="Communication round", ylabel="Adjacent-round cosine similarity")
        ax.legend(ncol=3, fontsize=7, columnspacing=0.75, handlelength=1.2)

    def alignment(ax):
        x = np.arange(4)
        a = [read(job, "alignment")[:, 1:3] for job in RATES]
        for i, label in enumerate(["Current", "Momentum"]):
            ax.bar(
                x + (i - 0.5) * 0.36,
                [v[:, i].mean() for v in a],
                width=0.36,
                yerr=[v[:, i].std() for v in a],
                capsize=2,
                label=label,
            )
        ax.set_xticks(x, ["5%", "10%", "20%", "30%"])
        ax.set(
            xlabel="Client participation rate", ylabel="Cosine with full participation"
        )
        ax.legend()

    def association(ax):
        t, d, y = read("hml", "pairs").T
        ids = np.minimum(9, (10 * d).astype(int))
        shape = (cfg["T"] + 1, 10)
        count = np.zeros(shape)
        sums = np.zeros(shape)
        np.add.at(count, (t.astype(int), ids), 1)
        np.add.at(sums, (t.astype(int), ids), y)
        keep = count.sum(0) > 0
        mean = sums.sum(0)[keep] / count.sum(0)[keep]
        draws = np.random.default_rng(cfg["seed"]).multinomial(
            len(count), np.ones(len(count)) / len(count), size=1000
        )
        with np.errstate(invalid="ignore"):
            lo, hi = np.nanpercentile(
                (draws @ sums[:, keep]) / (draws @ count[:, keep]), [2.5, 97.5], axis=0
            )
        centers = (np.flatnonzero(keep) + 0.5) / 10
        np.savetxt(
            dest / "bins.csv",
            np.c_[centers, mean, lo, hi, count.sum(0)[keep]],
            delimiter=",",
            header="center,mean,lower,upper,pairs",
            comments="",
        )
        ax.plot(centers, mean, "o-", markersize=4)
        ax.fill_between(centers, lo, hi, alpha=0.2)
        ax.set(
            xlim=(0, 1),
            xlabel="Class distribution distance (TV)",
            ylabel="Update dissimilarity (1 − cosine)",
        )
        if np.ptp(d) > 0 and np.ptp(y) > 0:
            ax.text(
                0.05,
                0.92,
                rf"Spearman $\rho={spearmanr(d, y)[0]:.2f}$",
                transform=ax.transAxes,
            )

    def accumulation(ax):
        _, scenario, _, step, v = read("hml", "error").T
        for i, label in enumerate(["Random", "Class-biased"]):
            ax.plot(
                range(1, 31),
                [v[(scenario == i) & (step == j)].mean() for j in range(1, 31)],
                label=label,
            )
        ax.set(xlabel="Number of accumulated updates", ylabel="Relative squared error")
        ax.legend()

    plt.rcParams.update(
        {
            "font.size": 9,
            "legend.fontsize": 8,
            "legend.frameon": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "axes.prop_cycle": plt.cycler(color=["#176494", "#CD5429", "#16836E"]),
        }
    )
    for name, panels in [
        ("HML", [consistency, alignment]),
        ("CDSC", [association, accumulation]),
    ]:
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.65), layout="constrained")
        for letter, ax, draw in zip("ab", axes, panels):
            draw(ax)
            ax.set_axisbelow(True)
            ax.grid(axis="y", alpha=0.2)
            ax.set_xlabel(f"({letter})  " + ax.get_xlabel())
        for ext in ("pdf", "png"):
            fig.savefig(dest / f"{name}.{ext}", dpi=400)
        fig.canvas.draw()
        for letter, ax in zip("ab", axes):
            box = (
                ax.get_tightbbox(fig.canvas.get_renderer())
                .transformed(fig.dpi_scale_trans.inverted())
                .padded(0.03)
            )
            for ext in ("pdf", "png"):
                fig.savefig(dest / f"{name}_{letter}.{ext}", bbox_inches=box, dpi=400)
        plt.close(fig)
    print("Saved", dest)


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--job", choices=["all", "plot", *JOBS], default="all")
    p.add_argument("--output", type=Path, default=Path("outputs/motivation/trec6"))
    p.add_argument("--clients", type=int, default=200)
    p.add_argument("--T", type=int, default=500)
    p.add_argument("--interval", type=int, default=50)
    p.add_argument("--repeats", type=int, default=30)
    p.add_argument("--beta", type=float, default=0.85)
    p.add_argument("--seed", type=int, default=77)
    p.add_argument("--dataset-root")
    args = p.parse_args()
    args.output = args.output.resolve()
    if (
        args.clients < 40
        or args.clients % 20
        or min(args.T, args.interval, args.repeats) < 1
        or not 0 <= args.beta < 1
    ):
        p.error(
            "Require clients >=40 divisible by 20, positive counts and beta in [0,1)"
        )
    if args.job in JOBS:
        train(args)
        return
    if args.job == "all":
        for job in JOBS:
            if not (args.output / job / "done.json").exists():
                subprocess.run(
                    [sys.executable, "-u", __file__, *sys.argv[1:], "--job", job],
                    check=True,
                )
    plot(args.output)


if __name__ == "__main__":
    main()
