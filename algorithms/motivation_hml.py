"""TREC-6 HML panels. Run python -u algorithms/motivation_hml.py at repo root.
Requires the repository training dependencies and matplotlib. No CDSC rerun.
--job all runs avg and hml. --job plot needs only these two jobs.
Optional avgm and lookahead runs are excluded from the figure.
--output must be shared across jobs with identical settings. Use a new directory
for a new study. Incomplete job directories are protected from overwrites.

(a) Freeze each equal-weight FedAvg broadcast every 50 rounds. Reuse one local
update per client. For each rate draw 100 independent cohorts without replacement
within each draw. Compare all valid pairs using the same draws for both curves.
Experts are averaged equally, shared parameters (including routers) concatenated.
Temporary disk space: 4 * clients * number_of_parameters bytes per probe.
(b) Compare adjacent raw local means relative to each actual broadcast. Omit
idle and zero-norm pairs, average over experts then over non-overlapping ten-round bins.
Round indices follow base.FL_train (0..T). No smoothing across missing rounds.
"""

import argparse
import csv
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

JOBS = {
    "avg": "FedAvg (equal)",
    "avgm": "FedAvgM",
    "lookahead": "HML w/o Prox",
    "hml": "HML",
}
PANEL_B = {"avg": "w/o HML", "hml": "w/ HML"}
RATES = (5, 10, 20, 30, 50)


def append(path, header, rows):
    new = not path.exists()
    with path.open("a", newline="") as f:
        out = csv.writer(f)
        if new:
            out.writerow(header.split())
        out.writerows(rows)


def draws(n, repeats, rng):
    # Independent permutations across repetitions. Nested samples across rates.
    order = np.stack([rng.permutation(n) for _ in range(repeats)])
    for rate in RATES:
        k = n * rate // 100
        w = np.zeros((repeats, n))
        np.put_along_axis(w, order[:, :k], 1 / k, axis=1)
        yield rate, w


def pair_mean(gram, w):
    # Gram of the mean updates. Sum all pairwise cosines via the unit-vector sum.
    g = w @ gram @ w.T
    lengths = np.diag(g)
    valid = lengths > 0
    n = int(valid.sum())
    if n < 2:
        return None
    inv = 1 / np.sqrt(lengths[valid])
    total = inv @ g[np.ix_(valid, valid)] @ inv
    return float(np.clip((n * n - total) / (n * (n - 1)), 0, 2)), n * (n - 1) // 2


def participation(clients, model, batch, t, groups, args, folder):
    import base
    import torch

    cfg = clients.cfg
    state = dict(model.named_parameters())
    expert_keys = {key for keys in groups.values() for key in keys}
    blocks = [("shared", [key for key in state if key not in expert_keys])]
    blocks.extend((f"{name}.{e}", keys) for (name, e), keys in groups.items())
    widths = [sum(state[key].numel() for key in keys) for _, keys in blocks]
    samples = list(draws(cfg.m, args.draws, np.random.default_rng([cfg.seed, t])))
    records = []
    with tempfile.TemporaryFile(dir=folder) as f, torch.no_grad():
        f.truncate(4 * cfg.m * sum(widths))
        cache = np.memmap(f, dtype=np.float32, mode="r+", shape=(cfg.m, sum(widths)))

        def store(i, upload, cache=cache):
            cache[i] = (
                torch.cat(
                    [
                        (upload[key] - state[key]).flatten()
                        for _, keys in blocks
                        for key in keys
                    ]
                )
                .cpu()
                .numpy()
            )

        for i, upload in batch["models"].items():
            store(i, upload)
        other = base.Clients(cfg, clients.datasets)
        py, ns = random.getstate(), np.random.get_state()
        mps = torch.mps.get_rng_state() if str(cfg.device) == "mps" else None
        try:
            with torch.random.fork_rng(
                devices=[torch.cuda.current_device()]
                if torch.cuda.is_available()
                else []
            ):
                for i in range(cfg.m):
                    if i in batch["models"]:
                        continue
                    with torch.enable_grad():
                        extra = other.local_update(model, [i], t)
                    store(i, extra["models"][i])
                    del extra
        finally:
            random.setstate(py)
            np.random.set_state(ns)
            if mps is not None:
                torch.mps.set_rng_state(mps)
        start = 0
        for (name, _), width in zip(blocks, widths):
            gram = np.zeros((cfg.m, cfg.m))
            for j in range(start, start + width, 32768):
                x = torch.from_numpy(cache[:, j : min(j + 32768, start + width)]).to(
                    cfg.device
                )
                gram += (x @ x.T).cpu().numpy()
                del x
            start += width
            for rate, w in samples:
                result = pair_mean(gram, w)
                if result is not None:
                    records.append((t, rate, name, *result))
        del store, cache
    append(
        folder / "participation.csv", "round rate group distance valid_pairs", records
    )


def train(args, folder):
    import base
    import torch
    from expert_hml import ExpertHML

    class LookaheadOnly(ExpertHML):
        def penalty(self, local, anchor):
            # A zero times a graph still creates gradients for idle experts,
            # which can trigger AdamW weight decay. Skip the graph entirely.
            return 0.0

    class ServerOnly(ExpertHML):
        @property
        def local_policy(self):
            return None

        @torch.no_grad()
        def aggregate(self, server, res_clients):
            # Evaluate local updates at theta, then add beta*m_old and raw.
            ids = res_clients["selected_clients"]
            for key, p in server.model.named_parameters():
                raw = torch.zeros_like(p)
                for i in ids:
                    raw.add_(res_clients["models"][i].pop(key) - p)
                v = self.momentum[key]
                v.mul_(self.cfg.acg_beta).add_(raw.div_(len(ids)))
                p.add_(v)
            server.state = server.model.state_dict()

    class Measurement(base.Clients):
        def local_update(self, model_server, selected_clients, round_t):
            batch = super().local_update(model_server, selected_clients, round_t)
            state = model_server.state_dict()
            ids = batch["selected_clients"]
            t = round_t
            if args.job == "avg" and t > 0 and (t % args.interval == 0 or t == cfg.T):
                participation(self, model_server, batch, t, groups, args, folder)
            values = []
            for g, keys in groups.items():
                block = int(g[0].split(".")[1])
                if not any(batch["expert_token_counts"][i][block][g[1]] for i in ids):
                    previous.pop(g, None)
                    continue
                raw = torch.stack(
                    [
                        torch.cat(
                            [
                                (batch["models"][i][key] - state[key]).flatten()
                                for key in keys
                            ]
                        )
                        for i in ids
                    ]
                ).mean(0)
                norm = raw.norm()
                if not torch.isfinite(norm):
                    raise FloatingPointError(f"Nonfinite expert {g}, round {t}")
                if norm > 0:
                    unit = raw / norm
                    if g in previous:
                        values.append(
                            (1 - torch.dot(previous[g], unit).clamp(-1, 1)).item()
                        )
                    previous[g] = unit
                else:
                    previous.pop(g, None)
            if t:
                append(
                    folder / "direction.csv",
                    "round distance valid_experts",
                    [[t, np.mean(values) if values else "", len(values)]],
                )
            append(
                folder / "cohorts.csv", "round clients", [[t, " ".join(map(str, ids))]]
            )
            return batch

    cfg = base.load_cfg(
        argparse.Namespace(
            dataset="trec6",
            partition="dir",
            dir_alpha=0.1,
            m=args.clients,
            frac=args.clients // 10,
            T=args.T,
            seed=args.seed,
            run_name="training",
            output_dir=str(folder),
            server_lr=1.0,
            shared_server_lr=1.0,
            acg_beta=0.0 if args.job == "avg" else args.beta,
            acg_prox=args.prox if args.job == "hml" else 0.0,
            dataset_root=args.dataset_root,
        ),
        "expert_semantic_bias",
    )
    for key in list(cfg):
        if key.startswith("semantic_"):
            del cfg[key]
    cfg.alg = "motivation_" + args.job
    base.set_seed(cfg.seed)
    base.select_device(cfg)
    dataset = base.init_dataset(cfg)
    server = base.Server(
        cfg,
        ServerOnly
        if args.job in ("avg", "avgm")
        else (LookaheadOnly if args.job == "lookahead" else ExpertHML),
    )
    groups = server.algorithm.groups
    previous = {}
    clients = Measurement(cfg, dataset)
    clients.local_policy = server.algorithm.local_policy
    base.FL_train(cfg, server, clients, dataset)
    (folder / "done.json").write_text(settings(args))


def settings(args):
    return json.dumps(
        {k: v for k, v in vars(args).items() if k not in ("job", "output")},
        sort_keys=True,
    )


def plot(root):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    configs = {(root / j / "done.json").read_text() for j in PANEL_B}
    if (
        len(configs) != 1
        or len({(root / j / "cohorts.csv").read_bytes() for j in PANEL_B}) != 1
    ):
        raise ValueError("Settings or sampled client schedules differ across runs.")
    cfg = json.loads(configs.pop())
    out = root / "figures"
    out.mkdir(exist_ok=True)
    with (root / "avg" / "participation.csv").open() as f:
        records = list(csv.DictReader(f))
    checkpoints = sorted({int(r["round"]) for r in records})
    if set(checkpoints) != set(
        range(cfg["interval"], cfg["T"] + 1, cfg["interval"])
    ) | {cfg["T"]}:
        raise ValueError("Missing participation checkpoints")
    plt.rcParams.update(
        {
            "font.size": 9,
            "legend.fontsize": 8,
            "legend.frameon": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "axes.prop_cycle": plt.cycler(
                color=["#176494", "#CD5429", "#16836E", "#8844AA"]
            ),
        }
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 2.8), layout="constrained")
    with (out / "participation_summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["group", "rate", "mean", "checkpoint_sd"])
        for shared, label in [(False, "Expert"), (True, "Shared")]:
            line = []
            for rate in RATES:
                means = []
                for t in checkpoints:
                    values = [
                        float(r["distance"])
                        for r in records
                        if int(r["round"]) == t
                        and int(r["rate"]) == rate
                        and (r["group"] == "shared") == shared
                    ]
                    if not values or not np.isfinite(values).all():
                        raise ValueError(f"Invalid {label} distances at {t}/{rate}")
                    means.append(np.mean(values))
                writer.writerow([label, rate, np.mean(means), np.std(means)])
                line.append(np.mean(means))
            a.plot(RATES, line, "o-" if not shared else "s--", ms=4, label=label)
    a.set_xticks(RATES, [f"{r}%" for r in RATES])
    a.set(
        xlabel="(a)  Client participation rate", ylabel="Update direction dissimilarity"
    )
    a.legend()
    span = 10 if cfg["T"] >= 20 else 1
    for job, label in PANEL_B.items():
        with (root / job / "direction.csv").open() as f:
            rows = list(csv.DictReader(f))
        if [int(r["round"]) for r in rows] != list(range(1, cfg["T"] + 1)):
            raise ValueError(f"Incomplete {job}")
        v = np.array(
            [float(r["distance"]) if int(r["valid_experts"]) else np.nan for r in rows]
        )
        if not np.isfinite(v).any():
            raise ValueError(f"No valid adjacent pairs for {job}")
        bins = [v[i : i + span] for i in range(0, len(v), span)]
        x = [i * span + (len(block) + 1) / 2 for i, block in enumerate(bins)]
        b.plot(
            x,
            [np.nanmean(z) if np.isfinite(z).any() else np.nan for z in bins],
            label=label,
            marker="." if span == 1 else None,
            linestyle="--" if job == "avg" else "-",
            lw=1.25,
        )
    b.set(xlabel="(b)  Communication round", ylabel="Cross-round expert dissimilarity")
    b.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1), columnspacing=0.8)
    for ax in (a, b):
        ax.grid(axis="y", alpha=0.2)
    fig.canvas.draw()
    boxes = [
        ax.get_tightbbox(fig.canvas.get_renderer())
        .transformed(fig.dpi_scale_trans.inverted())
        .padded(0.025)
        for ax in (a, b)
    ]
    fig.set_layout_engine("none")
    for ext in ("png", "pdf"):
        fig.savefig(out / f"HML.{ext}", dpi=400)
        for suffix, box in zip("ab", boxes):
            fig.savefig(out / f"HML_{suffix}.{ext}", dpi=400, bbox_inches=box)
    plt.close(fig)
    print("Saved", out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--job", choices=["all", "plot", *JOBS], default="all")
    p.add_argument(
        "--output", type=Path, default=Path("outputs/motivation/trec6/hml_v2")
    )
    p.add_argument("--T", type=int, default=500)
    p.add_argument("--clients", type=int, default=200)
    p.add_argument("--interval", type=int, default=50)
    p.add_argument("--draws", type=int, default=100)
    p.add_argument("--seed", type=int, default=77)
    p.add_argument("--beta", type=float, default=0.85)
    p.add_argument("--prox", type=float, default=0.001)
    p.add_argument("--dataset-root")
    args = p.parse_args()
    args.output = args.output.resolve()
    if (
        args.clients < 20
        or args.clients % 20
        or min(args.T, args.interval) < 1
        or args.draws < 2
        or not 0 < args.beta < 1
        or args.prox <= 0
    ):
        p.error(
            "clients must be a positive multiple of 20, T and interval positive, draws >=2, beta in (0,1), prox positive"
        )
    if args.job in JOBS:
        folder = args.output / args.job
        folder.mkdir(parents=True, exist_ok=False)
        train(args, folder)
        return
    if args.job == "all":
        for job in PANEL_B:
            path = args.output / job / "done.json"
            if path.exists():
                if path.read_text() != settings(args):
                    p.error("Settings changed. Choose another --output.")
            else:
                subprocess.run(
                    [sys.executable, "-u", __file__, *sys.argv[1:], "--job", job],
                    check=True,
                )
    plot(args.output)


if __name__ == "__main__":
    main()
