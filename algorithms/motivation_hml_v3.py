"""TREC-6 motivation study. Run from the CRAFT repository root:
python -u algorithms/motivation_hml_v3.py
python algorithms/motivation_hml_v3.py --job plot

One equal-client baseline, no momentum, proximal penalty or CDSC.
(a) At fixed checkpoints compare pairs of independently sampled cohorts.
(b) At 10% participation compare consecutive updates from the same run.
Both panels use equal means of individual expert distances and a single
concatenated shared update (including routers). Report 1 - cosine.
The loop visits 0..T and yields T adjacent pairs. Invalid pairs are omitted.
Panel (a) temporarily uses 4 * clients * parameter_count bytes on disk.
Use a fresh --output for a new run. Existing study data are never overwritten.
"""

import argparse
import csv
import json
import random
import tempfile
from pathlib import Path

import numpy as np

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



def measure(previous, key, raw):
    """Compare only consecutive valid vectors. raw is a fresh flattened copy."""
    norm = float(raw.dot(raw)) ** 0.5
    if not np.isfinite(norm):
        raise FloatingPointError(f"Nonfinite update for {key}")
    if norm == 0:
        previous.pop(key, None)
        return None
    raw /= norm
    last = previous.get(key)
    previous[key] = raw
    if last is None:
        return None
    return float(np.clip(1.0 - float(raw.dot(last)), 0.0, 2.0))


def train(args, folder):
    import base
    import torch

    class EqualAverage(base.Aggregator):
        requires_activation_counts = True

        @torch.no_grad()
        def aggregate(self, server, batch):
            ids = batch["selected_clients"]
            t = batch["study_round"]
            updates = {}
            for key, p in server.model.named_parameters():
                raw = torch.zeros_like(p)
                for i in ids:
                    raw.add_(batch["models"][i].pop(key) - p)
                raw.div_(len(ids))
                p.add_(raw)
                updates[key] = raw
            server.state = server.model.state_dict()

            def vector(keys):
                return torch.cat([updates[k].flatten() for k in keys])

            shared = measure(previous, "shared", vector(shared_keys))
            values = []
            for g, keys in groups.items():
                block = int(g[0].split(".")[1])
                if not any(batch["expert_token_counts"][i][block][g[1]] for i in ids):
                    previous.pop(g, None)
                    continue
                distance = measure(previous, g, vector(keys))
                if distance is not None:
                    values.append(distance)
            if t:
                append(
                    folder / "direction.csv",
                    "round expert_distance shared_distance valid_experts",
                    [[t, np.mean(values) if values else "", shared, len(values)]],
                )
            append(folder / "cohorts.csv", "round clients",
                   [[t, " ".join(map(str, ids))]])

    class Measurement(base.Clients):
        def local_update(self, model_server, selected_clients, round_t):
            batch = super().local_update(model_server, selected_clients, round_t)
            batch["study_round"] = round_t
            if round_t > 0 and (round_t % args.interval == 0 or round_t == cfg.T):
                participation(self, model_server, batch, round_t, groups, args, folder)
            return batch

    cfg = base.load_cfg(
        argparse.Namespace(
            dataset="trec6", partition="dir", dir_alpha=0.1,
            m=args.clients, frac=args.clients // 10, T=args.T, seed=args.seed,
            run_name="training", output_dir=str(folder), server_lr=1.0,
            shared_server_lr=1.0, shared_step_policy="unified",
            expert_rho_mode="uniform", dataset_root=args.dataset_root,
        ),
        "motivation_avg",
    )
    base.set_seed(cfg.seed)
    base.select_device(cfg)
    dataset = base.init_dataset(cfg)
    server = base.Server(cfg, EqualAverage)
    groups = {}
    for name, layer in server.model.named_modules():
        if isinstance(layer, base.MoEFFN):
            for i, expert in enumerate(layer.experts):
                groups[name, i] = [
                    f"{name}.experts.{i}.{k}" for k, _ in expert.named_parameters()
                ]
    expert_keys = {key for keys in groups.values() for key in keys}
    shared_keys = [k for k, _ in server.model.named_parameters() if k not in expert_keys]
    if not groups or not shared_keys:
        raise ValueError("Both expert and shared parameters are required.")
    previous = {}
    clients = Measurement(cfg, dataset)
    base.FL_train(cfg, server, clients, dataset)
    with (folder / "direction.csv").open() as f:
        if [int(r["round"]) for r in csv.DictReader(f)] != list(range(1, cfg.T + 1)):
            raise ValueError("Training stopped before all adjacent rounds were observed.")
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

    cfg = json.loads((root / "avg" / "done.json").read_text())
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

    with (root / "avg" / "direction.csv").open() as f:
        rows = list(csv.DictReader(f))
    if not rows or "shared_distance" not in rows[0]:
        raise ValueError("Need v3 data with shared updates. Use a fresh --output.")
    if [int(r["round"]) for r in rows] != list(range(1, cfg["T"] + 1)):
        raise ValueError("Incomplete direction.csv")
    v = np.array([[float(r[k] or "nan") for k in ("expert_distance", "shared_distance")]
                  for r in rows])
    if np.isinf(v).any() or np.any((v < 0) | (v > 2)):
        raise ValueError("Invalid cosine distance.")
    valid = np.isfinite(v).all(axis=1)
    if not valid.any():
        raise ValueError("No paired expert and shared observations.")
    blocks = []
    with (out / "direction_summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["first_round", "last_round", "valid_rounds", "expert", "shared"])
        for i in range(0, len(rows), span):
            stop = min(i + span, len(rows))
            pairs = v[i:stop][valid[i:stop]]
            means = pairs.mean(0) if len(pairs) else [np.nan, np.nan]
            blocks.append([(i + 1 + stop) / 2, *means])
            w.writerow([i+1, stop, len(pairs), *means])
    x, expert, shared = np.array(blocks).T
    print("Valid pairs of rounds:", valid.sum(), "of", len(rows))
    print("Across-round means [Expert, Shared]:", v[valid].mean(0))
    for y, label, style, marker in [(expert, "Expert", "-", "o"),
                                     (shared, "Shared", "--", "s")]:
        b.plot(x, y, label=label, linestyle=style, lw=1.25,
               marker=marker if len(x) < 12 else None, ms=3)
    b.set(xlabel="(b)  Communication round", ylabel="Cross-round direction dissimilarity")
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
    p.add_argument("--job", choices=["all", "avg", "plot"], default="all")
    p.add_argument("--output", type=Path, default=Path("outputs/motivation/trec6/hml_v3"))
    p.add_argument("--T", type=int, default=500)
    p.add_argument("--clients", type=int, default=200)
    p.add_argument("--interval", type=int, default=50)
    p.add_argument("--draws", type=int, default=100)
    p.add_argument("--seed", type=int, default=77)
    p.add_argument("--dataset-root")
    args = p.parse_args()
    args.output = args.output.resolve()
    if (args.clients < 20 or args.clients % 20 or min(args.T, args.interval) < 1
            or args.draws < 2):
        p.error("Use a multiple of 20 clients, positive T and interval, and >=2 draws")
    folder = args.output / "avg"
    if args.job != "plot":
        if (folder / "done.json").exists():
            if (folder / "done.json").read_text() != settings(args):
                p.error("Settings changed. Choose another --output.")
        elif folder.exists():
            p.error("Incomplete run. Choose another --output or move the old run aside.")
        else:
            folder.mkdir(parents=True)
            train(args, folder)
    if args.job != "avg":
        plot(args.output)


if __name__ == "__main__":
    main()
