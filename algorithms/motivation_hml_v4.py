"""HML motivation on TREC-6; place next to base.py. Requires numpy, matplotlib
and the repository training environment. No change to the optimizer or routing.

python -u algorithms/motivation_hml_v4.py
python -u algorithms/motivation_hml_v4.py --job train --rates 10 --seeds 77
python algorithms/motivation_hml_v4.py --job plot

One independent equal-client baseline per rate and seed. The framework runs
rounds 0..T. Round 0 initializes the shadow history. A uses 1..T, B probes at
interval multiples and T. A counts valid dispatched tokens including special
tokens at each layer. B reuses sampled uploads and trains only missing clients
at the same broadcast. Reference uploads never enter training or history.
"""
import argparse
import csv
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np


def write(path, fields, rows):
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(fields.split())
        w.writerows(rows)


def effective(x):
    x = np.asarray(x, dtype=float)
    if not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("Invalid dispatch counts")
    den = (x*x).sum(axis=0)
    return np.divide(x.sum(axis=0)**2, den, out=np.zeros_like(den), where=den > 0)


def concentration(counts, ids, groups, t):
    # All layers use top-1 with no token dropping. Each row is one client.
    rows = []
    for layer, keys in groups.items():
        x = np.asarray([counts[i][layer] for i in ids], dtype=float)
        if x.shape != (len(ids), len(keys)):
            raise ValueError("Unexpected dispatch table")
        total = float(effective(x.sum(axis=1)))
        for e, value in enumerate(effective(x)):
            rows.append([t, layer, e, len(ids), total, value,
                         int((x[:, e] > 0).sum()), int(x[:, e].sum())])
    return rows


def points(a):
    return sorted(set(range(a.interval, a.T+1, a.interval)) | {a.T})


def folder(a, rate, seed):
    return a.output / f"seed_{seed}" / f"rate_{rate}"


def settings(a, rate, seed):
    return dict(version=4, dataset="trec6", clients=a.clients, T=a.T, beta=a.beta,
                interval=a.interval, rate=rate, seed=seed, dataset_root=a.dataset_root)


def train(a, rate, seed):
    import torch
    import base

    out = folder(a, rate, seed)
    spec = settings(a, rate, seed)
    done = out / "done.json"
    if done.exists():
        if json.loads(done.read_text()) != spec:
            raise ValueError(f"Settings changed at {out}. Use another --output.")
        print("Already complete:", out)
        return
    if out.exists():
        raise RuntimeError(f"Incomplete run: {out}. Move it aside before retrying.")
    out.mkdir(parents=True)
    k = a.clients * rate // 100
    cfg = base.load_cfg(argparse.Namespace(
        dataset="trec6", partition="dir", dir_alpha=0.1, m=a.clients, frac=k,
        T=a.T, seed=seed, run_name="training", output_dir=str(out),
        server_lr=1., shared_server_lr=1., shared_step_policy="unified",
        expert_rho_mode="uniform", dataset_root=a.dataset_root,
    ), "motivation_avg")
    base.set_seed(seed)
    base.select_device(cfg)
    data = base.init_dataset(cfg)
    groups, history = {}, {}
    checks = points(a)

    class EqualMean(base.Aggregator):
        requires_activation_counts = True

        @torch.no_grad()
        def aggregate(self, server, batch):
            # Apply only the current cohort's equal mean, shared and expert alike.
            ids = batch["selected_clients"]
            for key, p in server.model.named_parameters():
                delta = torch.zeros_like(p)
                for i in ids:
                    delta.add_(batch["models"][i].pop(key) - p)
                p.add_(delta.div_(len(ids)))
            server.state = server.model.state_dict()

    server = base.Server(cfg, EqualMean)
    for name, layer in server.model.named_modules():
        if isinstance(layer, base.MoEFFN):
            groups[int(name.split(".")[1])] = [
                [f"{name}.experts.{e}.{key}" for key, _ in expert.named_parameters()]
                for e, expert in enumerate(layer.experts)]
    if not groups or cfg.top_k != 1:
        raise ValueError("Expected TREC-6 top-1 MoE")
    expert_keys = [key for layer in groups.values() for keys in layer for key in keys]

    @torch.no_grad()
    def add_updates(sums, state, batch):
        for i in batch["selected_clients"]:
            local = batch["models"][i]
            for key in expert_keys:
                sums[key].add_(local[key] - state[key])

    def reference(model, state, sums, ids, t):
        # Summation buffers contain the selected clients exactly once.
        full = {key: value.clone() for key, value in sums.items()}
        missing = sorted(set(range(cfg.m)) - set(ids))
        py, ns = random.getstate(), np.random.get_state()
        mps = torch.mps.get_rng_state() if str(cfg.device) == "mps" else None
        try:
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]
                                       if torch.cuda.is_available() else []):
                other = base.Clients(cfg, data)
                for i in missing:
                    extra = other.local_update(model, [i], t)
                    add_updates(full, state, extra)
                    del extra
        finally:
            random.setstate(py)
            np.random.set_state(ns)
            if mps is not None:
                torch.mps.set_rng_state(mps)
        return {key: x.div_(cfg.m) for key, x in full.items()}

    class Observed(base.Clients):
        def local_update(self, model_server, selected_clients, round_t):
            t = round_t
            batch = super().local_update(model_server, selected_clients, t)
            ids = batch["selected_clients"]
            if len(set(ids)) != k or len(ids) != k:
                raise ValueError("Unexpected cohort")
            counts = batch["expert_token_counts"]
            obs = concentration(counts, ids, groups, t)
            if t:
                write(out/"coverage.csv",
                      "round layer expert selected token_eff expert_eff active tokens", obs)
            state = model_server.state_dict()
            sums = {key: torch.zeros_like(state[key]) for key in expert_keys}
            add_updates(sums, state, batch)
            full = reference(model_server, state, sums, ids, t) if t in checks else None
            rows = []
            for t0, layer, e, _, _, _, active, _ in obs:
                keys = groups[layer][e]
                def vector(buf):
                    return torch.cat([buf[key].reshape(-1) for key in keys])
                raw = vector(sums).div_(k)
                # History follows communication rounds. Idle experts contribute zero.
                h = history.get((layer, e))
                if h is None:
                    h = history[layer, e] = torch.zeros_like(raw)
                h.mul_(a.beta)
                if active:
                    h.add_(raw)
                if full is None:
                    continue
                ref = vector(full)
                norms = [float(x.norm()) for x in (raw, h, ref)]
                if not np.isfinite(norms).all():
                    raise FloatingPointError(f"Invalid norm at {t}/{layer}/{e}")
                if active and min(norms) > 0:
                    scores = [float(np.clip(float(x.dot(ref))/(n*norms[2]), -1, 1))
                              for x, n in zip((raw, h), norms)]
                    rows.append([t0, layer, e, *scores, *norms])
            if full is not None:
                if not rows:
                    raise ValueError(f"No valid paired directions at {t}")
                write(out/"alignment.csv",
                      "round layer expert current history current_norm history_norm ref_norm", rows)
            return batch

    base.FL_train(cfg, server, Observed(cfg, data), data)
    summarize(out, a, rate)
    done.write_text(json.dumps(spec, indent=2))


def summarize(out, a, rate):
    def read(name):
        z = np.loadtxt(out/name, delimiter=",", skiprows=1, ndmin=2)
        if not z.size or not np.isfinite(z).all():
            raise ValueError(f"Incomplete {out/name}")
        return z
    x, y = read("coverage.csv"), read("alignment.csv")
    if not np.array_equal(np.unique(x[:,0]), np.arange(1,a.T+1)) or not np.array_equal(
            np.unique(y[:,0]), points(a)):
        raise ValueError(f"Missing rounds in {out}")
    if (x[:,3] != a.clients*rate//100).any() or (np.abs(y[:,3:5]) > 1.000001).any():
        raise ValueError(f"Invalid data in {out}")
    # A: ignore completely idle experts, report their fraction separately.
    # B: same valid experts for both directions, equal weight per checkpoint.
    coverage = []
    for t in range(1,a.T+1):
        block = x[x[:,0] == t]
        valid = block[:,6] > 0
        if not valid.any():
            raise ValueError(f"No active experts at {t}")
        coverage.append([block[0,3], block[:,4].mean(), block[valid,5].mean(),
                         1-valid.mean()])
    b = np.array([y[y[:,0] == t,3:5].mean(0) for t in points(a)])
    return np.r_[np.mean(coverage,axis=0), b.mean(0), (b[:,1]-b[:,0]).mean()]


def plot(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dest = a.output/"figures"
    dest.mkdir(exist_ok=True, parents=True)
    values = []
    for rate in a.rates:
        by_seed = []
        for seed in a.seeds:
            out = folder(a, rate, seed)
            if json.loads((out/"done.json").read_text()) != settings(a, rate, seed):
                raise ValueError(f"Check CLI settings for {out}")
            by_seed.append(summarize(out, a, rate))
        values.append(by_seed)
    z = np.asarray(values)
    fields = "selected token_eff expert_eff idle_fraction current history paired_gain".split()
    with (dest/"by_seed.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["rate","seed",*fields])
        for i,r in enumerate(a.rates):
            for j,s in enumerate(a.seeds):
                w.writerow([r,s,*z[i,j]])
    mu = z.mean(1)
    sd = z.std(1,ddof=1) if len(a.seeds)>1 else None
    with (dest/"summary.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["rate",*fields,*[k+"_sd" for k in fields]])
        for i,r in enumerate(a.rates):
            w.writerow([r,*mu[i],*(sd[i] if sd is not None else [""]*len(fields))])
    plt.rcParams.update({"font.size":9,"legend.fontsize":8,"legend.frameon":False,
                         "axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
    fig, (left,right) = plt.subplots(1,2,figsize=(7.6,3.05),layout="constrained")
    for ax,letter in zip((left,right),"ab"):
        ax.set_axisbelow(True)
        ax.grid(axis="y",alpha=.2)
        ax.set_xlabel(f"({letter})  Client participation rate")
    for j,(label,style,color) in enumerate([
        ("Selected clients","^:","#545B65"),("All tokens","s--","#CE5827"),
        ("Expert tokens","o-","#176494")]):
        left.errorbar(a.rates,mu[:,j],yerr=None if sd is None else sd[:,j],
                      fmt=style,color=color,label=label,capsize=2,ms=4)
    labels = [f"{r}%" for r in a.rates]
    left.set_xticks(a.rates, labels)
    left.set_ylabel("Effective number of clients")
    left.set_ylim(bottom=0)
    left.legend()
    x = np.arange(len(labels))
    for i,(label,color) in enumerate([("Current","#176494"),("History-averaged","#CE5827")]):
        right.bar(x+.38*(i-.5),mu[:,4+i],width=.38,color=color,label=label,
                  yerr=None if sd is None else sd[:,4+i],capsize=2)
    right.axhline(0,color="#777777",lw=.6)
    right.set_xticks(x, labels)
    right.set_ylabel("Cosine with full participation")
    right.legend(ncol=2,loc="lower center",bbox_to_anchor=(.5,1))
    fig.canvas.draw()
    boxes = [ax.get_tightbbox(fig.canvas.get_renderer()).transformed(
             fig.dpi_scale_trans.inverted()).padded(.035) for ax in (left,right)]
    fig.set_layout_engine("none")
    for ext in ("pdf","png"):
        fig.savefig(dest/f"HML.{ext}",dpi=400)
        for tag,box in zip("ab",boxes):
            fig.savefig(dest/f"HML_{tag}.{ext}",dpi=400,bbox_inches=box)
    plt.close(fig)
    print("Saved",dest,"(error bars: sample SD across seeds)" if sd is not None else "(one seed)")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--job",choices=["all","train","plot"],default="all")
    p.add_argument("--output",type=Path,default=Path("outputs/motivation/trec6/hml_v4"))
    p.add_argument("--rates",type=int,nargs="+",default=[5,10,20,30,50])
    p.add_argument("--seeds",type=int,nargs="+",default=[77,78,79])
    p.add_argument("--clients",type=int,default=200)
    p.add_argument("--T",type=int,default=500)
    p.add_argument("--interval",type=int,default=50)
    p.add_argument("--beta",type=float,default=.85)
    p.add_argument("--dataset-root")
    a = p.parse_args()
    a.output = a.output.resolve()
    a.rates = sorted(set(a.rates))
    a.seeds = sorted(set(a.seeds))
    if (min(a.T,a.interval,a.clients)<1 or not 0<=a.beta<1 or
        any(r<=0 or r>100 or a.clients*r%100 or a.clients*r//100<2 for r in a.rates)):
        p.error("Use positive T and interval, beta in [0,1), and rates selecting >=2 whole clients.")
    if a.job == "all":
        for rate in a.rates:
            for seed in a.seeds:
                subprocess.run([sys.executable,"-u",__file__,*sys.argv[1:],
                                "--job","train","--rates",str(rate),"--seeds",str(seed)],check=True)
    elif a.job == "train":
        for rate in a.rates:
            for seed in a.seeds:
                train(a,rate,seed)
    if a.job != "train":
        plot(a)


if __name__ == "__main__":
    main()
