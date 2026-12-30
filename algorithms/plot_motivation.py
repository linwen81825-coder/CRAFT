#!/usr/bin/env python3
"""在 CRAFT 根目录执行 python plot_motivation_v8.py。只绘图，不训练。
依赖 numpy、matplotlib。默认使用单个 seed 77。
--root 指向 outputs/motivation/trec6；--hml 指向 hml_v4；
--cdsc 指向包含 pairs.csv 和 error.csv 的 hml 文件夹。
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.ticker import MaxNLocator

from functools import lru_cache
from matplotlib import font_manager
from matplotlib.text import Text

RATES = [5,10,20,30,50]
FONT_DIR = Path("/home/lw/.local/share/fonts")
FONT_FILENAMES = {
    "regular": "times.ttf",       # 常规
    "bold": "timesbd.ttf",        # 粗体
    "italic": "timesi.ttf",       # 斜体
    "bold_italic": "timesbi.ttf",  # 粗斜体
}


@lru_cache(maxsize=1)
def load_times_fonts() -> dict[str, Path]:
    """注册指定目录的四种字形，供图中文字按文件路径使用。"""
    paths = {kind: (FONT_DIR.expanduser() / name).resolve()
             for kind, name in FONT_FILENAMES.items()}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("缺少指定字体文件：\n  " + "\n  ".join(missing)
                                + "\n请检查脚本顶部 FONT_DIR 和字体文件名。")
    for kind, path in paths.items():
        try:
            font_manager.fontManager.addfont(str(path))
        except (OSError, RuntimeError) as exc:
            raise ValueError(f"无法加载字体文件 {path}：{exc}") from exc
        print(f"[字体] {kind}: {path}")
    family = font_manager.FontProperties(fname=str(paths["regular"])).get_name()
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = [family]
    return paths


def apply_times_fonts(fig) -> None:
    """绑定坐标轴、刻度、图例等文字的字体文件，保留各自字号和字形。"""
    paths = load_times_fonts()
    # 先生成刻度文字，再统一绑定文件；包括坐标轴的科学计数偏移文字。
    for ax in fig.axes:
        for minor in (False, True):
            ax.get_xticklabels(minor=minor)
            ax.get_yticklabels(minor=minor)
    for text in fig.findobj(match=Text):
        props = text.get_fontproperties().copy()
        weight = props.get_weight()
        numeric_weight = font_manager.weight_dict.get(weight, 400) if isinstance(weight, str) else weight
        bold = numeric_weight >= 600
        italic = props.get_style() in {"italic", "oblique"}
        kind = "bold_italic" if bold and italic else "bold" if bold else "italic" if italic else "regular"
        props.set_file(str(paths[kind]))
        text.set_fontproperties(props)

# 按单栏内的半栏成品尺寸设计。PDF 物理尺寸固定，不再二次裁边。
FIG_WIDTH, FIG_HEIGHT = 118/72, 67/72
plt.rcParams.update({"font.size":7.6,"xtick.labelsize":7.0,"ytick.labelsize":7.0,
    "axes.linewidth":.48,"pdf.fonttype":42,"ps.fonttype":42,"savefig.bbox":None})
PLOT_STYLES = [
    {"color": "#1689D8", "linestyle": (0, (5.0, 1.3, 1.6, 1.3)), "linewidth": .55},
    {"color": "#A500A5", "linestyle": "-", "linewidth": .55},
    {"color": "#19C4C7", "linestyle": (0, (1.0, 1.15)), "linewidth": .55},
    {"color": "#F4BE00", "linestyle": (0, (5.0, 1.3, 1.4, 1.3)), "linewidth": .55},
    {"color": "#8A8A8A", "linestyle": (0, (3.2, 1.8)), "linewidth": .55},
]

def table(path):
    print("Reading:", path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check_seed(folder, seed):
    path = folder/"done.json"
    if path.exists():
        if int(json.loads(path.read_text())["seed"]) != seed:
            raise ValueError(f"{path} 的 seed 与指定值 {seed} 不符")
    else:
        print(f"注意：缺少 {path}，请确认数据来自 seed {seed}。")


def hml_data(folder, seed):
    path = folder/"figures"/"by_seed.csv"
    if path.exists():
        rows = [r for r in table(path) if int(r["seed"]) == seed]
        rows.sort(key=lambda r:int(r["rate"]))
        if [int(r["rate"]) for r in rows] != RATES:
            raise ValueError(f"{path} 中 seed {seed} 的五种参与率缺失或重复")
        return np.array([[float(r[k]) for k in ("selected","token_eff","expert_eff",
                                                 "current","history")] for r in rows])
    # 只跑过 --job train 时，从每个参与率的原始表重算，保持 V4 的平均顺序。
    out = []
    for rate in RATES:
        d = folder/f"seed_{seed}"/f"rate_{rate}"
        check_seed(d,seed)
        a = np.loadtxt(d/"coverage.csv",delimiter=",",skiprows=1,ndmin=2)
        b = np.loadtxt(d/"alignment.csv",delimiter=",",skiprows=1,ndmin=2)
        stats = []
        for t in np.unique(a[:,0]):
            z = a[a[:,0]==t]
            stats.append([z[0,3], z[:,4].mean(), z[z[:,6]>0,5].mean()])
        scores = [b[b[:,0]==t,3:5].mean(0) for t in np.unique(b[:,0])]
        out.append(np.r_[np.mean(stats,axis=0),np.mean(scores,axis=0)])
    return np.asarray(out)


def cdsc_data(folder, seed):
    check_seed(folder,seed)
    print("Reading:",folder/"pairs.csv")
    tv, diff = np.loadtxt(folder/"pairs.csv", delimiter=",",skiprows=1,
                          usecols=(1,2), unpack=True, ndmin=2)
    if not np.isfinite(tv).all() or np.any((tv<0)|(tv>1)) or not np.isfinite(diff).all():
        raise ValueError("pairs.csv 数值异常")
    ids = np.minimum(9,(10*tv).astype(int))
    n = np.bincount(ids,minlength=10)
    keep = n>0
    x = (np.arange(10)[keep]+.5)/10
    y = np.bincount(ids,weights=diff,minlength=10)[keep]/n[keep]
    errors = np.loadtxt(folder/"error.csv",delimiter=",",skiprows=1,ndmin=2)
    series = []
    for scenario in (0,1):
        block = errors[errors[:,1]==scenario]
        if not np.array_equal(np.unique(block[:,3]),np.arange(1,31)):
            raise ValueError("error.csv 必须包含两种情景各 30 个累积步")
        series.append([block[block[:,3]==j,4].mean() for j in range(1,31)])
    return x,y,np.asarray(series)



def line(ax,x,y,name,index):
    # 短序列逐点标记，30 步曲线只稀疏显示符号，所有原始数据均参与连线。
    marker, size = [("o", 2.35), ("^", 2.65), ("D", 2.25)][index]
    where = [0, 2, 5, 8, 11, 14, 17, 20, 23, 26, 29] if len(x)==30 else 1
    ax.plot(x,y,label=name,**PLOT_STYLES[index],
            marker=marker, markersize=size, markeredgewidth=.52,
            markerfacecolor="white", markeredgecolor=PLOT_STYLES[index]["color"],
            markevery=where,
            solid_capstyle="butt",dash_capstyle="butt",zorder=3)


def panel(i,h,d):
    x,y,err=d
    fig=plt.figure(figsize=(FIG_WIDTH,FIG_HEIGHT),dpi=288)
    ax=fig.add_axes([21.5/118,18/67,91/118,45.5/67])
    loc="upper left"
    if i==0:
        line(ax,RATES,h[:,0],"Selected",1)
        line(ax,RATES,h[:,1],"All tokens",0)
        line(ax,RATES,h[:,2],"Per expert",2)
        ax.set(xlim=(1,53),xticks=RATES,ylim=(0,h[:,0].max()*1.32))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5,integer=True))
        labels=("Participation rate (%)","Effective clients")
    elif i==1:
        pos=np.arange(5)
        for j,name in enumerate(("Current","History")):
            ax.bar(pos+(j-.5)*.37,h[:,3+j],.35,color=PLOT_STYLES[j]["color"],
                   label=name,edgecolor="black",linewidth=.5,zorder=3)
        ax.set_xticks(pos,[str(r) for r in RATES])
        ax.set(xlim=(-.55,4.55),ylim=(min(0,h[:,3:].min()-.04),1.08))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6,steps=[1,2,5,10]))
        labels=("Participation rate (%)","Cosine similarity")
    elif i==2:
        line(ax,x,y,None,0)
        ax.set(xlim=(0,1),xticks=np.linspace(0,1,6))
        ax.margins(y=.12)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6,steps=[1,2,5,10]))
        labels=("Class distance (TV)","Cosine Distance")
    else:
        for j,name in enumerate(("Random","Class-biased")):
            line(ax,np.arange(1,31),err[j],name,j)
        ax.set(xlim=(0,31),xticks=np.arange(0,31,5),ylim=(0,err.max()*1.10))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6,steps=[1,2,5,10]))
        labels=("Accumulated updates","Relative sq. error")
        loc="center right"
    ax.set_xlabel(labels[0],fontsize=7.6,labelpad=.45)
    ax.set_ylabel(labels[1],fontsize=7.25,labelpad=.55)
    ax.grid(which="major", axis="both", visible=True, linestyle="-", linewidth=.35,
            color="#D9D9D9", alpha=0.9, zorder=0)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_linewidth(.48)
        spine.set_color("black")
    ax.tick_params(axis="both", which="major", direction="in", width=.45,
                   length=1.55, top=True, right=True, pad=1.)
    if i!=2:
        legend = ax.legend(
            loc=loc, ncol=1, bbox_to_anchor=(.99,.33) if i==3 else None,
            frameon=True, fancybox=False, framealpha=1.0, edgecolor="black", facecolor="white",
            borderpad=0.22, labelspacing=0.04, columnspacing=0.8,
            borderaxespad=.22, handlelength=1.1, handletextpad=0.25, fontsize=6.7,
        )
        legend.get_frame().set_linewidth(.43)

    apply_times_fonts(fig)
    fig.canvas.draw()
    return fig


def export(out,h,d,dpi):
    if not all(np.isfinite(x).all() for x in (h,*d)):
        raise ValueError("数据中含非有限值，请检查输入")
    out.mkdir(parents=True,exist_ok=True)
    for i,name in enumerate(("HML_a","HML_b","CDSC_a","CDSC_b")):
        fig=panel(i,h,d)
        for ext in ("png","pdf"):
            path=out/f"{name}.{ext}"
            fig.savefig(path,dpi=dpi)
            print("Saved:",path)
        plt.close(fig)


def main():
    global FONT_DIR
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("outputs/motivation/trec6"))
    p.add_argument("--seed",type=int,default=77)
    p.add_argument("--hml",type=Path)
    p.add_argument("--cdsc",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--font-dir",type=Path,default=FONT_DIR)
    p.add_argument("--dpi",type=int,default=600)
    a=p.parse_args()
    FONT_DIR=a.font_dir.expanduser()
    load_times_fonts()
    h=hml_data(a.hml or a.root/"hml_v4",a.seed)
    d=cdsc_data(a.cdsc or a.root/"hml",a.seed)
    export(a.out or a.root/f"large_text_seed_{a.seed}",h,d,a.dpi)


if __name__=="__main__":
    main()
