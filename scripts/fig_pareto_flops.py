"""Figura 4: F1 ponderado após o treino × FLOPs de treino por base (escala log), com fronteira de Pareto.
Inclui DistilBERT; TF-IDF + RL (custo desprezível) aparece como linha de referência pontilhada.
v12: offsets dos rótulos e rótulos '(fora do eixo)' ajustados para eliminar sobreposições."""
import sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

MET, FLOPS, OUT = sys.argv[1], sys.argv[2], sys.argv[3]   # metricas_por_classe.csv, flops_por_base_corrigido.csv, prefixo de saída
DS = ["sms_spam", "financial_sentiment", "Corona_NLP_new", "ecommerceDataset"]
TITLE = {"sms_spam": "SMS", "financial_sentiment": "Financeira", "Corona_NLP_new": "COVID-19", "ecommerceDataset": "E-commerce"}
LABEL = {"Qwen3.5-0.8B": "0,8B", "Qwen3.5-2B": "2B", "Qwen3.5-4B": "4B", "Qwen3.5-9B": "9B",
         "gemma-4-E2B-it": "E2B", "gemma-4-E4B-it": "E4B", "DistilBERT": "DistilBERT"}
FAM = {"Qwen3.5-0.8B": "q", "Qwen3.5-2B": "q", "Qwen3.5-4B": "q", "Qwen3.5-9B": "q",
       "gemma-4-E2B-it": "g", "gemma-4-E4B-it": "g", "DistilBERT": "d"}
COL = {"q": "#3a7fc4", "g": "#e8743b", "d": "#2a9d6f"}
MARK = {"q": "o", "g": "o", "d": "D"}

# Offsets (dx, dy) em pontos calibrados por base para evitar qualquer sobreposição
OFF = {
    # SMS
    ("sms_spam", "DistilBERT"): (3, 4),
    ("sms_spam", "Qwen3.5-0.8B"): (-20, -10),
    ("sms_spam", "Qwen3.5-2B"): (-14, 3),
    ("sms_spam", "gemma-4-E2B-it"): (-18, 4),
    ("sms_spam", "Qwen3.5-4B"): (3, -8),
    ("sms_spam", "gemma-4-E4B-it"): (-6, 5),
    ("sms_spam", "Qwen3.5-9B"): (-5, -10),
    # Financeira
    ("financial_sentiment", "DistilBERT"): (3, 4),
    ("financial_sentiment", "Qwen3.5-0.8B"): (-16, 4),
    ("financial_sentiment", "Qwen3.5-2B"): (-14, -9),
    ("financial_sentiment", "gemma-4-E2B-it"): (-14, 5),
    ("financial_sentiment", "Qwen3.5-4B"): (-5, -11),
    ("financial_sentiment", "gemma-4-E4B-it"): (4, -3),
    ("financial_sentiment", "Qwen3.5-9B"): (-12, 5),
    # COVID-19
    ("Corona_NLP_new", "DistilBERT"): (3, 4),
    ("Corona_NLP_new", "Qwen3.5-0.8B"): (-10, -10),
    ("Corona_NLP_new", "Qwen3.5-2B"): (-14, 4),
    ("Corona_NLP_new", "gemma-4-E2B-it"): (4, -2),
    ("Corona_NLP_new", "Qwen3.5-4B"): (-5, 5),
    ("Corona_NLP_new", "gemma-4-E4B-it"): (4, -3),
    ("Corona_NLP_new", "Qwen3.5-9B"): (3, -8),
    # E-commerce
    ("ecommerceDataset", "DistilBERT"): (4, 3),
    ("ecommerceDataset", "Qwen3.5-0.8B"): (-18, -3),
    ("ecommerceDataset", "Qwen3.5-2B"): (-14, -9),
    ("ecommerceDataset", "gemma-4-E2B-it"): (-16, -8),
    ("ecommerceDataset", "Qwen3.5-4B"): (4, 2),
    ("ecommerceDataset", "gemma-4-E4B-it"): (4, -3),
    ("ecommerceDataset", "Qwen3.5-9B"): (-12, 4),
}

m = pd.read_csv(MET); f = pd.read_csv(FLOPS)
f["model"] = f.model.replace({"distilbert-base-uncased": "DistilBERT"})
gen = m[(m.prompt == "finetune") & (m.model.isin(LABEL))][["model", "dataset", "F1w"]]
bl = m[m.model.isin(["DistilBERT", "TF-IDF+LR"])][["model", "dataset", "F1w"]]
pts = pd.concat([gen, bl[bl.model == "DistilBERT"]]).merge(f[["model", "dataset", "train_flops"]], on=["model", "dataset"])
tfidf = bl[bl.model == "TF-IDF+LR"].set_index("dataset").F1w

plt.rcParams.update({"font.size": 7.5, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.1))
frontier_all = {}
for ax, d in zip(axes, DS):
    p = pts[pts.dataset == d].sort_values(["train_flops", "F1w"], ascending=[True, False]).reset_index(drop=True)
    best, front = -1, []
    for _, r in p.iterrows():
        if r.F1w > best + 1e-9:
            front.append(r.model); best = r.F1w
    frontier_all[d] = front
    fr = p[p.model.isin(front)].sort_values("train_flops")
    xs, ys = [], []
    for i, (_, r) in enumerate(fr.iterrows()):
        if i: xs.append(r.train_flops / 1e15); ys.append(ys[-1])
        xs.append(r.train_flops / 1e15); ys.append(r.F1w)
    ax.plot(xs, ys, ls="--", color="black", lw=0.8, zorder=1)
    for _, r in p.iterrows():
        on = r.model in front; fam = FAM[r.model]
        ax.scatter(r.train_flops / 1e15, r.F1w, s=22 if on else 16, marker=MARK[fam], color=COL[fam],
                   alpha=1 if on else 0.45, edgecolor="none", zorder=3)
        ax.annotate(LABEL[r.model], (r.train_flops / 1e15, r.F1w), xytext=OFF.get((d, r.model), (3, 3)), textcoords="offset points",
                    fontsize=6.2, fontweight="bold" if on else "normal", color="black" if on else "0.45")
    lo, hi = p.F1w.min(), p.F1w.max(); pad = max(0.004, (hi - lo) * 0.25)
    ylo, yhi = lo - pad, hi + pad
    t = tfidf[d]
    if ylo <= t <= yhi:
        ax.axhline(t, ls=":", color="0.35", lw=0.9, zorder=0)
        if d == "ecommerceDataset":
            ax.text(0.03, t - (yhi - ylo) * 0.03, "TF-IDF + RL", transform=ax.get_yaxis_transform(), ha="left", va="top", fontsize=5.8, color="0.3")
        else:
            ax.text(0.98, t - (yhi - ylo) * 0.03, "TF-IDF + RL", transform=ax.get_yaxis_transform(), ha="right", va="top", fontsize=5.8, color="0.3")
    else:
        ax.text(0.03, 0.03, f"TF-IDF + RL: {t:.3f}".replace(".", ",") + " (fora)", transform=ax.transAxes,
                ha="left", va="bottom", fontsize=5.4, color="0.3")
    xmin, xmax = (p.train_flops / 1e15).min(), (p.train_flops / 1e15).max()
    ax.set_xlim(xmin * 0.7, xmax * 1.45)
    ax.set_ylim(ylo, yhi); ax.set_xscale("log")
    ax.set_title(TITLE[d], loc="left", fontweight="bold", fontsize=8)
    ax.set_xlabel("FLOPs de treino (PFLOP, log)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.3f}".replace(".", ",")))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
    ax.grid(alpha=0.25, lw=0.5)

axes[0].set_ylabel("F1 ponderado")
h = [Line2D([], [], marker="o", ls="", color=COL["q"], label="Qwen3.5 (LoRA)"),
     Line2D([], [], marker="o", ls="", color=COL["g"], label="Gemma 4 (LoRA)"),
     Line2D([], [], marker="D", ls="", color=COL["d"], label="DistilBERT (ajuste completo)"),
     Line2D([], [], ls=":", color="0.35", label="TF-IDF + RL (custo desprezível)"),
     Line2D([], [], ls="--", color="black", lw=0.8, label="Fronteira de Pareto")]
fig.legend(handles=h, loc="lower center", ncol=5, frameon=False, fontsize=6.8, bbox_to_anchor=(0.5, -0.04))
fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=0.8)
fig.savefig(OUT + ".pdf", bbox_inches="tight"); fig.savefig(OUT + ".png", bbox_inches="tight", dpi=200)
for d in DS: print(TITLE[d], "fronteira:", frontier_all[d])
