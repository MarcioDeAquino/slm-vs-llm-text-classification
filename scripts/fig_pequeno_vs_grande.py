"""Ponto 8: 'Modelo pequeno ajustado × modelo grande sem ajuste' — F1 ponderado do Qwen3.5-0,8B (zero-shot e ajustado)
e do Qwen3.5-9B (zero-shot), por base, com a diferença pareada 0,8B ajustado − 9B zero-shot e seu IC de 95%."""
import sys, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2]]
exec(open(__import__("pathlib").Path(__file__).with_name("metricas_classe.py")).read().split("rows = []")[0])
from sklearn.metrics import f1_score

def f1v(t, p, cl):
    ok = p != "U/E"; return f1_score(t[ok], p[ok], average="weighted", labels=cl, zero_division=0)

TITLE = {"sms_spam": "SMS", "financial_sentiment": "Financeira", "Corona_NLP_new": "COVID-19", "ecommerceDataset": "E-commerce"}
BARS = [("Qwen3.5-0,8B zero-shot", "Qwen3.5-0.8B", "basic", "#b9d3ec"),
        ("Qwen3.5-9B zero-shot", "Qwen3.5-9B", "basic", "#5b5b8f"),
        ("Qwen3.5-0,8B ajustado (LoRA)", "Qwen3.5-0.8B", "finetune", "#3a7fc4")]
br = lambda v, nd=3: f"{v:.{nd}f}".replace(".", ",")
plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 4, figsize=(3.5, 2.0), sharey=True)
for ax, d in zip(axes, DATASETS):
    cl = CLASSES[d]; vals = []
    for _, m, p, _c in BARS:
        yt, yp = load(m, p, d); vals.append(f1v(yt, yp, cl))
    yt, a = load("Qwen3.5-0.8B", "finetune", d); _, b = load("Qwen3.5-9B", "basic", d)
    rng = np.random.default_rng(0); ds = []
    for _ in range(2000):
        i = rng.integers(0, 800, 800); ds.append(f1v(yt[i], a[i], cl) - f1v(yt[i], b[i], cl))
    lo, hi = np.percentile(ds, [2.5, 97.5]); diff = vals[2] - vals[1]
    x = np.arange(3)
    ax.bar(x, vals, color=[c for *_, c in BARS], width=0.72)
    for xi, v in zip(x, vals):
        ax.text(xi, v + 0.015, br(v), ha="center", va="bottom", fontsize=5.6, rotation=90)
    # destaque: distância entre 0,8B ajustado e 9B zero-shot
    ax.annotate("", xy=(2, vals[2]), xytext=(2, vals[1]), arrowprops=dict(arrowstyle="->", color="#c0392b", lw=0.9))
    ax.plot([1.36, 2], [vals[1], vals[1]], ls=":", color="#c0392b", lw=0.8)
    ax.text(0.5, 1.12, f"+{br(100*diff, 1)} pp", transform=ax.transAxes, ha="center", fontsize=6.5, color="#c0392b", fontweight="bold")
    ax.text(0.5, 1.03, f"[{br(100*lo, 1)}; {br(100*hi, 1)}]", transform=ax.transAxes, ha="center", fontsize=5.4, color="#c0392b")
    ax.set_title(TITLE[d], fontsize=7.5, fontweight="bold", pad=17)
    ax.set_xticks([])
    ax.set_ylim(0, 1.18); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: br(v, 2)))
    ax.tick_params(axis="x", length=0); ax.grid(axis="y", alpha=0.25, lw=0.5)
    print(d, [round(v, 4) for v in vals], round(100 * diff, 2), round(100 * lo, 2), round(100 * hi, 2))
axes[0].set_ylabel("F1 ponderado")
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=c, label=l) for l, *_, c in BARS], loc="lower center", ncol=3, frameon=False,
           fontsize=5.6, bbox_to_anchor=(0.5, -0.02), handlelength=1.0, columnspacing=0.8)
fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=0.3)
out = sys.argv[2]
fig.savefig(out + ".pdf", bbox_inches="tight"); fig.savefig(out + ".png", bbox_inches="tight", dpi=220)
