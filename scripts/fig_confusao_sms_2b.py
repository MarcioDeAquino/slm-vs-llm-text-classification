# Uso: python3 <script>.py <pasta que contém tcc_slm/ e tcc_replication/> <pasta de saída>
"""Ponto 11: matrizes de confusão do Qwen3.5-2B no SMS, zero-shot × após o fine-tuning.
Mesmo estilo da fig_confusao_covid.pdf (Blues, % por classe verdadeira), com a contagem absoluta abaixo."""
import sys
sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2]]
exec(open(__import__('pathlib').Path(__file__).with_name('metricas_classe.py')).read().split("rows = []")[0])
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

d, m = "sms_spam", "Qwen3.5-2B"
LAB = {"normal": "Normal", "spam": "Spam"}
panels = [("Zero-shot", "basic"), ("Fine-tuning", "finetune")]
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans"})
fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.75), sharey=True)
for ax, (title, p) in zip(axes, panels):
    yt, yp = load(m, p, d)
    assert (yp == "U/E").sum() == 0
    cm = confusion_matrix(yt, yp, labels=CLASSES[d]); v = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(v, cmap="Blues", vmin=0, vmax=1.15)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{100*v[i, j]:.0f}%\n({cm[i, j]})", ha="center", va="center", fontsize=7.5,
                    color="white" if v[i, j] > 0.6 else "black", linespacing=1.1)
    ax.set_xticks([0, 1], [LAB[c] for c in CLASSES[d]]); ax.set_yticks([0, 1], [LAB[c] for c in CLASSES[d]])
    ax.set_xlabel("Previsto"); ax.set_title(title, fontweight="bold", loc="left", fontsize=8.5)
    ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    print(title, cm.tolist())
axes[0].set_ylabel("Verdadeiro")
fig.tight_layout(w_pad=1.2)
fig.savefig(OUT / "fig_confusao_sms_2b.pdf", bbox_inches="tight")
fig.savefig(OUT / "fig_confusao_sms_2b.png", bbox_inches="tight", dpi=200)
