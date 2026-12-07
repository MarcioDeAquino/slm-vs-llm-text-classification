import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch
import sys
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["pdf.fonttype"] = 42

W, H, DPI = 1403, 506, 250  # pixel grid of the original figure at 250 dpi
fig = plt.figure(figsize=(W / DPI, H / DPI))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")

GRAY = ("#F0EFEB", "#A3A29E")
BLUE = ("#E7F0FA", "#2A77D2")
ORNG = ("#FBF0EB", "#E8692F")
T_DARK, T_SUB, ARROW = "#161616", "#4A4A4A", "#6A6A6A"
LW = 0.95
FS_T, FS_S, FS_SS, FS_L, FS_N = 6.9, 6.0, 5.2, 6.0, 5.4


def box(x0, x1, y0, y1, style, title=None, lines=(), ty=None, ly=(), sub_fs=FS_S, num=None):
    face, edge = style
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                boxstyle="round,pad=0,rounding_size=10",
                                fc=face, ec=edge, lw=0.95, zorder=2))
    cx = (x0 + x1) / 2
    if title:
        ax.text(cx, ty, title, ha="center", va="center", fontsize=FS_T,
                fontweight="bold", color=T_DARK, zorder=3)
    for t, y in zip(lines, ly):
        ax.text(cx, y, t, ha="center", va="center", fontsize=sub_fs, color=T_SUB, zorder=3)
    if num is not None:
        ccol = "#6B6965" if style is GRAY else BLUE[1]
        ax.add_patch(Circle((x0 + 24, y0 + 23), 13.5, fc=ccol, ec="none", zorder=3))
        ax.text(x0 + 24, y0 + 23.5, str(num), ha="center", va="center", fontsize=FS_N,
                fontweight="bold", color="white", zorder=4)


def arrow(p, q, color=ARROW, dashed=False):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>,head_length=3.8,head_width=2.1",
                                 color=color, lw=0.9, linestyle=(0, (2.2, 1.6)) if dashed else "-",
                                 shrinkA=0, shrinkB=0, zorder=1, mutation_scale=1))


# Top row
box(234, 428, 27, 107, GRAY, "Treino", ["do estudo base"], ty=55, ly=[83], sub_fs=FS_SS)
box(447, 661, 27, 107, BLUE, "Fine-tuning", ["LoRA + 10% val."], ty=55, ly=[83], sub_fs=FS_SS)
arrow((428, 67), (447, 67))
arrow((554, 107), (554, 165))

# Legend
for y, st, t in [(30, GRAY, "protocolo de Wang et al. (2024)"),
                 (58, BLUE, "extensão deste trabalho"),
                 (87, ORNG, "medição de custo")]:
    ax.add_patch(FancyBboxPatch((690, y - 9), 30, 18, boxstyle="round,pad=0,rounding_size=4",
                                fc=st[0], ec=st[1], lw=0.95))
    ax.text(733, y, t, ha="left", va="center", fontsize=FS_L, color=T_SUB)

# Main row
Y0, Y1 = 165, 315
main = [(11, 205, GRAY, "Dados", ["4 bases", "800 de teste"]),
        (234, 428, GRAY, "Prompt", ["basic ou", "few-shot"]),
        (457, 651, BLUE, "Modelo", ["SLM ou", "referência"]),
        (680, 874, BLUE, "Geração", ["greedy,", "batch 1"]),
        (903, 1097, BLUE, "Interpretação", ["JSON → classe", "ou U/E"])]
for i, (x0, x1, st, t, ls) in enumerate(main, 1):
    box(x0, x1, Y0, Y1, st, t, ls, ty=220, ly=[258, 284], num=i)
for a, b in [(205, 234), (428, 457), (651, 680), (874, 903)]:
    arrow((a, 240), (b, 240))

# Outputs
box(1150, 1388, 118, 234, BLUE, "Desempenho", ["ACC · F1 · IC 95%", "teste pareado"],
    ty=152, ly=[185, 211])
box(1150, 1388, 254, 350, GRAY, "Confiabilidade", ["taxa U/E"], ty=288, ly=[320])
ax.plot([1097, 1125], [240, 240], color=ARROW, lw=0.9, zorder=1, solid_capstyle="butt")
arrow((1125, 240), (1150, 182))
arrow((1125, 240), (1150, 297))

# Cost
box(400, 1140, 398, 475, ORNG, "Custo",
    ["tokens · VRAM · latência · throughput · tempo de treino · FLOPs"], ty=425, ly=[451])
arrow((554, 315), (554, 398), color=ORNG[1], dashed=True)
arrow((777, 315), (777, 398), color=ORNG[1], dashed=True)

out = sys.argv[1] if len(sys.argv) > 1 else "fig_pipeline_v4.pdf"
fig.savefig(out)
fig.savefig(out.replace(".pdf", ".png"), dpi=DPI)
