# Uso: python3 <script>.py <pasta que contém tcc_slm/ e tcc_replication/> <pasta de saída>
"""Ponto 6 (complemento): diferença pareada de macro-F1 (4 bases) e de F1 da classe spam (SMS)
entre cada modelo ajustado e o Qwen3.5-9B ajustado. Bootstrap pareado, 2.000 reamostragens, seed 0 (igual à Tabela 6)."""
import sys, numpy as np, pandas as pd
sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2]]
exec(open(__import__('pathlib').Path(__file__).with_name('metricas_classe.py')).read().split("rows = []")[0])

def f1_fast(t, p, classes, avg):
    ok = p != "U/E"; t, p = t[ok], p[ok]; per, sup = [], []
    for c in classes:
        tc, pc = t == c, p == c; tp = np.sum(tc & pc); s = tc.sum(); pr = pc.sum()
        prec = tp / pr if pr else 0.0; rec = tp / s if s else 0.0
        per.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0); sup.append(s)
    per, sup = np.array(per), np.array(sup)
    if avg == "macro": return per.mean()
    if avg == "spam": return per[classes.index("spam")]
    return (per * sup).sum() / sup.sum()

rows = []
REF = "Qwen3.5-9B"
for d in DATASETS:
    cl = CLASSES[d]; yt, yr = load(REF, "finetune", d)
    others = [(m, "finetune") for m in MODELS if m not in ("Qwen-7B-Chat", REF)]
    tf = SLM / "e5_baselines" / "tfidf_lr" / d / "test.jsonl"
    for m, p in others + ([("TF-IDF+LR", None)] if tf.exists() else []):
        if m == "TF-IDF+LR":
            recs = [json.loads(l) for l in open(tf)]; ym = np.array([r["pred"] for r in recs], dtype=object)
        else:
            _, ym = load(m, p, d)
        metrics = ["macro"] + (["spam"] if d == "sms_spam" else [])
        for met in metrics:
            rng = np.random.default_rng(0); n = len(yt); diffs = []
            for _ in range(2000):
                i = rng.integers(0, n, n)
                diffs.append(f1_fast(yt[i], ym[i], cl, met) - f1_fast(yt[i], yr[i], cl, met))
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            rows.append({"model": m, "dataset": d, "metric": met,
                         "diff_pp": 100 * (f1_fast(yt, ym, cl, met) - f1_fast(yt, yr, cl, met)),
                         "lo": 100 * lo, "hi": 100 * hi, "signif": bool(lo > 0 or hi < 0)})
out = pd.DataFrame(rows).round(2)
out.to_csv(OUT / "pareado_macro_spam_vs_9b.csv", index=False)
out["cel"] = out.diff_pp.map("{:+.2f}".format) + " [" + out.lo.map("{:.2f}".format) + "; " + out.hi.map("{:.2f}".format) + "]" + np.where(out.signif, " *", "")
pd.set_option("display.width", 250)
print(out.pivot_table(index="model", columns=["metric", "dataset"], values="cel", aggfunc="first").to_string())
