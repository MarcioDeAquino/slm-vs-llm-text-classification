"""Ponto 6: macro-F1 e métricas da classe spam a partir das predições individuais.
Usa a mesma regra de interpretação do artigo; F1 calculado sobre as respostas válidas (como o F1 ponderado)."""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support

BASE = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
SLM, REP = BASE / "tcc_slm", BASE / "tcc_replication" / "run_A"
DATASETS = ["sms_spam", "financial_sentiment", "Corona_NLP_new", "ecommerceDataset"]
CLASSES = {"Corona_NLP_new": ["negative", "neutral", "positive"],
           "ecommerceDataset": ["household", "books", "clothing & accessories", "electronics"],
           "sms_spam": ["normal", "spam"], "financial_sentiment": ["negative", "neutral", "positive"]}
MODELS = ["Qwen-7B-Chat", "Qwen3.5-0.8B", "Qwen3.5-2B", "Qwen3.5-4B", "gemma-4-E2B-it", "gemma-4-E4B-it", "Qwen3.5-9B"]
PROMPTS = ["basic", "few_shot", "finetune"]

REFUSAL = re.compile(r"\b(sorry|cannot|can't|can not|unable|not able|as an ai|not sure|"
                     r"not possible|impossible to|difficult to determine|no clear)\b", re.I)
def normalize(v):
    v = str(v).lower().strip().strip(" .,:;!\"'`"); return re.sub(r"\s+and\s+", " & ", v)
def json_value(resp):
    m = re.search(r"\{.*?\}", resp, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                for k in ("value", "values"):
                    if k in obj: return obj[k]
        except Exception: pass
    m = re.search(r"[\"']values?[\"']\s*:\s*[\"']([^\"']+)[\"']", resp, re.I)
    return m.group(1) if m else None
def parse_answer(resp, classes):
    resp = re.sub(r"<think>.*?</think>", "", resp or "", flags=re.S).strip()
    v = json_value(resp)
    if v is not None and normalize(v) in classes: return normalize(v), "valid"
    t = resp.lower()
    ment = [c for c in classes if re.search(r"(?<![a-z-])" + re.escape(c) + r"(?![a-z-])", t)]
    if len(ment) == 1: return ment[0], "valid"
    return None, ("U" if REFUSAL.search(resp) or len(ment) > 1 else "E")

def pred_path(m, p, d):
    if m == "Qwen-7B-Chat": return REP / p / f"{d}.jsonl"
    if p == "finetune": return SLM / ("e3_9b" if m == "Qwen3.5-9B" else "e3") / m / d / "test.jsonl"
    return SLM / ("e1_e2_9b" if m == "Qwen3.5-9B" else "e1_e2") / m / p / f"{d}.jsonl"

def load(m, p, d):
    f = pred_path(m, p, d)
    if not f.exists(): return None
    recs = {}
    for l in open(f):
        if l.strip():
            r = json.loads(l); recs[r["id"]] = r
    recs = [recs[k] for k in sorted(recs)]
    yt = np.array([r["true_label"] for r in recs], dtype=object)
    parsed = [parse_answer(r["raw_response"], CLASSES[d]) for r in recs]
    yp = np.array([a if c == "valid" else "U/E" for a, c in parsed], dtype=object)
    return yt, yp

rows = []
for m in MODELS:
    for p in PROMPTS:
        for d in DATASETS:
            r = load(m, p, d)
            if r is None: continue
            yt, yp = r; cl = CLASSES[d]; ok = yp != "U/E"
            row = {"model": m, "prompt": p, "dataset": d, "n": len(yt), "UE": float((~ok).mean()),
                   "ACC": float(np.mean(yt == yp)),
                   "F1w": f1_score(yt[ok], yp[ok], average="weighted", labels=cl, zero_division=0),
                   "F1m": f1_score(yt[ok], yp[ok], average="macro", labels=cl, zero_division=0)}
            if d == "sms_spam":
                # precisão/recall da classe spam; recall conta respostas inválidas como erro (todas as 107 mensagens spam)
                pr, rc, f, _ = precision_recall_fscore_support(yt, yp, labels=["spam"], zero_division=0)
                row.update({"spam_P": pr[0], "spam_R": rc[0], "spam_F1": f[0],
                            "spam_TP": int(np.sum((yt == "spam") & (yp == "spam"))),
                            "spam_FN": int(np.sum((yt == "spam") & (yp != "spam"))),
                            "spam_FP": int(np.sum((yt != "spam") & (yp == "spam")))})
            rows.append(row)

# Baselines (E5), se existirem
for bname, sub, d in [(b, s_, d_) for b, s_ in [("TF-IDF+LR", "tfidf_lr"), ("DistilBERT", "distilbert")] for d_ in DATASETS]:
    f = SLM / "e5_baselines" / sub / d / "test.jsonl"
    if f.exists():
        recs = [json.loads(l) for l in open(f)]
        yt = np.array([r["true_label"] for r in recs], dtype=object); yp = np.array([r["pred"] for r in recs], dtype=object)
        cl = CLASSES[d]
        row = {"model": bname, "prompt": "supervisionado", "dataset": d, "n": len(yt), "UE": 0.0,
               "ACC": float(np.mean(yt == yp)), "F1w": f1_score(yt, yp, average="weighted", labels=cl),
               "F1m": f1_score(yt, yp, average="macro", labels=cl)}
        if d == "sms_spam":
            pr, rc, f1, _ = precision_recall_fscore_support(yt, yp, labels=["spam"], zero_division=0)
            row.update({"spam_P": pr[0], "spam_R": rc[0], "spam_F1": f1[0],
                        "spam_TP": int(np.sum((yt == "spam") & (yp == "spam"))),
                        "spam_FN": int(np.sum((yt == "spam") & (yp != "spam"))),
                        "spam_FP": int(np.sum((yt != "spam") & (yp == "spam")))})
        rows.append(row)

res = pd.DataFrame(rows)
res.round(4).to_csv(OUT / "metricas_por_classe.csv", index=False)
print(len(res), "combinações")
