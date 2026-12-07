# Avaliação de Small Language Models para classificação de texto

Código e resultados do estudo **"Avaliação de Small Language Models para classificação de texto: um estudo comparativo entre diferentes famílias de modelos"**.

O estudo replica o protocolo de Wang et al. (ICDMW 2024) e o estende a cinco SLMs (Qwen3.5 0,8B/2B/4B e Gemma 4 E2B/E4B), com o Qwen3.5-9B e o Qwen-7B-Chat como referência e dois baselines não generativos (TF-IDF + regressão logística e DistilBERT). Os modelos foram avaliados em quatro bases (SMS Spam, sentimento financeiro, COVID-19 e e-commerce), nos cenários zero-shot, few-shot e fine-tuning com LoRA. Além do desempenho, o estudo mede o custo computacional de cada abordagem.

## Estrutura

```
notebooks/   experimentos, na ordem em que foram executados (Google Colab, GPU L4)
scripts/     análises e figuras complementares (rodam localmente, sobre resultados/)
resultados/  predições por exemplo (.jsonl) e tabelas de métricas e custo (.csv)
```

### Notebooks

| Notebook | Etapa do artigo | Grava em |
|---|---|---|
| `01_piloto_qwen35_gemma4.ipynb` | Estudo piloto (template de chat, raciocínio desligado, regra de interpretação, LoRA) | `tcc_slm/piloto` |
| `02_e1_e2_zero_few_shot.ipynb` | E1 (zero-shot) e E2 (few-shot) dos cinco SLMs | `tcc_slm/e1_e2` |
| `03_e3_finetuning_lora.ipynb` | E3: 20 treinos com LoRA (5 SLMs × 4 bases) | `tcc_slm/e3` |
| `04_qwen35_9b_e1_e2_e3.ipynb` | Referência: Qwen3.5-9B nos três cenários | `tcc_slm/e1_e2_9b`, `tcc_slm/e3_9b` |
| `05_e5_baselines_tfidf_distilbert.ipynb` | Baselines: TF-IDF + RL e DistilBERT | `tcc_slm/e5_baselines` |
| `06_e6_flops_custo_independente.ipynb` | Estimativa de FLOPs e custo independente do hardware | `tcc_slm/e6_flops` |
| `07_analise_resultados.ipynb` | Tabelas, IC por bootstrap, testes pareados e a maior parte das figuras | — |

Os notebooks 01 a 06 leem e gravam no Google Drive (`/content/drive/MyDrive/tcc_slm/...`). Para rodá-los, monte o Drive no Colab e, para baixar os modelos, configure o segredo `HF_TOKEN` no Colab. As bases e os prompts vêm do repositório de Wang et al. (commit `b936e48`), que os notebooks clonam.

### Scripts

Todos recebem como primeiro argumento a pasta que contém `tcc_slm/` e `tcc_replication/` (aqui, `resultados/`):

```bash
pip install -r requirements.txt
python scripts/metricas_classe.py      resultados saida   # macro-F1, F1 da classe spam etc. -> saida/metricas_por_classe.csv
python scripts/pareado_classe.py       resultados saida   # bootstrap pareado de macro-F1 e F1 spam vs. 9B
python scripts/fig_confusao_sms_2b.py  resultados saida   # Figura 6
python scripts/fig_pequeno_vs_grande.py resultados saida/fig_pequeno_vs_grande   # Figura 3
python scripts/fig_pareto_flops.py resultados/analise/metricas_por_classe.csv \
       resultados/tcc_slm/e6_flops/flops_por_base.csv saida/fig_pareto_flops   # Figura 4
python scripts/fig_pipeline.py saida/fig_pipeline.pdf     # Figura 1
```

As Figuras 2, 5, 7 e 8 são geradas no notebook `07_analise_resultados.ipynb`. O throughput em lote da Tabela 8 é medido no próprio E1 (notebooks 02 e 04), com lote de 16 nos 128 primeiros exemplos de teste.

### Resultados

```
resultados/
├── tcc_slm/
│   ├── piloto/          checagens do estudo piloto
│   ├── e1_e2/           zero-shot (basic) e few-shot dos SLMs: <modelo>/<prompt>/<base>.jsonl + resultados/custo em CSV
│   ├── e1_e2_9b/        idem, Qwen3.5-9B
│   ├── e3/              fine-tuning dos SLMs: <modelo>/<base>/test.jsonl, train_info.json, config do adaptador
│   ├── e3_9b/           idem, Qwen3.5-9B
│   ├── e5_baselines/    TF-IDF + RL e DistilBERT
│   └── e6_flops/        parâmetros, tokens e FLOPs usados no artigo
├── tcc_replication/
│   ├── run_A/           replicação com o Qwen-7B-Chat (basic, few_shot, finetune na COVID-19)
│   └── finetune_adapter/ configuração e log do treino da replicação
└── analise/             métricas por classe e testes pareados usados nas Tabelas 6 e 9
```

Cada linha de um `.jsonl` corresponde a um exemplo de teste, com a resposta do modelo e o rótulo interpretado. Isso permite recalcular qualquer métrica sem rodar a inferência de novo. Os pesos dos adaptadores LoRA não foram incluídos por causa do tamanho (de 40 a 290 MB cada).

## Ambiente

- Modelos generativos: Google Colab Pro, NVIDIA L4 (24 GB), Python 3.13, `transformers` v5, `peft`, bf16.
- Replicação do Qwen-7B-Chat: ambiente separado com `transformers` 4.37.
- Baselines: TF-IDF + RL em CPU; DistilBERT em NVIDIA T4.
- Uma execução por cenário, com seed fixa.

## Referência do estudo base

Z. Wang, Y. Pang, Y. Lin e X. Zhu, "Adaptable and reliable text classification using large language models", ICDMW 2024. doi:10.1109/ICDMW65004.2024.00015
