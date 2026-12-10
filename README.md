# LLM fine-tuning, quantization and deployment on AWS

End-to-end project on **AWS SageMaker**: fine-tune open LLMs with **QLoRA** to write policy-correct customer emails,
compare 6 models, study **quantization** (INT8, NF4, GPTQ, AWQ, symmetric vs asymmetric), and **deploy** the best model
as a real-time **vLLM** endpoint.

> **Note:** the company ("Starline Car Rentals") is fictional and the dataset is **synthetic**, generated in notebook 01.

## Use case
A US car-rental company sends 4 kinds of booking emails. The model receives booking facts from the company database and
writes the matching email:

| | Car available | Car not available |
|---|---|---|
| **New customer** | Welcome + confirmation + documents to bring | Apology + 2 alternatives, 24-hour hold |
| **Returning customer** | Welcome back + 10% loyalty discount | Apology + alternative + complimentary upgrade, 48-hour hold |

## Architecture
```
SageMaker Studio (JupyterLab, CPU)          S3 bucket                          GPU jobs / endpoint (ml.g5.xlarge, A10G)
01 prepare data  ───────────────────►  data/train, data/test  ───────────►  train.py        QLoRA fine-tuning
02 / 04 launch training jobs  ──────►  outputs/, outputs-multi/  ◄───────   (6 models)
03 stress test  ────────────────────►  outputs-stress/  ◄─────────────────  stress_test.py  14 unseen cases
05 quantization study  ─────────────►  outputs-quant/  ◄──────────────────  quant_eval.py   7 variants
06 deploy  ─────────────────────────►  models/ (merged)  ─────────────────►  merge_export.py → vLLM real-time endpoint
```

## Results

### Fine-tuning (QLoRA: 4-bit NF4 base + LoRA r=16, about 1% of parameters trained, 1 epoch, 1,600 examples)
| Model | 4-bit memory | Train time | Test loss after | Test score (base → tuned) | Stress score |
|---|---|---|---|---|---|
| Qwen2.5-1.5B | 1.12 GB | 7.1 min | 0.026 (from 1.29) | 0.55 → 1.00 | 0.95 |
| Llama-3.2-1B | 1.01 GB | 4.4 min | 0.029 | 0.45 → 1.00 | 0.95 |
| Qwen2.5-3B | 2.01 GB | 11.7 min | 0.026 | 0.58 → 1.00 | 0.96 |
| **Llama-3.2-3B** | 2.20 GB | 10.4 min | 0.029 | 0.53 → 1.00 | **0.99** |
| Phi-3.5-mini (3.8B) | 2.21 GB | 14.1 min | 0.021 | 0.59 → 1.00 | 0.95 |
| Qwen2.5-7B | 5.44 GB | 22.8 min | 0.025 | 0.62 → 1.00 | 0.97 |

**Finding:** every model learned the format perfectly; bigger models interpreted unseen inputs better, but **all sizes invented
facts when information was missing** (stress case B4). The fix is input/output validation (guardrails) and better data, not a bigger model.

### Quantization (Llama-3.2-3B, adapter merged)
| Variant | Size | Tokens/s | Test loss | vs BF16 |
|---|---|---|---|---|
| BF16 (baseline) | 6.43 GB | 32.7 | 0.0324 | 0% |
| INT8 (bitsandbytes) | 3.61 GB | 14.4 | 0.0332 | +2.5% |
| NF4 (bitsandbytes) | 2.20 GB | 21.0 | 0.0296 | −8.6% |
| RTN symmetric, per row* | 2.20 GB | — | 0.1739 | +436.7% |
| RTN asymmetric, group 128* | 2.25 GB | — | 0.0424 | +30.9% |
| **GPTQ, group 128*** | 2.25 GB | — | 0.0330 | **+1.9%** |
| AWQ-style, group 128* | 2.25 GB | — | 0.0391 | +20.7% |

\* Simulated 4-bit: weights rounded to exact 4-bit values (quality is real), size is the theoretical 4-bit size.
GPTQ and AWQ are **implemented from scratch** in `code_quant/quant_eval.py`.
Symmetric vs asymmetric on real tensors: equal error on centred weights; **3.6× lower error with asymmetric** on lopsided SiLU activations.

### Deployment (vLLM on a SageMaker real-time endpoint, ml.g5.xlarge)
| Metric | Result |
|---|---|
| Quality through the endpoint | test 1.00, stress 0.98 |
| One request at a time | 65.8 tokens/s (2× Hugging Face `generate`) |
| 8 concurrent requests | 457 tokens/s total |
| Estimated cost at full load | about $0.0002 per email |

## Repository layout
| Path | What it is |
|---|---|
| `01_prepare_data.ipynb` | Generates the synthetic dataset (4 patterns) and uploads it to S3 |
| `02_launch_training.ipynb` | QLoRA fine-tuning job (Qwen2.5-1.5B) and automatic scoring |
| `03_stress_test.ipynb` | 14 unseen / edge-case inputs, base vs fine-tuned |
| `04_multi_model_finetune.ipynb` | Fine-tunes and compares 5 more models |
| `05_quantization.ipynb` | Merge + 7 quantization variants + symmetric vs asymmetric demo |
| `06_deploy_endpoint.ipynb` | Merge job, vLLM endpoint, API calls, throughput test, cleanup |
| `code/train.py` | Training script (QLoRA, prompt masking, before/after evaluation, stress cases) |
| `code_eval/stress_test.py` | Inference-only stress test |
| `code_quant/quant_eval.py` | Quantizers (RTN, GPTQ, AWQ), evaluation, demo |
| `code_merge/merge_export.py` | Merges the adapter and exports the model to S3 |
| `results/` | Raw JSON results of every run |

## How to run
1. AWS account with SageMaker AI (Studio, JupyterLab on ml.t3.medium) and an S3 bucket; set `BUCKET` in the notebooks.
2. Quotas: `ml.g5.xlarge for training job usage` ≥ 1, and `ml.g5.xlarge for endpoint usage` ≥ 1 for notebook 06.
3. Give the SageMaker execution role read/write access to your bucket.
4. Run the notebooks in order. **Delete the endpoint at the end of notebook 06** (it is billed per hour).

## Tech stack
Python · PyTorch · Hugging Face Transformers, PEFT, bitsandbytes · vLLM · AWS SageMaker AI (SDK v3), S3, IAM, CloudWatch
