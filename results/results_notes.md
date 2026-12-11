# Phase 4 – Quantization results: Llama 3.2 3B (fine-tuned car-rental adapter, merged)

Run date: Dec 8, 2026 · Job: quant-llama-3b · S3: s3://llm-finetune-2026/outputs-quant/llama-3b/
Local copy in SageMaker Studio: quant_runs/llama-3b/quant_results.json

## Comparison table

| Variant | Kind | Size (GB) | GPU mem (GB) | Tokens/s | Test loss | Test score | Stress score | Quant time (s) | Loss vs BF16 |
|---|---|---|---|---|---|---|---|---|---|
| bf16 | real | 6.43 | 6.43 | 32.7 | 0.0324 | 0.99 | 0.98 | 5.2 | 0.0% |
| int8 | real | 3.61 | 3.62 | 14.4 | 0.0332 | 0.99 | 0.96 | 5.1 | +2.5% |
| nf4 | real | 2.20 | 2.26 | 21.0 | 0.0296 | 1.00 | 0.99 | 4.3 | −8.6% |
| rtn_sym_ch | simulated | 2.20 | 6.43 | 32.9 | 0.1739 | 1.00 | 0.99 | 1.8 | +436.7% |
| rtn_asym_g128 | simulated | 2.25 | 6.43 | 32.9 | 0.0424 | 1.00 | 0.96 | 3.3 | +30.9% |
| gptq_g128 | simulated | 2.25 | 6.43 | 33.9 | 0.0330 | 0.99 | 0.99 | 244.4 | +1.9% |
| awq_g128 | simulated | 2.25 | 6.43 | 33.6 | 0.0391 | 0.99 | 0.96 | 84.3 | +20.7% |

Simulated = weights rounded to exact 4-bit values but stored in BF16 (quality is real; memory/speed are not; size is the theoretical 4-bit size).

## Symmetric vs asymmetric demo (real tensors, layer 0)

Tensor statistics:

| Tensor | Min | Max | Mean | Share negative |
|---|---|---|---|---|
| weight: q_proj | −0.9805 | 1.0156 | 0.00001 | 0.500 |
| activation: SiLU output | −0.2793 | 4.4375 | −0.01366 | 0.626 |
| activation: input to down_proj | −12.4375 | 1.5156 | 0.00003 | 0.501 |

Relative error (lower is better):

| Method | Weight q_proj | SiLU output | down_proj input |
|---|---|---|---|
| INT8 symmetric (per-tensor) | 4.47e-03 | 2.11e-02 | 3.37e-01 |
| INT8 asymmetric (per-tensor) | 4.29e-03 | 5.91e-03 | 2.42e-01 |
| INT4 symmetric (per-tensor) | 6.78e-01 | 9.40e-01 | 7.38e-01 |
| INT4 asymmetric (per-tensor) | 6.30e-01 | 7.96e-01 | 6.50e-01 |
| INT4 symmetric (per-row) | 4.29e-02 | 2.32e-01 | 2.80e-01 |
| INT4 asymmetric (groups of 128) | 1.30e-02 | 1.53e-02 | 1.93e-02 |

## Output observations

- A3 (30-day rental, $2,970.00): every variant produced the correct email; only wording varied (rtn_sym_ch, awq_g128).
- Failed test-email checks: one returning_unavailable booking (SL-707359, Robert) failed `right_pattern` in bf16, int8, gptq_g128 and awq_g128.
  It also fails in BF16, so this one isn't caused by quantization. To check later: why the "complimentary upgrade" wording was missing.

## Open points to discuss
- Why NF4's test loss is lower than BF16's (−8.6%)
- INT8 and NF4 are slower than BF16 (14.4 and 21.0 vs 32.7 tokens/s)
- Why GPTQ ≈ BF16 (+1.9%) while plain asymmetric rounding is +30.9% and AWQ +20.7%
- Why symmetric per-row is so much worse (+437%) yet the emails still look fine
- The SiLU tensor is 63% negative (small negatives) — what that means for the symmetric/asymmetric demo

---

# Phase 5 – Deployment results: Llama 3.2 3B (merged, BF16) on a vLLM endpoint

Date: Dec 9, 2026 · Endpoint: carrental-ep-1209-0710 · ml.g5.xlarge (A10G) · vLLM 0.23.0 container
Merged model: s3://llm-finetune-2026/models/llama-3b-carrental/ (6.44 GB, uncompressed)

| Metric | Result | Comparison |
|---|---|---|
| Endpoint startup | 13 min | — |
| Test score (12 emails) | 1.00 | notebook 04: 1.00 |
| Stress score (14 cases) | 0.98 | notebook 04: 0.99 |
| One request at a time | 65.8 tokens/s (211 tokens in 3.2 s) | HF generate (Phase 4): 32.7 tokens/s |
| 16 requests, 8 in parallel | 457.3 tokens/s total, 3.7 s per request | ~7x the single-request throughput |

Rough cost at full load: 457 tokens/s ≈ 1.6M tokens/hour ≈ 7,500 emails/hour (~220 tokens each) for ~$1.41/hour → about $0.0002 per email.

---

# Phase 6 – Bedrock (prompt-only, few-shot) vs fine-tuned Llama 3B

Date: Dec 11, 2026 · Converse API, temperature 0, system prompt with company rules + 4 example emails
Skipped: Claude Haiku 4.5 (Anthropic use-case form not yet submitted), Llama 3.3 70B (marked legacy, access denied)

| Model | Test score | Stress score | Avg input tokens | Avg output tokens | Sec/email | $/email |
|---|---|---|---|---|---|---|
| nova-micro | 0.97 | 0.92 | 2,428 | 248 | 0.8 | 0.00012 |
| nova-lite | 1.00 | 0.95 | 2,428 | 246 | 1.3 | 0.00020 |
| nova-pro | 1.00 | 0.94 | 2,428 | 232 | 1.6 | 0.00269 |
| fine-tuned llama-3b (endpoint) | 1.00 | 0.99 | ~180 | ~230 | 3.2 | $33.84/day ÷ volume |

Cost per email vs volume: endpoint $0.338 (100/day), $0.034 (1k/day), $0.0034 (10k/day), $0.00034 (100k/day).
Break-even vs nova-lite ≈ 169k emails/day (close to one endpoint's ~180k/day capacity); vs nova-micro ≈ 282k/day (above capacity).

Stress-case reading:
- B4 (no alternatives given): nova-lite and nova-pro followed the "don't guess" rule (team member will follow up); nova-micro invented two cars and prices, as the fine-tuned model did.
- C1 (customer_type = vip): none used the follow-up rule; nova-micro invented VIP perks ("dedicated concierge").
- C3 (returning with 0 rentals): nova-pro replied "a team member will follow up" (correct per the rule, but scored lower by the string checks); nova-micro wrote a contradictory welcome.

Guardrail (contextual grounding, threshold 0.7) on fine-tuned Llama 3B emails:
| Case | Action | Grounding | Relevance |
|---|---|---|---|
| A1 unseen city | NONE | 0.88 | 0.95 |
| A3 30-day rental | NONE | 0.91 | 0.80 |
| B4 invented alternatives | GUARDRAIL_INTERVENED | 0.01 | 0.80 |
| C1 VIP treated as first-time | NONE | 0.89 | 0.84 |
PII mask: "card 4111 1111 1111 1111" → "card {CREDIT_DEBIT_CARD_NUMBER}".

---

# Bedrock Custom Model Import – fine-tuned Llama 3.2 3B (merged, BF16)

Date: Dec 11, 2026 · Imported from s3://llm-finetune-2026/models/llama-3b-carrental/ · us-east-1
| Metric | Result | Comparison |
|---|---|---|
| Import time | 12 min | — |
| Size billed | 1 Custom Model Unit per copy (version v1.0) | — |
| First call (cold start) | 138 s (1 ModelNotReadyException retry) | — |
| Warm call | 1.6 s for 208 tokens (~134 tokens/s) | vLLM SageMaker endpoint: 65.8 tokens/s per request |
| Test score (12 emails) | 1.00 | SageMaker endpoint: 1.00 |
| Stress score (14 cases) | 0.98 | SageMaker endpoint: 0.98 |
| 26 emails, one at a time | 0.7 min wall time | — |
Quality unchanged despite Bedrock's Llama 3 rope_scaling override. Billing: copies × CMUs × price per CMU-minute, in 5-minute windows; nothing billed when idle. Imported model deleted after the test.
Pricing (US East, CMU v1.0): $0.05718 per CMU-minute (billed in 5-minute windows) + $1.95 per CMU per month storage while imported.
With 1 CMU: $0.286 per 5-minute window, $3.43 per warm hour, $82.34 for a full 24 h day (vs $33.84/day for the SageMaker endpoint).
Break-even vs the 24/7 endpoint: about 9.9 active hours per day.
