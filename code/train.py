"""
train.py - QLoRA fine-tuning script that runs INSIDE a SageMaker training job.

What happens here (big picture):
  1. Load a small instruct LLM in 4-bit NF4 quantization (the "Q" in QLoRA).
  2. Freeze all of its weights and attach small LoRA adapter matrices (the "LoRA").
  3. Train ONLY the adapters on our instruction data (car-rental emails).
  4. Measure test loss before and after training.
  5. Generate answers with the base model vs. the fine-tuned model for comparison.
  6. Save the adapter (a few MB) + results to /opt/ml/model -> SageMaker uploads it to S3.

SageMaker passes hyperparameters as command-line args (e.g. --epochs 1),
mounts S3 data channels under /opt/ml/input/data/<channel_name>/,
and uploads whatever we write into /opt/ml/model when the job finishes.
"""

import argparse
import json
import os
import time

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)


# ---------------------------------------------------------------------------
# 1. Arguments (hyperparameters come from the launch notebook)
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_id", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--epochs", type=float, default=1)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--max_len", type=int, default=768)
    p.add_argument("--n_compare_per_pattern", type=int, default=3)  # test emails generated per pattern
    p.add_argument("--max_new_tokens", type=int, default=450)
    p.add_argument("--lora_r", type=int, default=16)        # rank of the LoRA matrices
    p.add_argument("--lora_alpha", type=int, default=32)    # scaling factor (usually 2 x r)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    # SageMaker-provided paths (with safe defaults)
    p.add_argument("--train_dir", type=str,
                   default=os.environ.get("SM_CHANNEL_TRAIN", "/opt/ml/input/data/train"))
    p.add_argument("--test_dir", type=str,
                   default=os.environ.get("SM_CHANNEL_TEST", "/opt/ml/input/data/test"))
    p.add_argument("--model_dir", type=str,
                   default=os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
    # SageMaker may pass extra args we don't use; ignore them instead of crashing
    args, _unknown = p.parse_known_args()
    return args


SYSTEM_PROMPT = "You are a helpful assistant."


def main():
    args = parse_args()
    print("=== Hyperparameters ===")
    print(json.dumps(vars(args), indent=2))
    print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO GPU!")

    # -----------------------------------------------------------------------
    # 2. Tokenizer
    # -----------------------------------------------------------------------
    tok = AutoTokenizer.from_pretrained(args.model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # -----------------------------------------------------------------------
    # 3. Load the model in 4-bit  <-- QUANTIZATION
    #    - load_in_4bit: weights stored in 4 bits instead of 16
    #    - nf4 ("NormalFloat4"): 16 quantization levels spaced for normally
    #      distributed weights (better than plain uniform int4 for LLM weights)
    #    - double_quant: the per-block scale factors are themselves quantized
    #      (saves ~0.4 bits/param more)
    #    - compute_dtype bf16: weights are de-quantized to bf16 on the fly for matmuls
    #    NF4 is a symmetric-style, block-wise (group size 64) scheme: each block of
    #    64 weights shares one absmax scale, with no zero-point.
    # -----------------------------------------------------------------------
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        quantization_config=bnb_config,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
    )
    footprint_gb = model.get_memory_footprint() / 1e9
    print(f"=== 4-bit model memory footprint: {footprint_gb:.2f} GB ===")

    # Prepares the quantized model for training (casts norms to fp32,
    # enables input grads for gradient checkpointing)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    # -----------------------------------------------------------------------
    # 4. Attach LoRA adapters  <-- PARAMETER-EFFICIENT FINE-TUNING
    #    For each targeted weight W (d x k), LoRA learns W + (alpha/r) * B @ A,
    #    where A is (r x k) and B is (d x r). Only A and B are trained.
    # -----------------------------------------------------------------------
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        # "all-linear" = every Linear layer except the output head. Works for any
        # architecture (Qwen/Llama use q_proj, k_proj...; Phi-3 uses fused qkv_proj, gate_up_proj)
        target_modules="all-linear",
    )
    model = get_peft_model(model, lora_config)
    print("=== Trainable parameters ===")
    model.print_trainable_parameters()

    # -----------------------------------------------------------------------
    # 5. Data: build chat-formatted examples and mask the prompt in the labels
    #    (label -100 = "ignore in loss"), so the model only learns to produce
    #    the RESPONSE, not to repeat the question.
    # -----------------------------------------------------------------------
    data = load_dataset("json", data_files={
        "train": os.path.join(args.train_dir, "train.jsonl"),
        "test": os.path.join(args.test_dir, "test.jsonl"),
    })
    print(data)

    def build_prompt(user_text):
        msgs = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_text}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def tokenize(example):
        prompt = build_prompt(example["prompt"])
        full = prompt + example["response"] + tok.eos_token
        prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        full_ids = tok(full, add_special_tokens=False,
                       truncation=True, max_length=args.max_len)["input_ids"]
        labels = ([-100] * len(prompt_ids) + full_ids[len(prompt_ids):])[:len(full_ids)]
        return {"input_ids": full_ids,
                "attention_mask": [1] * len(full_ids),
                "labels": labels}

    tokenized = data.map(tokenize, remove_columns=data["train"].column_names)

    def collate(batch):
        max_len = max(len(x["input_ids"]) for x in batch)
        def pad(seq, value):
            return seq + [value] * (max_len - len(seq))
        return {
            "input_ids": torch.tensor([pad(x["input_ids"], tok.pad_token_id) for x in batch]),
            "attention_mask": torch.tensor([pad(x["attention_mask"], 0) for x in batch]),
            "labels": torch.tensor([pad(x["labels"], -100) for x in batch]),
        }

    # -----------------------------------------------------------------------
    # 6. Training
    # -----------------------------------------------------------------------
    training_args = TrainingArguments(
        output_dir="/tmp/checkpoints",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,   # effective batch = 4 x 4 = 16
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=10,
        bf16=True,                                     # A10G (Ampere) supports bf16
        optim="paged_adamw_8bit",                      # 8-bit optimizer states save memory
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        save_strategy="no",
        eval_strategy="no",
        report_to="none",
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["test"],
        data_collator=collate,
    )

    print("=== Test loss BEFORE fine-tuning ===")
    before = trainer.evaluate()
    print(before)

    t0 = time.time()
    trainer.train()
    train_minutes = (time.time() - t0) / 60
    print(f"=== Training took {train_minutes:.1f} minutes ===")

    print("=== Test loss AFTER fine-tuning ===")
    after = trainer.evaluate()
    print(after)

    # -----------------------------------------------------------------------
    # 7. Compare answers: base model (adapter OFF) vs fine-tuned (adapter ON)
    # -----------------------------------------------------------------------
    model.eval()
    model.config.use_cache = True
    # Pick a few test examples per pattern (or the first few if there is no "pattern" field)
    test_rows = list(data["test"])
    if "pattern" in data["test"].column_names:
        chosen, counts = [], {}
        for ex in test_rows:
            c = counts.get(ex["pattern"], 0)
            if c < args.n_compare_per_pattern:
                chosen.append(ex)
                counts[ex["pattern"]] = c + 1
        raw_test = chosen
    else:
        raw_test = test_rows[:5]

    def generate(user_text):
        inputs = tok(build_prompt(user_text), return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    comparisons = []
    for ex in raw_test:
        with model.disable_adapter():
            base_answer = generate(ex["prompt"])
        tuned_answer = generate(ex["prompt"])
        comparisons.append({
            "pattern": ex.get("pattern"),
            "facts": ex.get("facts"),
            "prompt": ex["prompt"],
            "reference": ex["response"],
            "base_model": base_answer,
            "fine_tuned": tuned_answer,
        })
        print("\n----- PROMPT -----\n", ex["prompt"][:500])
        print("----- BASE -----\n", base_answer[:500])
        print("----- FINE-TUNED -----\n", tuned_answer[:500])

    # -----------------------------------------------------------------------
    # 7b. Optional stress test: if cases.json was shipped next to this script,
    #     write every unseen case with the adapter OFF and ON.
    # -----------------------------------------------------------------------
    os.makedirs(args.model_dir, exist_ok=True)
    cases_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cases.json")
    if os.path.exists(cases_path):
        cases = json.load(open(cases_path))
        print(f"=== Stress test: {len(cases)} unseen cases ===")
        stress = []
        for c in cases:
            with model.disable_adapter():
                base_answer = generate(c["prompt"])
            tuned_answer = generate(c["prompt"])
            stress.append({**c, "base_model": base_answer, "fine_tuned": tuned_answer})
            print(f"\n--- {c['id']} (fine-tuned) ---\n{tuned_answer[:400]}")
        with open(os.path.join(args.model_dir, "stress_results.json"), "w") as f:
            json.dump(stress, f, indent=2, ensure_ascii=False)

    # -----------------------------------------------------------------------
    # 8. Save adapter + tokenizer + results  -> uploaded to S3 as model.tar.gz
    # -----------------------------------------------------------------------
    model.save_pretrained(args.model_dir)       # saves ONLY the LoRA adapter (small)
    tok.save_pretrained(args.model_dir)
    results = {
        "hyperparameters": {k: v for k, v in vars(args).items() if not k.endswith("_dir")},
        "model_memory_footprint_gb_4bit": round(footprint_gb, 2),
        "test_loss_before": before.get("eval_loss"),
        "test_loss_after": after.get("eval_loss"),
        "train_minutes": round(train_minutes, 1),
        "comparisons": comparisons,
    }
    with open(os.path.join(args.model_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("=== Saved adapter and results.json to", args.model_dir, "===")


if __name__ == "__main__":
    main()
