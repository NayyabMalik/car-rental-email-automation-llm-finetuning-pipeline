"""
stress_test.py - runs INSIDE a SageMaker job on a GPU (inference only, no training).

1. Loads the base model in 4-bit (same NF4 settings as training).
2. Attaches the LoRA adapter you trained (downloaded from S3 into the "adapter" channel).
3. For every case in cases.json, writes the email twice:
     - adapter OFF -> base Qwen
     - adapter ON  -> your fine-tuned model
4. Saves everything to /opt/ml/model/stress_results.json -> uploaded to S3.
"""
import argparse, json, os, time

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

SYSTEM_PROMPT = "You are a helpful assistant."   # must match training


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_id", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--max_new_tokens", type=int, default=450)
    p.add_argument("--adapter_dir", type=str,
                   default=os.environ.get("SM_CHANNEL_ADAPTER", "/opt/ml/input/data/adapter"))
    p.add_argument("--model_dir", type=str, default=os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
    args, _ = p.parse_known_args()

    print("Adapter files:", os.listdir(args.adapter_dir))
    print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO GPU!")

    tok = AutoTokenizer.from_pretrained(args.adapter_dir)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16),
        torch_dtype=torch.bfloat16, device_map={"": 0})
    model = PeftModel.from_pretrained(base, args.adapter_dir)   # base + your LoRA adapter
    model.eval()

    # cases.json is shipped next to this script (source_dir)
    here = os.path.dirname(os.path.abspath(__file__))
    cases = json.load(open(os.path.join(here, "cases.json")))
    print(f"Running {len(cases)} stress cases")

    def generate(user_text):
        msgs = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_text}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = tok(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=args.max_new_tokens,
                                 do_sample=False, pad_token_id=tok.pad_token_id)
        return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    results = []
    t0 = time.time()
    for c in cases:
        with model.disable_adapter():
            base_answer = generate(c["prompt"])
        tuned_answer = generate(c["prompt"])
        results.append({**c, "base_model": base_answer, "fine_tuned": tuned_answer})
        print("\n" + "=" * 80 + f"\nCASE {c['id']}: {c['description']}")
        print("----- FINE-TUNED -----\n" + tuned_answer[:700])

    os.makedirs(args.model_dir, exist_ok=True)
    with open(os.path.join(args.model_dir, "stress_results.json"), "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min. Saved stress_results.json")


if __name__ == "__main__":
    main()
