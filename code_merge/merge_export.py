"""
merge_export.py - Phase 5, step 1. Runs inside a short SageMaker job.

Loads the base model in BF16, attaches your LoRA adapter, merges it into the weights
(W_new = W + (alpha/r)·B·A), and uploads the merged model files UNCOMPRESSED to S3,
so a vLLM endpoint can load them directly.
"""
import argparse, json, os, time
import boto3
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_id", type=str, default="unsloth/Llama-3.2-3B-Instruct")
    p.add_argument("--bucket", type=str, required=True)
    p.add_argument("--s3_prefix", type=str, required=True)          # e.g. models/llama-3b-carrental/
    p.add_argument("--adapter_dir", type=str, default=os.environ.get("SM_CHANNEL_ADAPTER", "/opt/ml/input/data/adapter"))
    p.add_argument("--out_dir", type=str, default=os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
    args, _ = p.parse_known_args()

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.adapter_dir)
    base = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.bfloat16, device_map={"": 0})
    merged = PeftModel.from_pretrained(base, args.adapter_dir).merge_and_unload()

    local = "/tmp/merged"
    merged.save_pretrained(local, safe_serialization=True, max_shard_size="2GB")
    tok.save_pretrained(local)
    print("Merged model files:", sorted(os.listdir(local)))

    s3 = boto3.client("s3")
    total = 0
    for fname in sorted(os.listdir(local)):
        path = os.path.join(local, fname)
        s3.upload_file(path, args.bucket, args.s3_prefix + fname)
        size = os.path.getsize(path)
        total += size
        print(f"uploaded {fname} ({size / 1e6:.1f} MB)")

    info = {"model_id": args.model_id, "s3_uri": f"s3://{args.bucket}/{args.s3_prefix}",
            "total_gb": round(total / 1e9, 2), "seconds": round(time.time() - t0)}
    os.makedirs(args.out_dir, exist_ok=True)
    json.dump(info, open(os.path.join(args.out_dir, "merge_info.json"), "w"), indent=2)   # small job output
    print("=== Done:", info, "===")


if __name__ == "__main__":
    main()
