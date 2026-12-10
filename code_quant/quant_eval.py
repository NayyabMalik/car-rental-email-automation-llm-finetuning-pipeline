"""
quant_eval.py - Phase 4: quantization deep-dive. Runs INSIDE a SageMaker job on one GPU.

1. MERGE   : base model (BF16) + your LoRA adapter  ->  one normal BF16 model  (W_new = W + (alpha/r)·B·A)
2. QUANTIZE: the merged model in 7 ways
     real (bitsandbytes kernels, real memory + speed):
       bf16            no quantization (baseline)
       int8            LLM.int8: symmetric absmax per row, outlier columns kept in 16-bit
       nf4             4-bit NormalFloat, symmetric absmax per block of 64
     simulated 4-bit (weights are rounded to 4-bit values and stored back in BF16;
     quality is exact, but memory/speed are NOT reduced: fast INT4 kernels come with vLLM later):
       rtn_sym_ch      round-to-nearest, SYMMETRIC, one scale per output channel (row)
       rtn_asym_g128   round-to-nearest, ASYMMETRIC (scale + zero-point), groups of 128 weights
       gptq_g128       GPTQ: like rtn_asym_g128, but rounding errors are compensated column by column
                       using calibration data (the inverse Hessian of the layer inputs)
       awq_g128        AWQ-style: scale up "important" input channels (large activations) before
                       rounding, chosen by a small search on calibration data, then rtn_asym_g128
3. MEASURE : size, GPU memory, tokens/sec, test loss, 12 test emails + 14 stress emails per variant
4. DEMO    : symmetric vs asymmetric error on a real weight matrix and a real activation tensor
"""
import argparse, json, os, time, gc
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

SYSTEM_PROMPT = "You are a helpful assistant."   # must match training
MERGED = "/tmp/merged"
GROUP = 128


# ----------------------------------------------------------------------------------------------
# Quantizers (each returns DE-quantized weights: the values the model will actually compute with)
# ----------------------------------------------------------------------------------------------
def asym_params(x, bits=4):
    """ASYMMETRIC: map [min, max] of each row onto 0..15 -> needs a scale AND a zero-point."""
    qmax = 2 ** bits - 1
    xmin = torch.clamp(x.min(dim=1).values, max=0)
    xmax = torch.clamp(x.max(dim=1).values, min=0)
    scale = (xmax - xmin) / qmax
    scale[scale == 0] = 1
    zero = torch.round(-xmin / scale)
    return scale, zero


def asym_q(x, scale, zero, bits=4):
    qmax = 2 ** bits - 1
    if x.dim() == 2:
        scale, zero = scale[:, None], zero[:, None]
    q = torch.clamp(torch.round(x / scale) + zero, 0, qmax)
    return scale * (q - zero)


def rtn_asym_group(W, g=GROUP, bits=4):
    Q = torch.empty_like(W)
    for c in range(0, W.shape[1], g):
        blk = W[:, c:c + g]
        s, z = asym_params(blk, bits)
        Q[:, c:c + g] = asym_q(blk, s, z, bits)
    return Q


def rtn_sym_channel(W, bits=4):
    """SYMMETRIC: range [-max|w|, +max|w|] per row -> scale only, zero is always 0."""
    qmax = 2 ** (bits - 1) - 1                              # 7 for 4-bit
    scale = W.abs().amax(dim=1, keepdim=True) / qmax
    scale[scale == 0] = 1
    return torch.clamp(torch.round(W / scale), -qmax - 1, qmax) * scale


def gptq_quant(W, H, g=GROUP, bits=4, damp=0.01):
    """GPTQ (Frantar et al. 2022). Quantize one column at a time; spread each column's rounding
    error onto the not-yet-quantized columns, weighted by the inverse Hessian H^-1 = (2 X^T X)^-1,
    so the layer's OUTPUT changes as little as possible."""
    W = W.clone().float()
    H = H.clone()
    cols = W.shape[1]
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    H += damp * torch.mean(torch.diag(H)) * torch.eye(cols, device=W.device)
    Hinv = torch.linalg.cholesky(H)
    Hinv = torch.cholesky_inverse(Hinv)
    Hinv = torch.linalg.cholesky(Hinv, upper=True)
    Q = torch.zeros_like(W)
    block = g                                               # block == group size keeps groups aligned
    for i1 in range(0, cols, block):
        i2 = min(i1 + block, cols)
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        scale, zero = asym_params(W1, bits)                 # group params from the (updated) group
        for i in range(i2 - i1):
            w = W1[:, i]
            d = Hinv1[i, i]
            q = asym_q(w, scale, zero, bits)
            Q1[:, i] = q
            err = (w - q) / d
            W1[:, i:] -= err.unsqueeze(1) @ Hinv1[i, i:].unsqueeze(0)
            Err1[:, i] = err
        Q[:, i1:i2] = Q1
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    return Q


def awq_quant(W, act_mean, X, g=GROUP, bits=4):
    """AWQ-style: multiply input channel j of W by s_j = act_mean_j^alpha before rounding (so
    channels that see large activations get finer rounding), divide back afterwards. alpha is
    picked from 0..1 to minimise the layer's output error on calibration inputs X."""
    best, best_err, best_a = None, float("inf"), 0.0
    ref = X @ W.T
    for a in [i / 10 for i in range(11)]:
        s = act_mean.clamp(min=1e-4) ** a
        s = s / torch.sqrt(s.max() * s.min())
        Wq = rtn_asym_group(W * s, g, bits) / s
        err = ((X @ Wq.T - ref) ** 2).mean().item()
        if err < best_err:
            best, best_err, best_a = Wq, err, a
    return best, best_a


# ----------------------------------------------------------------------------------------------
# Calibration: collect layer inputs, one decoder layer at a time (sequential, like real GPTQ/AWQ:
# layer i sees the outputs of the ALREADY-quantized layers 0..i-1)
# ----------------------------------------------------------------------------------------------
class _Stop(Exception):
    pass


def calibrate_and_quantize(model, calib_ids, method):
    layers = model.model.layers
    info = {}
    for li, layer in enumerate(layers):
        linears = {n: m for n, m in layer.named_modules() if isinstance(m, nn.Linear)}
        stats = {n: {"H": None, "n": 0, "act": None, "X": []} for n in linears}

        def make_hook(name):
            def hook(mod, inp, out):
                x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
                st = stats[name]
                if method == "gptq":
                    m = x.shape[0]
                    if st["H"] is None:
                        st["H"] = torch.zeros(x.shape[1], x.shape[1], device=x.device)
                    st["H"] *= st["n"] / (st["n"] + m)
                    st["n"] += m
                    xs = x * (2 / st["n"]) ** 0.5
                    st["H"] += xs.T @ xs
                else:  # awq
                    a = x.abs().sum(0)
                    st["act"] = a if st["act"] is None else st["act"] + a
                    st["n"] += x.shape[0]
                    if sum(t.shape[0] for t in st["X"]) < 512:
                        st["X"].append(x[: 512])
            return hook

        def stop_hook(mod, inp, out):
            raise _Stop()

        handles = [m.register_forward_hook(make_hook(n)) for n, m in linears.items()]
        handles.append(layer.register_forward_hook(stop_hook))   # no need to run layers after li
        with torch.no_grad():
            for ids in calib_ids:
                try:
                    model(ids)
                except _Stop:
                    pass
        for h in handles:
            h.remove()

        with torch.no_grad():
            for n, m in linears.items():
                W = m.weight.data.float()
                st = stats[n]
                if method == "gptq":
                    Q = gptq_quant(W, st["H"])
                else:
                    X = torch.cat(st["X"])[:512]
                    Q, a = awq_quant(W, st["act"] / st["n"], X)
                    info[f"layer{li}.{n}.alpha"] = a
                m.weight.data = Q.to(m.weight.dtype)
        del stats
        torch.cuda.empty_cache()
    return info


def apply_rtn(model, fn):
    with torch.no_grad():
        for layer in model.model.layers:
            for m in layer.modules():
                if isinstance(m, nn.Linear):
                    m.weight.data = fn(m.weight.data.float()).to(m.weight.dtype)


def param_split(model):
    """Count weights inside decoder Linear layers (the ones we quantize) vs everything else."""
    lin = sum(m.weight.numel() for layer in model.model.layers
              for m in layer.modules() if isinstance(m, nn.Linear))
    total = sum(p.numel() for p in model.parameters())
    return lin, total - lin


def theoretical_gb(lin, other, kind):
    if kind == "rtn_sym_ch":          # 4-bit + one fp16 scale per row (tiny)
        return (lin * 0.5 + other * 2) / 1e9
    # group-128 asymmetric: 4-bit weights + per group an fp16 scale (2 B) + 4-bit zero (0.5 B)
    return (lin * 0.5 + lin / GROUP * 2.5 + other * 2) / 1e9


# ----------------------------------------------------------------------------------------------
# Evaluation helpers
# ----------------------------------------------------------------------------------------------
def build_prompt(tok, user_text):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_text}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def tokenize_row(tok, row, max_len=768):
    prompt = build_prompt(tok, row["prompt"])
    full = prompt + row["response"] + tok.eos_token
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tok(full, add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]
    labels = ([-100] * len(p_ids) + f_ids[len(p_ids):])[:len(f_ids)]
    return f_ids, labels


def eval_loss(model, tok, rows, bs=4):
    """Average cross-entropy over email tokens (prompt masked), same idea as trainer.evaluate()."""
    total, count = 0.0, 0
    model.eval()
    for i in range(0, len(rows), bs):
        batch = [tokenize_row(tok, r) for r in rows[i:i + bs]]
        L = max(len(x[0]) for x in batch)
        ids = torch.tensor([x[0] + [tok.pad_token_id] * (L - len(x[0])) for x in batch], device="cuda")
        att = torch.tensor([[1] * len(x[0]) + [0] * (L - len(x[0])) for x in batch], device="cuda")
        lab = torch.tensor([x[1] + [-100] * (L - len(x[1])) for x in batch], device="cuda")
        with torch.no_grad():
            logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
        tgt = lab[:, 1:]
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1),
                                                 ignore_index=-100, reduction="sum")
        total += loss.item()
        count += (tgt != -100).sum().item()
        del logits
    return total / count


def generate(model, tok, user_text, max_new_tokens):
    inputs = tok(build_prompt(tok, user_text), return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id)
    new = out[0][inputs["input_ids"].shape[1]:]
    return tok.decode(new, skip_special_tokens=True), len(new)


def load_merged(kind):
    if kind == "int8":
        q = BitsAndBytesConfig(load_in_8bit=True)
        return AutoModelForCausalLM.from_pretrained(MERGED, quantization_config=q, device_map={"": 0})
    if kind == "nf4":
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
        return AutoModelForCausalLM.from_pretrained(MERGED, quantization_config=q, device_map={"": 0})
    return AutoModelForCausalLM.from_pretrained(MERGED, torch_dtype=torch.bfloat16, device_map={"": 0})


# ----------------------------------------------------------------------------------------------
# Symmetric vs asymmetric demo on REAL tensors from the merged model
# ----------------------------------------------------------------------------------------------
def sym_asym_demo(model, calib_ids):
    layer = model.model.layers[0]
    captured = {}

    # NOTE: a forward hook that RETURNS something replaces the layer's output, so these
    # hooks only store a copy and return None.
    def grab_input(mod, inp, out):
        captured["down_in"] = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()

    def grab_output(mod, inp, out):             # SiLU output: almost never below -0.28 -> lopsided
        captured["silu"] = out.detach().reshape(-1, out.shape[-1]).float()

    hs = [layer.mlp.down_proj.register_forward_hook(grab_input),
          layer.mlp.act_fn.register_forward_hook(grab_output)]
    with torch.no_grad():
        model(calib_ids[0])
    for h in hs:
        h.remove()
    tensors = {"weight: layer0 q_proj (centred on 0)": layer.self_attn.q_proj.weight.data.float(),
               "activation: layer0 SiLU output (lopsided)": captured["silu"],
               "activation: layer0 input to down_proj": captured["down_in"]}

    def rel_err(x, xq):
        return ((x - xq) ** 2).mean().item() / (x ** 2).mean().item()

    def tensor_sym(x, bits):
        qmax = 2 ** (bits - 1) - 1
        s = x.abs().max() / qmax
        return torch.clamp(torch.round(x / s), -qmax - 1, qmax) * s

    def tensor_asym(x, bits):
        qmax = 2 ** bits - 1
        lo, hi = min(x.min().item(), 0.0), max(x.max().item(), 0.0)
        s = (hi - lo) / qmax
        z = round(-lo / s)
        return (torch.clamp(torch.round(x / s) + z, 0, qmax) - z) * s

    out = {}
    for name, x in tensors.items():
        out[name] = {
            "min": round(x.min().item(), 4), "max": round(x.max().item(), 4),
            "mean": round(x.mean().item(), 5),
            "share_negative": round((x < 0).float().mean().item(), 3),
            "INT8 symmetric (per-tensor)": rel_err(x, tensor_sym(x, 8)),
            "INT8 asymmetric (per-tensor)": rel_err(x, tensor_asym(x, 8)),
            "INT4 symmetric (per-tensor)": rel_err(x, tensor_sym(x, 4)),
            "INT4 asymmetric (per-tensor)": rel_err(x, tensor_asym(x, 4)),
            "INT4 symmetric (per-row)": rel_err(x, rtn_sym_channel(x)),
            "INT4 asymmetric (groups of 128)": rel_err(x, rtn_asym_group(x)),
        }
    return out


# ----------------------------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_id", type=str, default="unsloth/Llama-3.2-3B-Instruct")
    p.add_argument("--variants", type=str,
                   default="bf16,int8,nf4,rtn_sym_ch,rtn_asym_g128,gptq_g128,awq_g128")
    p.add_argument("--n_calib", type=int, default=64)
    p.add_argument("--n_compare_per_pattern", type=int, default=3)
    p.add_argument("--max_new_tokens", type=int, default=450)
    p.add_argument("--adapter_dir", type=str, default=os.environ.get("SM_CHANNEL_ADAPTER", "/opt/ml/input/data/adapter"))
    p.add_argument("--train_dir", type=str, default=os.environ.get("SM_CHANNEL_TRAIN", "/opt/ml/input/data/train"))
    p.add_argument("--test_dir", type=str, default=os.environ.get("SM_CHANNEL_TEST", "/opt/ml/input/data/test"))
    p.add_argument("--out_dir", type=str, default=os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
    args, _ = p.parse_known_args()
    os.makedirs(args.out_dir, exist_ok=True)
    print("GPU:", torch.cuda.get_device_name(0))

    tok = AutoTokenizer.from_pretrained(args.adapter_dir)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # ---- 1. MERGE the adapter into the BF16 base model ----
    t0 = time.time()
    base = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.bfloat16, device_map={"": 0})
    merged = PeftModel.from_pretrained(base, args.adapter_dir).merge_and_unload()
    merged.save_pretrained(MERGED, safe_serialization=True)
    tok.save_pretrained(MERGED)
    del base, merged
    gc.collect(); torch.cuda.empty_cache()
    print(f"=== Merged adapter into BF16 model in {time.time() - t0:.0f}s ===")

    # ---- data ----
    def read_jsonl(path):
        return [json.loads(l) for l in open(path)]
    train_rows = read_jsonl(os.path.join(args.train_dir, "train.jsonl"))
    test_rows = read_jsonl(os.path.join(args.test_dir, "test.jsonl"))
    cases = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cases.json")))
    chosen, counts = [], {}
    for ex in test_rows:
        if counts.get(ex["pattern"], 0) < args.n_compare_per_pattern:
            chosen.append(ex); counts[ex["pattern"]] = counts.get(ex["pattern"], 0) + 1
    calib_ids = []
    for r in train_rows[:args.n_calib]:
        ids, _ = tokenize_row(tok, r)
        calib_ids.append(torch.tensor([ids], device="cuda"))

    results = {"model_id": args.model_id, "variants": [], "demo": None}
    out_path = os.path.join(args.out_dir, "quant_results.json")

    for kind in args.variants.split(","):
        print(f"\n################ VARIANT: {kind} ################")
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        t_q = time.time()
        model = load_merged(kind)
        model.eval()
        lin, other = param_split(model) if kind in ("bf16",) or kind.startswith(("rtn", "gptq", "awq")) else (None, None)
        extra = {}
        if kind == "bf16" and results["demo"] is None:
            results["demo"] = sym_asym_demo(model, calib_ids)
            print("Symmetric vs asymmetric demo:", json.dumps(results["demo"], indent=1))
        if kind == "rtn_sym_ch":
            apply_rtn(model, rtn_sym_channel)
        elif kind == "rtn_asym_g128":
            apply_rtn(model, rtn_asym_group)
        elif kind == "gptq_g128":
            calibrate_and_quantize(model, calib_ids, "gptq")
        elif kind == "awq_g128":
            alphas = calibrate_and_quantize(model, calib_ids, "awq")
            vals = list(alphas.values())
            extra["awq_mean_alpha"] = round(sum(vals) / len(vals), 3)
        quant_seconds = time.time() - t_q

        real = kind in ("bf16", "int8", "nf4")
        size_gb = model.get_memory_footprint() / 1e9 if real else theoretical_gb(lin, other, kind)
        gpu_gb = torch.cuda.memory_allocated() / 1e9

        loss = eval_loss(model, tok, test_rows)
        print(f"test loss: {loss:.4f}")

        tests, stress, n_tok, t_gen = [], [], 0, 0.0
        for ex in chosen:
            t1 = time.time(); text, n = generate(model, tok, ex["prompt"], args.max_new_tokens)
            t_gen += time.time() - t1; n_tok += n
            tests.append({"pattern": ex["pattern"], "facts": ex["facts"], "output": text})
        for c in cases:
            t1 = time.time(); text, n = generate(model, tok, c["prompt"], args.max_new_tokens)
            t_gen += time.time() - t1; n_tok += n
            stress.append({**c, "output": text})
        print(f"generated {n_tok} tokens in {t_gen:.0f}s -> {n_tok / t_gen:.1f} tok/s")

        results["variants"].append({
            "name": kind, "kind": "real" if real else "simulated",
            "size_gb": round(size_gb, 2), "gpu_memory_gb": round(gpu_gb, 2),
            "quant_seconds": round(quant_seconds, 1), "test_loss": round(loss, 4),
            "tokens_per_sec": round(n_tok / t_gen, 1), **extra,
            "test_outputs": tests, "stress_outputs": stress,
        })
        with open(out_path, "w") as f:                       # save after every variant
            json.dump(results, f, indent=2, ensure_ascii=False)
        del model
        gc.collect(); torch.cuda.empty_cache()

    print("\n=== Done. Saved", out_path, "===")


if __name__ == "__main__":
    main()
