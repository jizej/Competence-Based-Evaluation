"""Direct-generation eval (transformers+peft, no vLLM).

Mirrors the output format of scripts/eval_openai_compat.py so analyze.py
works on the resulting files. Use this when you want to sanity-check a
freshly trained LoRA adapter without standing up a serving stack.

Usage:
    uv run python scripts/eval_direct.py \\
        --base-model Qwen/Qwen3.5-9B \\
        --adapter ./experiments/finetune_qwen3.5-9b_lora \\
        --display-name qwen3.5-9b-lora \\
        --org-dataset ./data/datasets/original_questions_pos_minN4_maxN2048_shufnames.jsonl \\
        --eqv-dataset ./data/datasets/equivalent_questions_pos_minN4_maxN2048_shufnames.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from invariance_bench.eval_utils import (
    load_dataset as load_eval_dataset,
    make_output_paths,
    parse_dataset_settings,
    score_and_write_results,
)


def _parse_dataset_path_or_default(path: str, fallback_settings):
    """Try to extract base/min/max from filename; if unparseable, use fallback."""
    try:
        return parse_dataset_settings(path)
    except Exception:
        return fallback_settings


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-model", default="Qwen/Qwen3.5-9B")
    p.add_argument("--adapter", default=None, help="Path to LoRA adapter dir; omit for base-only eval")
    p.add_argument("--display-name", required=True, help="Folder name suffix in experiments/eval_<name>/")
    p.add_argument("--org-dataset", required=True)
    p.add_argument("--eqv-dataset", required=True)
    p.add_argument("--system-prompt", default="You are a helpful assistant. Answer logical reasoning questions concisely.")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-new-tokens", type=int, default=20)
    p.add_argument("--max-input-len", type=int, default=4096)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    print(f"[eval] base={args.base_model} adapter={args.adapter} batch={args.batch_size}")

    print("[eval] loading tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    print("[eval] loading model (bf16)")
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=True,
        attn_implementation="sdpa",
    )
    if args.adapter:
        from peft import PeftModel
        print(f"[eval] attaching LoRA adapter from {args.adapter}")
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    print(f"[eval] model ready in {time.time()-t0:.1f}s")

    print("[eval] loading dataset")
    dataset = load_eval_dataset(args.org_dataset, args.eqv_dataset)
    n_org = len(dataset["org"])
    n_eqv = len(dataset["eqv"])
    print(f"[eval]   org rows: {n_org:,}   eqv rows: {n_eqv:,}")

    # Output paths matching the OpenAI-compat eval layout.
    fallback = ("X", "X", "X")
    base_num, max_exp, min_exp = _parse_dataset_path_or_default(args.org_dataset, fallback)
    output_root, org_out, eqv_out = make_output_paths(
        args.display_name, base_num, max_exp, min_exp, timestamped=True
    )
    # When the dataset filename doesn't match base{N}_maxExp{X}_minExp{Y}, the
    # paths above contain "X" placeholders. Replace with the dataset stem so
    # analyze.py can still read them.
    if base_num == "X":
        org_stem = Path(args.org_dataset).stem
        eqv_stem = Path(args.eqv_dataset).stem
        prefix = time.strftime("%Y%m%d-%H%M%S")
        org_out = output_root / f"{prefix}_{org_stem}.jsonl"
        eqv_out = output_root / f"{prefix}_{eqv_stem}.jsonl"
    print(f"[eval] writing -> {org_out} and {eqv_out}")

    def _generate(records: list[dict]) -> list[str]:
        out: list[str] = []
        n = len(records)
        for start in range(0, n, args.batch_size):
            batch = records[start : start + args.batch_size]
            messages_list = [
                [
                    {"role": "system", "content": args.system_prompt},
                    {"role": "user", "content": r["question"]},
                ]
                for r in batch
            ]
            prompts = [
                tokenizer.apply_chat_template(
                    m, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
                for m in messages_list
            ]
            enc = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=args.max_input_len,
            ).to(args.device)
            with torch.no_grad():
                gen = model.generate(
                    **enc,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            new_tokens = gen[:, enc["input_ids"].shape[1]:]
            decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
            out.extend(decoded)
            if (start // args.batch_size) % 5 == 0:
                done = min(start + args.batch_size, n)
                print(f"[eval]   gen {done:>5}/{n}  last: {decoded[0][:30]!r}")
        return out

    print("[eval] generating org responses")
    org_responses = _generate(dataset["org"])
    org_acc = score_and_write_results(org_responses, dataset["org"], org_out)
    print(f"[eval] org accuracy: {org_acc:.4f}")

    print("[eval] generating eqv responses")
    eqv_responses = _generate(dataset["eqv"])
    eqv_acc = score_and_write_results(eqv_responses, dataset["eqv"], eqv_out)
    print(f"[eval] eqv accuracy: {eqv_acc:.4f}")

    print(f"[eval] org -> {org_out}")
    print(f"[eval] eqv -> {eqv_out}")
    print(f"[eval] gap: org_acc - eqv_acc = {org_acc - eqv_acc:+.4f}")


if __name__ == "__main__":
    main()
