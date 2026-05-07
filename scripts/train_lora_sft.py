"""LoRA SFT for Qwen/Qwen3.5-9B on the invariance dataset, single- or multi-GPU.

Held-in: arrival, priority, proximity, seniority, spatial_lr, spatial_ud
Held-out (eval only): pos, depth (use existing data/datasets/*pos* files)

Single-GPU usage:
    CUDA_VISIBLE_DEVICES=0 uv run python -u scripts/train_lora_sft.py

Multi-GPU DDP usage (3 GPUs, ~3x speedup):
    uv run accelerate launch --multi_gpu --num_processes 3 \\
        --mixed_precision bf16 scripts/train_lora_sft.py

The script auto-detects DDP via $LOCAL_RANK / $WORLD_SIZE and only logs from
rank 0. The model is loaded directly onto the rank-local GPU to avoid the
slow CPU->GPU copy that happens when device_map is omitted.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3.5-9B")
    p.add_argument("--train-file", default="./data/datasets/invariance_sft_train.jsonl")
    p.add_argument("--val-file", default="./data/datasets/invariance_sft_val.jsonl")
    p.add_argument("--output-dir", default="./experiments/finetune_qwen3.5-9b_lora")
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--per-device-batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--max-length", type=int, default=1536)
    p.add_argument(
        "--no-gradient-checkpointing",
        action="store_true",
        help="Disable gradient checkpointing (faster but blows VRAM at 9B + bs>=4).",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-steps", type=int, default=500)
    p.add_argument("--eval-steps", type=int, default=500)
    p.add_argument("--logging-steps", type=int, default=10)
    args = p.parse_args()

    # DDP detection: accelerate / torchrun set LOCAL_RANK and WORLD_SIZE per
    # process. Single-GPU runs leave them unset, so we default to rank 0 / size 1.
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_main = local_rank == 0

    def log(msg: str) -> None:
        if is_main:
            print(msg, flush=True)

    if is_main:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    log(f"DDP world_size={world_size}, local_rank={local_rank}")
    log(f"GPUs visible to torch: {torch.cuda.device_count()}")

    log(f"Loading tokenizer: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    log(f"Loading model: {args.model} (bf16) on cuda:{local_rank}")
    # Pin each process's model to its local rank's GPU to avoid CPU->GPU copies.
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map={"": local_rank},
        trust_remote_code=True,
        attn_implementation="sdpa",
    )
    use_grad_ckpt = not args.no_gradient_checkpointing
    if use_grad_ckpt:
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # Restrict LoRA to the language-model decoder so we don't waste params on
    # the vision tower. Qwen3.5-9B is a multimodal arch but the dataset is
    # text-only; we only need to adapt text-side projections.
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    lora_cfg = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )

    log("Loading datasets")
    ds = load_dataset(
        "json",
        data_files={"train": args.train_file, "validation": args.val_file},
    )
    log(f"  train rows: {len(ds['train']):,}")
    log(f"  val rows:   {len(ds['validation']):,}")

    sft_cfg = SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.per_device_batch_size,
        per_device_eval_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        bf16=True,
        max_length=args.max_length,
        packing=False,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=2,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        report_to=[],
        seed=args.seed,
        gradient_checkpointing=use_grad_ckpt,
        gradient_checkpointing_kwargs={"use_reentrant": False} if use_grad_ckpt else None,
        optim="adamw_torch",
        assistant_only_loss=False,
        disable_tqdm=True,  # tqdm bars swamped the loss prints in the previous run
        # LoRA on a dense model touches every adapter on every forward, so
        # find_unused_parameters can stay False (faster). Bump to True if you
        # ever LoRA into MoE / mixture-of-experts paths.
        ddp_find_unused_parameters=False,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_cfg,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        peft_config=lora_cfg,
        processing_class=tokenizer,
    )

    log("Starting training")
    trainer.train()

    log(f"Saving adapter to {args.output_dir}")
    # Trainer.save_model is rank-aware (saves only on main process).
    trainer.save_model(args.output_dir)
    if is_main:
        tokenizer.save_pretrained(args.output_dir)
    log("Done.")


if __name__ == "__main__":
    main()
