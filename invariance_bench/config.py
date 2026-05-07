"""Experiment config loading for OpenAI-compatible eval scripts.

Configs are JSON files describing how to run an evaluation for a specific
model or agent: which model name to send to the API, the base URL, system
and user prompt templates, generation parameters, and dataset paths.

Schema (all fields optional unless marked required):

    {
      "model": "Qwen/Qwen3.5-9B-Instruct",        # required: name sent to API
      "display_name": "qwen3.5-9b",                # optional: used for output dir
      "base_url": "https://x.ngrok-free.app/v1",   # required for sequential mode
      "api_key": "EMPTY",                          # literal key (overridden by env)
      "api_key_env": "VLLM_API_KEY",               # env var to read key from
      "system_prompt": "You are a helpful assistant.",
      "user_prompt_template": "{question}",        # {question} is substituted
      "user_prompt_suffix": "",                    # appended after substitution
      "cot": false,                                # if true, append CoT suffix
      "max_tokens": 20,                            # 20 default, 4096 if cot
      "max_parallel": 10,                          # for sequential mode
      "extra_body": {                              # passed to chat.completions
          "chat_template_kwargs": {"enable_thinking": false}
      },
      "datasets": {
          "org": "./data/datasets/original_questions_base2_maxExp11_minExp2.jsonl",
          "eqv": "./data/datasets/equivalent_questions_base2_maxExp11_minExp2.jsonl"
      }
    }

CLI flags on the eval scripts override values from the config.
"""

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

COT_SUFFIX = "\nLet's think step by step."

DEFAULT_ORG_DATASET = "./data/datasets/original_questions_base2_maxExp11_minExp2.jsonl"
DEFAULT_EQV_DATASET = "./data/datasets/equivalent_questions_base2_maxExp11_minExp2.jsonl"


@dataclass
class EvalConfig:
    model: str
    display_name: str = ""
    base_url: str = ""
    api_key: str = "EMPTY"
    api_key_env: str | None = None
    system_prompt: str = "You are a helpful assistant."
    user_prompt_template: str = "{question}"
    user_prompt_suffix: str = ""
    cot: bool = False
    max_tokens: int = 20
    max_parallel: int = 10
    extra_body: dict[str, Any] = field(default_factory=dict)
    org_dataset: str = DEFAULT_ORG_DATASET
    eqv_dataset: str = DEFAULT_EQV_DATASET

    def resolved_api_key(self) -> str:
        """Return env-resolved api key if api_key_env is set, else the literal."""
        if self.api_key_env:
            return os.environ.get(self.api_key_env, self.api_key)
        return self.api_key

    def output_model_name(self) -> str:
        """Name used for output directories/files."""
        return self.display_name or self.model

    def render_question(self, question: str) -> str:
        """Apply user_prompt_template, suffix, and CoT suffix to a raw question."""
        rendered = self.user_prompt_template.format(question=question)
        if self.user_prompt_suffix:
            rendered = rendered + self.user_prompt_suffix
        if self.cot:
            rendered = rendered.rstrip() + COT_SUFFIX
        return rendered


def load_config(path: str | Path) -> EvalConfig:
    """Load an EvalConfig from a JSON file."""
    with open(path) as f:
        raw = json.load(f)

    datasets = raw.pop("datasets", None) or {}
    cfg = EvalConfig(
        model=raw["model"],
        display_name=raw.get("display_name", ""),
        base_url=raw.get("base_url", ""),
        api_key=raw.get("api_key", "EMPTY"),
        api_key_env=raw.get("api_key_env"),
        system_prompt=raw.get("system_prompt", "You are a helpful assistant."),
        user_prompt_template=raw.get("user_prompt_template", "{question}"),
        user_prompt_suffix=raw.get("user_prompt_suffix", ""),
        cot=raw.get("cot", False),
        max_tokens=raw.get("max_tokens", 20),
        max_parallel=raw.get("max_parallel", 10),
        extra_body=raw.get("extra_body", {}) or {},
        org_dataset=datasets.get("org", DEFAULT_ORG_DATASET),
        eqv_dataset=datasets.get("eqv", DEFAULT_EQV_DATASET),
    )
    if cfg.cot and cfg.max_tokens == 20:
        cfg.max_tokens = 4096
    return cfg


def apply_cli_overrides(cfg: EvalConfig, args) -> EvalConfig:
    """Override config fields with non-None CLI args (argparse Namespace)."""
    for attr in (
        "model", "base_url", "api_key", "system_prompt",
        "max_tokens", "max_parallel",
    ):
        val = getattr(args, attr.replace("-", "_"), None)
        if val is not None:
            setattr(cfg, attr, val)
    if getattr(args, "cot", False):
        cfg.cot = True
        if cfg.max_tokens == 20:
            cfg.max_tokens = 4096
    if getattr(args, "org_dataset", None):
        cfg.org_dataset = args.org_dataset
    if getattr(args, "eqv_dataset", None):
        cfg.eqv_dataset = args.eqv_dataset
    return cfg
