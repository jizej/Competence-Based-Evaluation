"""Upload eval + SFT training data to a single Hugging Face dataset repo.

Layout pushed to the hub:

    eval/
      pos/{original,equivalent}.jsonl                main yes/no eval, N=4..2048
      pos_largeN/{original,equivalent}.jsonl         large-N stress test
      depth/{original,equivalent}.jsonl              held-out depth-relation eval
    sft/
      full/{train,val}.jsonl + meta.json             SFT data, all relations
      noleak/{train,val}.jsonl + meta.json           SFT data with held-out relations
                                                     (`pos`, `depth`) excluded
    README.md                                         dataset card with HF YAML metadata

Usage:
    uv run python scripts/upload_to_hf.py --repo-id <user>/Competence-Based-Evaluation
    uv run python scripts/upload_to_hf.py --repo-id <user>/Competence-Based-Evaluation --public
"""
from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

from huggingface_hub import HfApi, create_repo, whoami


REPO_TYPE = "dataset"
DATA_DIR = Path("data/datasets")

# (local_filename, path_in_repo)
EVAL_FILES = [
    ("original_questions_pos_minN4_maxN2048_shufnames.jsonl", "eval/pos/original.jsonl"),
    ("equivalent_questions_pos_minN4_maxN2048_shufnames.jsonl", "eval/pos/equivalent.jsonl"),
    ("original_questions_pos_largeN.jsonl", "eval/pos_largeN/original.jsonl"),
    ("equivalent_questions_pos_largeN.jsonl", "eval/pos_largeN/equivalent.jsonl"),
    ("original_questions_depth_minN4_maxN64_shufnames.jsonl", "eval/depth/original.jsonl"),
    ("equivalent_questions_depth_minN4_maxN64_shufnames.jsonl", "eval/depth/equivalent.jsonl"),
]

SFT_FILES = [
    ("invariance_sft_train.jsonl", "sft/full/train.jsonl"),
    ("invariance_sft_val.jsonl", "sft/full/val.jsonl"),
    ("invariance_sft_meta.json", "sft/full/meta.json"),
    ("invariance_sft_noleak_train.jsonl", "sft/noleak/train.jsonl"),
    ("invariance_sft_noleak_val.jsonl", "sft/noleak/val.jsonl"),
    ("invariance_sft_noleak_meta.json", "sft/noleak/meta.json"),
]


DATASET_CARD = textwrap.dedent("""\
    ---
    license: cc-by-4.0
    task_categories:
      - question-answering
      - text-generation
    language:
      - en
    pretty_name: Competence-Based Evaluation (Invariance Benchmark)
    size_categories:
      - 10K<n<100K
    tags:
      - reasoning
      - logical-reasoning
      - invariance
      - robustness
      - benchmark
      - sft
    configs:
      - config_name: eval_pos
        data_files:
          - split: original
            path: eval/pos/original.jsonl
          - split: equivalent
            path: eval/pos/equivalent.jsonl
      - config_name: eval_pos_largeN
        data_files:
          - split: original
            path: eval/pos_largeN/original.jsonl
          - split: equivalent
            path: eval/pos_largeN/equivalent.jsonl
      - config_name: eval_depth
        data_files:
          - split: original
            path: eval/depth/original.jsonl
          - split: equivalent
            path: eval/depth/equivalent.jsonl
      - config_name: sft_full
        data_files:
          - split: train
            path: sft/full/train.jsonl
          - split: validation
            path: sft/full/val.jsonl
      - config_name: sft_noleak
        data_files:
          - split: train
            path: sft/noleak/train.jsonl
          - split: validation
            path: sft/noleak/val.jsonl
    ---

    # Competence-Based Evaluation (Invariance Benchmark)

    A benchmark for testing whether language models give the **same answer** to
    semantically equivalent reformulations of a logical-ordering question. Given a
    set of pairwise constraints (e.g. *Alice is in front of Bob*), a model should
    answer transitive-closure queries (*Is Carol in front of Dave?*) consistently
    whether the constraints are stated using a relation or its inverse.

    Each item exists as a paired (`original`, `equivalent`) record describing the
    same underlying ordering with different surface phrasings. **Invariance** is
    measured as the agreement between the model's `original` and `equivalent`
    answers; **accuracy** is measured against the ground-truth boolean.

    ## Subsets

    ### Evaluation (held-out)

    | Config | Split | Rows | N range | Notes |
    |---|---|---|---|---|
    | `eval_pos` | `original`, `equivalent` | 4,000 each | 4–2048 | Main yes/no eval. Uses the held-out `pos` (in-front-of/behind) relation. Names list shown in the prompt is shuffled to remove the order-of-names leak. |
    | `eval_pos_largeN` | `original`, `equivalent` | 1,200 each | up to several thousand | Stress test at large N. |
    | `eval_depth` | `original`, `equivalent` | 2,000 each | 4–64 | Held-out `depth` (above/below stacking) relation, names-list shuffled. |

    Each row is one yes/no question. Within a config, row `i` of the
    `original` split and row `i` of the `equivalent` split describe the **same
    underlying ordering** and the **same query**, only with the relation phrased
    differently (e.g. "Alice in front of Bob" vs. "Bob behind Alice"). They share
    the same ground-truth answer.

    Schema:

    ```json
    {
      "question": "There are 4 people standing in some order.\\nTheir names are [...]\\n...\\nIs Nicholas in front of Thomas? Provide your answer only as yes or no. Answer: \\n",
      "answer": "yes",
      "is_fwd": true,
      "num_elements": 4
    }
    ```

    ### Supervised fine-tuning

    The SFT subsets are chat-formatted (`messages` field) and ready for
    `trl.SFTTrainer` / OpenAI fine-tuning. They are built from a different set of
    fact-agnostic relations than the eval set, with `n` skewed toward small values.
    Each underlying ordering is expanded across `(is_fwd, answer)` combinations
    × `(original, equivalent)` phrasing = 8 rows.

    | Config | Split | Rows | Train relations | Notes |
    |---|---|---|---|---|
    | `sft_full` | `train` | 45,600 | arrival, priority, proximity, seniority, spatial_lr, spatial_ud | All fact-agnostic relations. |
    | `sft_full` | `validation` | 2,400 | (same) | In-distribution validation split. |
    | `sft_noleak` | `train` | 45,600 | (same as `sft_full`) | Built with `--shuffle-names-display` to remove the names-list leak; **this is the version used for the paper's reported fine-tuning results**. |
    | `sft_noleak` | `validation` | 2,400 | (same) | In-distribution validation split. |

    The `pos` and `depth` relations are **deliberately excluded** from training so
    that the eval subsets remain genuinely out-of-distribution.

    Schema (chat / messages format):

    ```json
    {
      "messages": [
        {"role": "system", "content": "You are a helpful assistant. Answer logical reasoning questions concisely."},
        {"role": "user", "content": "There are 8 employees ... Is Juana more senior than Felecia? ..."},
        {"role": "assistant", "content": "no"}
      ]
    }
    ```

    Per-config metadata (n distribution, per-relation counts, seed) lives in
    `sft/full/meta.json` and `sft/noleak/meta.json`.

    ## Loading

    ```python
    from datasets import load_dataset

    # Eval — paired splits, same row index = same underlying ordering.
    ds = load_dataset("REPO_ID_PLACEHOLDER", "eval_pos")
    org = ds["original"]
    eqv = ds["equivalent"]

    # SFT — chat-formatted.
    sft = load_dataset("REPO_ID_PLACEHOLDER", "sft_noleak")
    train = sft["train"]
    ```

    ## Construction

    Datasets are generated procedurally from entity pools sourced from Wikidata,
    Wikipedia, and curated lists. The generator and entity-pool fetcher are open
    source at the project repository (linked above). All generation seeds are
    recorded in the per-subset `meta.json`.

    ## License

    Released under **CC BY 4.0**. Entity names sourced from Wikidata/Wikipedia
    retain their original licenses (CC0 / CC BY-SA).

    ## Citation

    Please cite the accompanying paper if you use this dataset (citation TBD —
    NeurIPS 2026 Datasets & Benchmarks track submission).
    """)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo-id", required=True, help="e.g. yourname/Competence-Based-Evaluation")
    p.add_argument("--public", action="store_true",
                   help="Make the repo public. Defaults to private (recommended for review).")
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--dry-run", action="store_true",
                   help="Verify files exist and print the upload plan; don't push.")
    args = p.parse_args()

    api = HfApi()
    if not args.dry_run:
        me = whoami()
        print(f"Logged in as: {me.get('name')!r} (orgs: {[o.get('name') for o in me.get('orgs', [])]})")

    # Verify all source files exist before doing anything destructive.
    plan: list[tuple[Path, str]] = []
    missing: list[str] = []
    for fname, repo_path in EVAL_FILES + SFT_FILES:
        local = args.data_dir / fname
        if not local.exists():
            missing.append(str(local))
        plan.append((local, repo_path))
    if missing:
        raise SystemExit("Missing files:\n  " + "\n  ".join(missing))

    print(f"\nWill upload {len(plan)} files to {args.repo_id} "
          f"({'public' if args.public else 'private'}):")
    for local, repo_path in plan:
        size_mb = local.stat().st_size / 1e6
        print(f"  {repo_path:<55s}  ({size_mb:7.2f} MB)  <- {local}")

    if args.dry_run:
        print("\n[dry-run] Stopping before any network calls.")
        return

    create_repo(
        repo_id=args.repo_id,
        repo_type=REPO_TYPE,
        private=not args.public,
        exist_ok=True,
    )
    print(f"\nRepo ready: https://huggingface.co/datasets/{args.repo_id}")

    # Push the dataset card first so the repo lands with proper metadata.
    card_text = DATASET_CARD.replace("REPO_ID_PLACEHOLDER", args.repo_id)
    api.upload_file(
        path_or_fileobj=card_text.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=args.repo_id,
        repo_type=REPO_TYPE,
        commit_message="Add dataset card",
    )
    print("  uploaded README.md")

    for local, repo_path in plan:
        api.upload_file(
            path_or_fileobj=str(local),
            path_in_repo=repo_path,
            repo_id=args.repo_id,
            repo_type=REPO_TYPE,
            commit_message=f"Add {repo_path}",
        )
        print(f"  uploaded {repo_path}")

    print(f"\nDone. https://huggingface.co/datasets/{args.repo_id}")


if __name__ == "__main__":
    main()
