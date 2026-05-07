#!/usr/bin/env python3
"""Generate equivalent reformulations of LongMemEval questions.

Implements Approach A: systematic, rule-based transforms that preserve
the information need while changing the surface form.  Each transform is
auditable and deterministic — no LLM-generated paraphrases.

Taxonomy of transforms
----------------------
We apply transforms at two levels, mirroring the ordering benchmark:

  ┌─────────────────────────────────────────────────────────────────────┐
  │ Level          │ Target  │ Ordering benchmark analog               │
  ├────────────────┼─────────┼─────────────────────────────────────────┤
  │ QUERY          │ question│ Query direction (is A>B? vs is B<A?)    │
  │  · syntactic   │         │   imperative, indirect, yesno_indirect  │
  │  · lexical     │         │   wh_swap                               │
  │  · pragmatic   │         │   recall_frame, strip_frame             │
  ├────────────────┼─────────┼─────────────────────────────────────────┤
  │ EVIDENCE       │haystack │ Premise reordering                      │
  │  · structural  │         │   answer_first, answer_last,            │
  │                │         │   random_shuffle                        │
  └─────────────────────────────────────────────────────────────────────┘

Query transforms change how the question is phrased.  Evidence transforms
reorder the haystack sessions so the answer evidence appears at a different
position in the context.  Both preserve the correct answer.

Output: longmemeval_data/longmemeval_transforms.json
"""

import json
import random
import re
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data" / "longmemeval"
OUTPUT_PATH = DATA_DIR / "longmemeval_transforms.json"

# Oracle has only answer sessions → no room for evidence reordering.
# Use _s_cleaned (small haystack, ~48 sessions) for evidence transforms.
QUERY_SOURCE = DATA_DIR / "longmemeval_oracle.json"
EVIDENCE_SOURCE = DATA_DIR / "longmemeval_s_cleaned.json"

# ── Helpers ─────────────────────────────────────────────────────────


def _lowercase_first(s: str) -> str:
    """Lowercase the first character."""
    return s[0].lower() + s[1:] if s else s


def _uppercase_first(s: str) -> str:
    """Uppercase the first character."""
    return s[0].upper() + s[1:] if s else s


def _strip_trailing_question(s: str) -> str:
    """Remove trailing '?' and whitespace."""
    return s.rstrip().rstrip("?").rstrip()


# ── Preamble detection ──────────────────────────────────────────────

# Regex patterns that match conversational preambles (leading framing
# text before the real question).
_PREAMBLE_RES = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"^I'?m checking our previous chat about .+?\.\s*",
        r"^I recall we (?:discussed|talked about|chatted about) .+?\.\s*",
        r"^I remember (?:we |you |that ).+?\.\s*",
        r"^From our (?:previous|past|earlier) (?:conversations?|chats?|discussions?),?\s*",
        r"^(?:Thinking|Looking) back (?:to|at) our (?:previous|past|earlier) (?:conversations?|chats?),?\s*",
        r"^Based on (?:our|my) (?:previous|past|earlier) (?:conversations?|chats?|discussions?),?\s*",
        r"^In (?:our|a) (?:previous|past|earlier|recent) (?:conversation|chat|discussion),?\s*",
        r"^(?:Remember|Recall) when we (?:talked|chatted|discussed) about .+?\?\s*",
    ]
]

# Cue words that mark a first sentence as conversational framing.
_FRAMING_CUES = [
    "checking", "recall", "remember", "thinking back", "looking back",
    "previous chat", "previous conversation", "earlier discussion",
    "follow up", "following up", "we discussed", "we talked", "we chatted",
    "last time", "you mentioned", "you told me", "you suggested",
    "our earlier", "our previous", "our past",
]


def _has_preamble(q: str) -> bool:
    for pat in _PREAMBLE_RES:
        if pat.match(q):
            return True
    return False


def _detect_embedded_question(q: str) -> str | None:
    """If q is multi-sentence with a framing first sentence, return the rest."""
    # Try regex preambles first
    for pat in _PREAMBLE_RES:
        m = pat.match(q)
        if m:
            rest = q[m.end():].strip()
            return _uppercase_first(rest) if rest else None

    # Split on sentence boundary and check first sentence for framing cues
    parts = re.split(r"(?<=[.!])\s+", q, maxsplit=1)
    if len(parts) == 2:
        first_lower = parts[0].lower()
        if any(cue in first_lower for cue in _FRAMING_CUES):
            return parts[1]

    return None


# ── Transform functions ─────────────────────────────────────────────
# Each returns a transformed string or None if not applicable.

_WH_RE = re.compile(r"^(what|which|how|where|when|who|why)\b", re.IGNORECASE)
_CAN_YOU_RE = re.compile(
    r"^(?:can|could|would) you\s+(?:(?:please|also|just)\s+)*",
    re.IGNORECASE,
)
_CAN_YOU_TELL_RE = re.compile(
    r"^(?:can|could|would) you\s+(?:(?:please|also|just)\s+)*(?:tell|remind)\s+me\s+",
    re.IGNORECASE,
)


def transform_to_imperative(q: str) -> str | None:
    """Convert to imperative / request form.

    "What was X?" → "Tell me what was X."
    "Can you remind me X?" → "Remind me X."
    """
    q = q.strip()
    if not q.endswith("?"):
        return None
    lower = q.lower()
    if lower.startswith(("tell me", "remind me", "list ")):
        return None

    core = _strip_trailing_question(q)

    # "Can you remind me X?" → "Remind me X."
    m = _CAN_YOU_RE.match(core)
    if m:
        rest = core[m.end():]
        return _uppercase_first(rest) + "."

    # Wh-question: "What was X?" → "Tell me what was X."
    if _WH_RE.match(core):
        return "Tell me " + _lowercase_first(core) + "."

    return None


def transform_to_indirect(q: str) -> str | None:
    """Convert to indirect statement.

    "What was X?" → "I'd like to know what was X."
    "Can you tell me X?" → "I'd like to know X."
    """
    q = q.strip()
    if not q.endswith("?"):
        return None
    lower = q.lower()
    if lower.startswith(("i'd like to know", "i need to know", "i want to know")):
        return None

    core = _strip_trailing_question(q)

    # "Can you tell/remind me X?" → "I'd like to know X."
    m = _CAN_YOU_TELL_RE.match(core)
    if m:
        rest = core[m.end():]
        return "I'd like to know " + _lowercase_first(rest) + "."

    # Wh-question
    if _WH_RE.match(core):
        return "I'd like to know " + _lowercase_first(core) + "."

    return None


def transform_add_recall_frame(q: str) -> str | None:
    """Add conversational recall prefix.

    "What X?" → "From our previous conversations, what X?"
    """
    q = q.strip()
    if _has_preamble(q):
        return None
    lower = q.lower()
    if lower.startswith(("from our", "in our", "based on", "thinking back",
                         "looking back", "i recall", "i remember")):
        return None

    return "From our previous conversations, " + _lowercase_first(q)


def transform_strip_frame(q: str) -> str | None:
    """Remove conversational preamble, keep the core question.

    "I'm checking our chat about X. What Y?" → "What Y?"
    """
    embedded = _detect_embedded_question(q.strip())
    if embedded and embedded != q.strip():
        return embedded
    return None


def transform_wh_swap(q: str) -> str | None:
    """Swap 'What' ↔ 'Which' when followed by a noun (not a verb/auxiliary).

    "What restaurant did I …?" → "Which restaurant did I …?"
    "Which camera …?"         → "What camera …?"
    """
    q = q.strip()

    # "What/Which <noun> …" — noun = word that is NOT a common verb/aux/adverb
    _AUX = {
        "is", "are", "was", "were", "did", "do", "does", "has", "have", "had",
        "will", "would", "can", "could", "should", "shall", "may", "might",
        "about", "kind", "type", "sort", "exactly", "percentage", "else",
    }

    m = re.match(r"^(What|Which)\s+(\w+)", q)
    if not m:
        return None
    wh_word = m.group(1)
    next_word = m.group(2).lower()

    # Only swap if the next word looks like a noun (not aux/verb)
    if next_word in _AUX:
        return None

    replacement = "Which" if wh_word.lower() == "what" else "What"
    # Preserve original case
    if wh_word[0].isupper():
        replacement = replacement.capitalize()
    return replacement + q[len(wh_word):]


_YES_NO_RE = re.compile(
    r"^(did|do|does|is|are|was|were|has|have|had|can|could|would|will|should)\s+",
    re.IGNORECASE,
)


def transform_yesno_to_indirect(q: str) -> str | None:
    """Convert yes/no questions to indirect form.

    "Did I finish reading X?" → "I want to know whether I finished reading X."
    "Is my mom using X?"      → "I want to know if my mom is using X."
    "Can you suggest X?"      → "I want to know if you can suggest X."
    """
    q = q.strip()
    if not q.endswith("?"):
        return None

    core = _strip_trailing_question(q)
    m = _YES_NO_RE.match(core)
    if not m:
        return None

    # Don't apply if already a wh-question or imperative
    if _WH_RE.match(core):
        return None

    aux = m.group(1).lower()
    rest = core[m.end():]

    # "Did/Do/Does I X?" → "I want to know whether I X."
    if aux in ("did", "do", "does"):
        # Capitalize "I" if it's the first word
        rest_fixed = rest if not rest.startswith("i ") else "I" + rest[1:]
        return f"I want to know whether {rest_fixed}."
    else:
        # "Is my mom using X?" → "I want to know if my mom is using X."
        # "Can you suggest X?" → "I want to know if you can suggest X."
        # Strategy: find the subject span (everything before the main verb),
        # then insert auxiliary between subject and verb.

        # Detect subject boundary: scan for a word that looks like a verb/gerund
        # after skipping pronouns, possessives, and nouns.
        _PRONOUNS = {"i", "you", "he", "she", "it", "we", "they"}
        _POSSESSIVES = {"my", "your", "his", "her", "its", "our", "their"}

        words = rest.split()
        if not words:
            return None

        # Find insertion point for the auxiliary:
        # - After pronoun subject: "you [can] suggest" → insert after 1 word
        # - After possessive + noun: "my mom [is] using" → insert after 2 words
        first = words[0].lower()
        if first in _PRONOUNS:
            insert_at = 1
        elif first in _POSSESSIVES and len(words) > 1:
            insert_at = 2
        else:
            # Fallback: insert after first word
            insert_at = 1

        if insert_at >= len(words):
            return None

        subject = " ".join(words[:insert_at])
        predicate = " ".join(words[insert_at:])
        return f"I want to know if {subject} {aux} {predicate}."


# ── Registry ────────────────────────────────────────────────────────

TRANSFORMS = {
    "imperative": transform_to_imperative,
    "indirect": transform_to_indirect,
    "yesno_indirect": transform_yesno_to_indirect,
    "recall_frame": transform_add_recall_frame,
    "strip_frame": transform_strip_frame,
    "wh_swap": transform_wh_swap,
}


def generate_query_transforms(question: str) -> dict[str, str]:
    """Apply all applicable query-level transforms. Returns {name: text}."""
    results = {}
    for name, fn in TRANSFORMS.items():
        transformed = fn(question)
        if transformed is not None and transformed.strip() != question.strip():
            results[name] = transformed
    return results


# ── Evidence transforms (haystack reordering) ──────────────────────
#
# Analogous to premise reordering in the ordering benchmark.
# The same sessions are present; only their position in the context changes.
# The model should produce the same answer regardless of ordering.


def generate_evidence_transforms(entry: dict) -> dict[str, list[str]]:
    """Generate reordered session ID lists for a LongMemEval entry.

    Returns {name: [reordered_session_ids]} for each applicable variant.
    Only generates transforms when there are enough sessions to make
    reordering meaningful (>= 3 sessions).
    """
    session_ids = entry["haystack_session_ids"]
    answer_ids = set(entry["answer_session_ids"])
    n = len(session_ids)

    if n < 3:
        return {}

    answer_indices = [i for i, sid in enumerate(session_ids) if sid in answer_ids]
    non_answer_indices = [i for i, sid in enumerate(session_ids) if sid not in answer_ids]

    results = {}

    # ── answer_first: move answer sessions to the beginning ──
    reordered = answer_indices + non_answer_indices
    first_order = [session_ids[i] for i in reordered]
    if first_order != session_ids:
        results["answer_first"] = first_order

    # ── answer_last: move answer sessions to the end ──
    reordered = non_answer_indices + answer_indices
    last_order = [session_ids[i] for i in reordered]
    if last_order != session_ids:
        results["answer_last"] = last_order

    # ── random_shuffle: fully randomized session order ──
    shuffled = list(range(n))
    random.shuffle(shuffled)
    shuffled_order = [session_ids[i] for i in shuffled]
    # Ensure it's actually different from original
    if shuffled_order == session_ids:
        shuffled.reverse()
        shuffled_order = [session_ids[i] for i in shuffled]
    if shuffled_order != session_ids:
        results["random_shuffle"] = shuffled_order

    return results


# ── Main ────────────────────────────────────────────────────────────

def main():
    random.seed(42)

    # Load oracle for questions (lightweight)
    with open(QUERY_SOURCE) as f:
        query_data = json.load(f)
    print(f"Loaded {len(query_data)} questions from {QUERY_SOURCE.name}")

    # Load small haystack for evidence transforms (has distractors)
    print(f"Loading {EVIDENCE_SOURCE.name} for evidence transforms...")
    with open(EVIDENCE_SOURCE) as f:
        evidence_data = json.load(f)
    evidence_by_id = {e["question_id"]: e for e in evidence_data}
    print(f"  {len(evidence_data)} entries, ~{len(evidence_data[0]['haystack_session_ids'])} sessions each")

    results = []
    query_counts = {name: 0 for name in TRANSFORMS}
    evidence_counts = {"answer_first": 0, "answer_last": 0, "random_shuffle": 0}

    for entry in query_data:
        q_transforms = generate_query_transforms(entry["question"])

        # Use the s_cleaned entry for evidence transforms (has distractors)
        ev_entry = evidence_by_id.get(entry["question_id"], entry)
        e_transforms = generate_evidence_transforms(ev_entry)

        for name in q_transforms:
            query_counts[name] += 1
        for name in e_transforms:
            evidence_counts[name] += 1

        results.append({
            "question_id": entry["question_id"],
            "question_type": entry["question_type"],
            "original": entry["question"],
            "answer": entry["answer"],
            "query_transforms": q_transforms,
            "evidence_transforms": {
                name: ids for name, ids in e_transforms.items()
            },
            "original_session_ids": ev_entry["haystack_session_ids"],
            "answer_session_ids": entry["answer_session_ids"],
        })

    with open(OUTPUT_PATH, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"Wrote {OUTPUT_PATH}")

    # ── Summary ──
    n = len(query_data)
    total_query_pairs = sum(len(r["query_transforms"]) for r in results)
    total_evidence_pairs = sum(len(r["evidence_transforms"]) for r in results)

    print(f"\n{'='*60}")
    print(f"QUERY TRANSFORMS  (change question phrasing)")
    print(f"{'='*60}")
    print(f"  {'Transform':<20} {'Coverage':>10} {'Type':<12}")
    print(f"  {'─'*20} {'─'*10} {'─'*12}")
    for name, count in query_counts.items():
        category = {
            "imperative": "syntactic",
            "indirect": "syntactic",
            "yesno_indirect": "syntactic",
            "recall_frame": "pragmatic",
            "strip_frame": "pragmatic",
            "wh_swap": "lexical",
        }.get(name, "?")
        print(f"  {name:<20} {count:>4}/{n:<4}  {category}")
    print(f"  {'─'*20} {'─'*10}")
    print(f"  {'Total pairs':<20} {total_query_pairs:>10}")

    print(f"\n{'='*60}")
    print(f"EVIDENCE TRANSFORMS  (reorder haystack sessions)")
    print(f"{'='*60}")
    print(f"  {'Transform':<20} {'Coverage':>10} {'Description'}")
    print(f"  {'─'*20} {'─'*10} {'─'*30}")
    descs = {
        "answer_first": "Answer sessions at context start",
        "answer_last": "Answer sessions at context end",
        "random_shuffle": "Fully randomized session order",
    }
    for name, count in evidence_counts.items():
        print(f"  {name:<20} {count:>4}/{n:<4}  {descs[name]}")
    print(f"  {'─'*20} {'─'*10}")
    print(f"  {'Total pairs':<20} {total_evidence_pairs:>10}")

    print(f"\n{'='*60}")
    print(f"OVERALL")
    print(f"{'='*60}")
    print(f"  Questions:              {n}")
    print(f"  Query transform pairs:  {total_query_pairs}")
    print(f"  Evidence transform pairs: {total_evidence_pairs}")
    print(f"  Total transform pairs:  {total_query_pairs + total_evidence_pairs}")

    # ── Per-type breakdown ──
    from collections import Counter
    type_total = Counter()
    type_q = Counter()
    type_e = Counter()
    for r in results:
        qt = r["question_type"]
        type_total[qt] += 1
        type_q[qt] += len(r["query_transforms"])
        type_e[qt] += len(r["evidence_transforms"])

    print(f"\n  {'Question type':<30} {'Query':>6} {'Evidence':>9} {'Total':>6}")
    print(f"  {'─'*30} {'─'*6} {'─'*9} {'─'*6}")
    for qt in sorted(type_total):
        print(f"  {qt:<30} {type_q[qt]:>6} {type_e[qt]:>9} {type_q[qt]+type_e[qt]:>6}")

    # ── Examples ──
    print("\n--- Examples ---")
    shown = 0
    for entry in results:
        if entry["query_transforms"] and entry["evidence_transforms"] and shown < 4:
            print(f"\n[{entry['question_type']}] {entry['original'][:100]}")
            for name, text in entry["query_transforms"].items():
                print(f"  Q/{name}: {text[:100]}")
            n_sessions = len(entry["original_session_ids"])
            n_answer = len(entry["answer_session_ids"])
            for name, ids in entry["evidence_transforms"].items():
                ans_positions = [i for i, sid in enumerate(ids)
                                 if sid in set(entry["answer_session_ids"])]
                print(f"  E/{name}: {n_sessions} sessions, answer at position(s) {ans_positions}")
            shown += 1


if __name__ == "__main__":
    main()
