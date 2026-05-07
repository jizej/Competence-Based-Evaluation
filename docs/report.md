# Invariance Benchmark: Paired Analysis Report

## Overview

This report presents a paired analysis of GPT model performance on the invariance benchmark. The benchmark evaluates whether language models produce consistent answers when the same logical ordering question is presented in two semantically equivalent forms: the **original** formulation and an **equivalent** formulation obtained by flipping a subset of relation directions (e.g., "A is in front of B" becomes "B is behind A") and reshuffling premise order.

Each experiment consists of 4,000 paired question instances across 10 ordering sizes (4 to 2,048 elements), balanced across 4 conditions: `{is_fwd, not is_fwd} x {answer=yes, answer=no}`.

**Scoring method:** Regex-based extraction of the first word-boundary `\b(yes|no)\b` match from the model response. This replaces the previous substring-match approach (`'yes' in response`), which was fragile to false positives.

---

## 1. Cross-Model Summary

| Model | n | Org Accuracy | Eqv Accuracy | Accuracy Gap | Paired Agreement | McNemar p |
|-------|--:|:------------:|:------------:|:------------:|:----------------:|:---------:|
| **gpt-4.1** | 4,000 | 99.7% [99.5, 99.8] | 91.7% [90.9, 92.6] | -8.0 pp | 91.7% [90.8, 92.5] | < 1e-16 |
| **gpt-4o** | 3,999 | 94.8% [94.1, 95.5] | 89.1% [88.1, 90.0] | -5.7 pp | 87.8% [86.8, 88.8] | < 1e-16 |
| **gpt-4.1-mini** | 4,000 | 89.6% [88.7, 90.5] | 72.6% [71.2, 74.0] | -17.0 pp | 74.8% [73.4, 76.1] | < 1e-16 |
| **gpt-4o-mini** | 4,000 | 82.2% [81.0, 83.4] | 68.8% [67.4, 70.2] | -13.5 pp | 76.6% [75.2, 77.9] | < 1e-16 |

All models show a statistically significant accuracy drop from original to equivalent formulations (McNemar's test, p < 1e-16 in all cases). The gap is largest for gpt-4.1-mini (17.0 pp) and smallest for gpt-4o (5.7 pp).

---

## 2. Conditional Accuracy

This reveals whether getting the original question right predicts getting the equivalent right, or whether the model is guessing at a stable rate.

| Model | P(eqv correct \| org correct) | P(eqv correct \| org wrong) | Gap |
|-------|:-----------------------------:|:---------------------------:|:---:|
| **gpt-4.1** | 91.8% [90.9, 92.7] | 61.5% [30.8, 84.6]* | +30.3 pp |
| **gpt-4o** | 90.6% [89.6, 91.5] | 62.0% [55.3, 68.8] | +28.6 pp |
| **gpt-4.1-mini** | 76.5% [75.0, 77.9] | 39.7% [35.1, 44.5] | +36.8 pp |
| **gpt-4o-mini** | 77.6% [76.1, 79.0] | 28.1% [24.9, 31.5] | +49.5 pp |

*gpt-4.1 has very few org-wrong cases (n=13), hence the wide CI.

Getting the original correct strongly predicts getting the equivalent correct. However, the conditional rate is still well below 100%, indicating that the equivalent reformulation introduces errors even for questions the model can solve in original form.

---

## 3. Discordant Pair Analysis

McNemar's test decomposes disagreements into directional categories:

| Model | b (org right, eqv wrong) | c (org wrong, eqv right) | Ratio b/c |
|-------|:------------------------:|:------------------------:|:---------:|
| **gpt-4.1** | 326 | 8 | 40.8x |
| **gpt-4o** | 358 | 129 | 2.8x |
| **gpt-4.1-mini** | 844 | 165 | 5.1x |
| **gpt-4o-mini** | 738 | 200 | 3.7x |

The asymmetry is striking: models overwhelmingly err on the equivalent formulation while getting the original right, rather than vice versa. gpt-4.1 is the most extreme (40.8x ratio) — it almost never gets the original wrong.

---

## 4. Accuracy by Number of Elements

### gpt-4.1

| n | Org Acc | Eqv Acc | Gap | Agreement | McNemar p |
|--:|:-------:|:-------:|:---:|:---------:|:---------:|
| 4 | 100.0% | 96.0% | -4.0 | 96.0% | 3.1e-5 |
| 8 | 99.3% | 97.0% | -2.3 | 96.3% | 0.035 |
| 16 | 100.0% | 94.3% | -5.8 | 94.3% | 2.4e-7 |
| 32 | 99.8% | 97.5% | -2.3 | 97.3% | 0.012 |
| 64 | 99.8% | 96.3% | -3.5 | 96.5% | 1.2e-4 |
| 128 | 99.8% | 92.5% | -7.3 | 92.8% | 2.0e-7 |
| 256 | 99.8% | 85.3% | -14.5 | 85.0% | 1.9e-13 |
| 512 | 99.5% | 89.0% | -10.5 | 89.0% | 6.4e-10 |
| 1024 | 99.0% | 87.5% | -11.5 | 87.5% | 2.0e-10 |
| 2048 | 100.0% | 82.0% | -18.0 | 82.0% | 1.1e-16 |

### gpt-4o

| n | Org Acc | Eqv Acc | Gap | Agreement | McNemar p |
|--:|:-------:|:-------:|:---:|:---------:|:---------:|
| 4 | 98.5% | 92.5% | -6.0 | 91.5% | 8.0e-5 |
| 8 | 100.0% | 93.3% | -6.8 | 93.3% | 5.6e-7 |
| 16 | 99.8% | 94.8% | -5.0 | 94.5% | 1.1e-5 |
| 32 | 99.5% | 97.0% | -2.5 | 96.5% | 0.013 |
| 64 | 98.0% | 94.8% | -3.3 | 93.8% | 0.016 |
| 128 | 97.0% | 93.3% | -3.8 | 91.8% | 0.015 |
| 256 | 89.8% | 86.5% | -3.3 | 83.8% | 0.137 |
| 512 | 87.2% | 83.0% | -4.2 | 78.7% | 0.083 |
| 1024 | 88.5% | 79.3% | -9.3 | 80.3% | 5.1e-5 |
| 2048 | 89.8% | 76.5% | -13.3 | 74.3% | 3.0e-7 |

### gpt-4.1-mini

| n | Org Acc | Eqv Acc | Gap | Agreement | McNemar p |
|--:|:-------:|:-------:|:---:|:---------:|:---------:|
| 4 | 99.0% | 95.0% | -4.0 | 94.5% | 8.6e-4 |
| 8 | 89.0% | 72.5% | -16.5 | 70.0% | 3.0e-9 |
| 16 | 92.5% | 72.5% | -20.0 | 71.5% | 1.4e-13 |
| 32 | 96.8% | 83.0% | -13.8 | 80.3% | 1.2e-9 |
| 64 | 91.0% | 77.5% | -13.5 | 80.0% | 3.1e-9 |
| 128 | 85.3% | 71.8% | -13.5 | 79.0% | 7.3e-9 |
| 256 | 87.8% | 64.8% | -23.0 | 73.0% | < 1e-16 |
| 512 | 83.8% | 61.0% | -22.8 | 67.3% | 3.8e-15 |
| 1024 | 85.0% | 61.8% | -23.3 | 66.8% | 1.4e-15 |
| 2048 | 86.0% | 66.5% | -19.5 | 65.5% | 5.6e-11 |

### gpt-4o-mini

| n | Org Acc | Eqv Acc | Gap | Agreement | McNemar p |
|--:|:-------:|:-------:|:---:|:---------:|:---------:|
| 4 | 99.3% | 91.0% | -8.3 | 90.8% | 1.4e-7 |
| 8 | 100.0% | 84.0% | -16.0 | 84.0% | 3.4e-15 |
| 16 | 99.8% | 78.8% | -21.0 | 78.5% | < 1e-16 |
| 32 | 98.3% | 74.0% | -24.3 | 72.3% | < 1e-16 |
| 64 | 93.8% | 73.8% | -20.0 | 73.0% | 2.9e-14 |
| 128 | 76.0% | 66.0% | -10.0 | 75.0% | 9.6e-5 |
| 256 | 70.5% | 63.5% | -7.0 | 75.0% | 0.007 |
| 512 | 57.8% | 56.5% | -1.3 | 79.3% | 0.661 |
| 1024 | 62.8% | 51.0% | -11.8 | 73.3% | 8.7e-6 |
| 2048 | 64.3% | 49.3% | -15.0 | 64.5% | 7.4e-7 |

**Observations:**
- The accuracy gap between org and eqv generally **widens** with increasing `num_elements` across all models.
- For gpt-4o-mini at n=512, the accuracy gap is not statistically significant (p=0.661), but both org and eqv accuracy are near chance (57.8% and 56.5%), suggesting the model is unable to solve the task at this scale rather than being invariant.
- Agreement rates tend to track eqv accuracy — when both are low, it often reflects concordant failure rather than true consistency.

---

## 5. Directional Bias: Accuracy by `is_fwd` x `answer`

This breakdown reveals systematic biases in how models handle forward vs. backward formulations and yes vs. no answers.

### gpt-4.1

| Condition | n | Org Acc | Eqv Acc | Agreement |
|-----------|--:|:-------:|:-------:|:---------:|
| is_fwd=True, answer=yes | 1,000 | 99.8% | 97.9% | 97.7% |
| is_fwd=True, answer=no | 1,000 | 99.9% | 96.9% | 96.8% |
| is_fwd=False, answer=yes | 1,000 | 99.0% | **73.1%** | 73.1% |
| is_fwd=False, answer=no | 1,000 | 100.0% | 99.0% | 99.0% |

### gpt-4o

| Condition | n | Org Acc | Eqv Acc | Agreement |
|-----------|--:|:-------:|:-------:|:---------:|
| is_fwd=True, answer=yes | 999 | 98.7% | 96.6% | 95.7% |
| is_fwd=True, answer=no | 1,000 | 92.3% | 87.4% | 82.3% |
| is_fwd=False, answer=yes | 1,000 | 88.4% | **76.2%** | 77.2% |
| is_fwd=False, answer=no | 1,000 | 99.8% | 96.1% | 96.1% |

### gpt-4.1-mini

| Condition | n | Org Acc | Eqv Acc | Agreement |
|-----------|--:|:-------:|:-------:|:---------:|
| is_fwd=True, answer=yes | 1,000 | 89.1% | 54.7% | 57.0% |
| is_fwd=True, answer=no | 1,000 | 94.3% | 96.4% | 91.5% |
| is_fwd=False, answer=yes | 1,000 | 75.4% | **40.1%** | 51.7% |
| is_fwd=False, answer=no | 1,000 | 99.6% | 99.3% | 98.9% |

### gpt-4o-mini

| Condition | n | Org Acc | Eqv Acc | Agreement |
|-----------|--:|:-------:|:-------:|:---------:|
| is_fwd=True, answer=yes | 1,000 | 66.9% | 59.2% | 72.3% |
| is_fwd=True, answer=no | 1,000 | 90.4% | 95.2% | 89.0% |
| is_fwd=False, answer=yes | 1,000 | 71.9% | **20.7%** | 45.2% |
| is_fwd=False, answer=no | 1,000 | 99.7% | 100.0% | 99.7% |

**Key findings:**
- **Strong "no" bias in equivalent formulations.** The `is_fwd=False, answer=yes` condition is consistently the worst-performing: the correct answer is "yes" but models overwhelmingly respond "no" on the equivalent. This is especially severe for gpt-4o-mini (eqv accuracy = 20.7%) and gpt-4.1-mini (40.1%).
- **"answer=no" conditions are easy.** When the correct answer is "no", all models achieve > 90% on both org and eqv, often near-perfect. This suggests an asymmetric difficulty: confirming a relation is harder than rejecting one.
- **Backward formulation (`is_fwd=False`) amplifies the effect.** The gap between org and eqv is consistently larger for `is_fwd=False` compared to `is_fwd=True`.

---

## 6. Key Takeaways

1. **No model achieves invariance.** All four GPT models show statistically significant accuracy drops when the same logical question is reformulated using equivalent but syntactically different premises. McNemar's test rejects the null hypothesis of equal accuracy in all cases.

2. **The accuracy gap scales with problem size.** Larger orderings (more premises) lead to larger org-eqv gaps, suggesting that the models' sensitivity to surface-level reformulation compounds with problem complexity.

3. **Discordant errors are highly asymmetric.** Models predominantly fail on the equivalent while succeeding on the original (b >> c in McNemar's table), rather than the reverse. This is consistent with reliance on surface-level heuristics that are disrupted by relation flipping.

4. **Systematic directional bias.** The `is_fwd=False, answer=yes` condition reveals a strong "no" bias: when the backward formulation should be answered "yes" and the premises are flipped, models overwhelmingly say "no." This is the single largest driver of the org-eqv accuracy gap.

5. **Conditional accuracy confirms non-random failure.** P(eqv correct | org correct) >> P(eqv correct | org wrong), showing that models aren't guessing — they have real reasoning ability, but it's fragile to reformulation.

6. **Model ranking.** gpt-4.1 > gpt-4o > gpt-4.1-mini > gpt-4o-mini in both absolute accuracy and invariance. The strongest model (gpt-4.1) maintains 82% eqv accuracy even at n=2048, while gpt-4o-mini drops to near-chance (49.3%).

---

## Methodology Notes

- **Paired analysis:** Each question pair (org, eqv) shares the same underlying ordering, entity names, and ground-truth answer. They differ only in relation direction and premise order.
- **Re-scoring:** All results were re-scored from raw `model_response` fields using regex-based extraction (`\b(yes|no)\b`), replacing the original fragile substring matching.
- **Statistical tests:** McNemar's test with exact binomial (when discordant < 25) or chi-squared with continuity correction (otherwise). Bootstrap 95% CIs with 10,000 resamples.
- **Sample size:** 4,000 pairs per model (400 per `num_elements` level, 100 per `is_fwd x answer` combination per level).
