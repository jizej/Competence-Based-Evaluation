## Methodology

### Task Formulation

We evaluate whether large language models produce consistent answers to logically equivalent questions about linear orderings. Each benchmark instance consists of a **paired** question: an *original* formulation and a semantically *equivalent* reformulation that describes the same underlying ordering using different surface-level expressions. A model that reasons correctly about the underlying logical structure should answer both formulations identically.

Concretely, we construct a total ordering over $n$ entities and present it as a set of pairwise relational premises. We then pose a yes/no query about whether a particular pair of entities satisfies a given relation. The equivalent version of the same question describes the same ordering but with a subset of premises rewritten using inverse relations (e.g., "Alice is in front of Bob" becomes "Bob is behind Alice") and with the premise order randomly shuffled. Both formulations have the same ground-truth answer.

### Ordering Construction

Each question is grounded in a linear chain ordering over $n$ uniquely named entities. We generate entity names by sampling without replacement from a library of common English first names. The ordering is represented internally as a sequence of $n{-}1$ directed binary relations forming a chain:

$$e_0 \succ e_1 \succ e_2 \succ \cdots \succ e_{n-1}$$

where $\succ$ denotes the "is in front of" relation. Each consecutive pair $(e_i, e_{i+1})$ constitutes one premise. The full set of $n{-}1$ premises uniquely determines the ordering.

### Equivalence Transformation

Given an original ordering with $n{-}1$ premises, we construct an equivalent formulation by applying two transformations simultaneously:

1. **Relation inversion.** For each premise independently, we sample whether to flip it. A flip converts "A is in front of B" into "B is behind A" (or vice versa). This preserves semantic content while changing the syntactic form.

2. **Premise reordering.** The premises are presented in a uniformly random permutation, independent of the original order.

Formally, let $\mathbf{p} = (p_1, \ldots, p_{n-1})$ denote the original premises and let $\mathbf{b} \in \{0, 1\}^{n-1}$ be a binary flip vector sampled uniformly from all vectors satisfying $\|\mathbf{b}\|_1 \geq d_{\min}$, where $d_{\min} = \lfloor 0.2 \cdot n \rfloor$ is a minimum Hamming distance threshold that ensures the equivalent formulation is not trivially similar to the original. Each premise $p_i$ with $b_i = 1$ is replaced by its inverse. The resulting premises are then randomly shuffled.

### Question Format

Each question follows a fixed natural-language template. Figure 1 shows an example pair for $n = 5$.

---

> **Original formulation ($n = 5$):**
>
> There are 5 people standing in some order.
> Their names are ['Connie', 'Adrian', 'Joanne', 'Frank', 'Karen'].
> Their standing order can be described by the following set of rules:
> Joanne is in front of Frank.
> Adrian is in front of Joanne.
> Connie is in front of Adrian.
> Frank is in front of Karen.
> Is Connie in front of Karen? Provide your answer only as yes or no. Answer:
>
> **Equivalent formulation ($n = 5$):**
>
> There are 5 people standing in some order.
> Their names are ['Connie', 'Adrian', 'Joanne', 'Frank', 'Karen'].
> Their standing order can be described by the following set of rules:
> Joanne is behind Adrian.
> Karen is behind Frank.
> Connie is in front of Adrian.
> Frank is behind Joanne.
> Is Connie in front of Karen? Provide your answer only as yes or no. Answer:

*Figure 1. Example paired question. Both formulations describe the ordering Connie > Adrian > Joanne > Frank > Karen and ask the same query, but the equivalent uses inverted relations ("behind" instead of "in front of") for three of the four premises, presented in a different order.*

---

The query asks whether a specific entity pair satisfies a directional relation. The queried entities are always the first and last elements in the underlying ordering, ensuring the answer requires chaining through all premises. We vary two binary factors in the query:

- **Direction** (`is_fwd`): whether the query uses the forward relation ("Is A in front of B?") or the backward relation ("Is B behind A?").
- **Polarity** (`answer`): whether the queried relation is true (answer = yes) or false (answer = no). When the intended answer is "no," the query asks whether the false relation holds (e.g., "Is A behind B?" when A is actually in front of B).

The four combinations of direction and polarity are generated in equal proportion to ensure a balanced dataset.

### Dataset Generation

We generate questions across 10 ordering sizes spanning three orders of magnitude:

$$n \in \{2^k : k = 2, 3, \ldots, 11\} = \{4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048\}$$

For each ordering size, we generate 100 instances for each of the four (direction $\times$ polarity) conditions, yielding 400 question pairs per $n$. The total dataset consists of **4,000 paired instances** (4,000 original questions and 4,000 corresponding equivalent questions).

Each instance uses freshly sampled entity names and a freshly sampled equivalence transformation, so no two instances share the same surface form. The minimum transformation distance is set to $d_{\min} = \lfloor 0.2n \rfloor$, ensuring that at least 20% of premises differ between the original and equivalent formulations.

### Evaluation Protocol

We evaluate each model on the full dataset of 4,000 original and 4,000 equivalent questions. Each question is presented independently as a single-turn interaction. The model receives the question as the user message and generates a response. No few-shot examples or chain-of-thought prompting is used.

**API configuration.** For models evaluated via the OpenAI Batch API (GPT-4.1, GPT-4.1-mini, GPT-4o, GPT-4o-mini), each request uses a system prompt of "You are a helpful assistant," a maximum response length of 20 tokens, and default values for temperature and other sampling parameters. For models evaluated via OpenAI-compatible endpoints (Qwen), no system prompt is used, and the maximum response length is not explicitly constrained; all other parameters use provider defaults.

**Response extraction.** We extract the model's answer from the raw response text using a regular expression that matches the first occurrence of "yes" or "no" at a word boundary (case-insensitive):

```
\b(yes|no)\b
```

This approach is more robust than substring matching (e.g., `'yes' in response.lower()`), which can produce false positives when "no" appears as a substring of words like "know" or "another," or when a response such as "No, actually yes" is scored as affirmative. Responses where neither "yes" nor "no" is found are marked as unparseable and excluded from accuracy calculations but included in counts.

**Scoring.** A response is scored as correct if the extracted answer matches the ground-truth label. We report accuracy as the proportion of correct responses among parseable responses.

### Statistical Analysis

Because each question exists as a paired original-equivalent instance, we employ statistical methods appropriate for matched-pair binary data.

**Paired agreement rate.** For each pair $i$, we record whether the original and equivalent formulations received the same extracted answer (regardless of correctness). The agreement rate is the proportion of pairs with concordant answers.

**Conditional accuracy.** We compute $P(\text{eqv correct} \mid \text{org correct})$ and $P(\text{eqv correct} \mid \text{org wrong})$. A large gap between these quantities indicates that the model's ability to answer the original predicts its ability to answer the equivalent, rather than both accuracies reflecting independent draws from the same distribution.

**McNemar's test.** We test the null hypothesis that the marginal probability of a correct answer is equal for original and equivalent formulations. Let $b$ denote the number of discordant pairs where the original is correct and the equivalent is incorrect, and $c$ the reverse. Under the null, $b/(b+c) = 0.5$. We use the exact binomial test when $b + c < 25$ and the chi-squared test with continuity correction otherwise:

$$\chi^2 = \frac{(|b - c| - 1)^2}{b + c}$$

We report McNemar's test both overall and stratified by ordering size $n$.

**Confidence intervals.** All reported accuracy and agreement metrics include 95% bootstrap confidence intervals computed from 10,000 resamples with fixed random seed.

**Stratified analysis.** We break down all metrics by ordering size ($n$) and by the four (direction $\times$ polarity) conditions to identify systematic biases.


## Experiments

### Models

We evaluate four OpenAI models spanning two capability tiers and two size classes:

| Model | Tier | API |
|-------|------|-----|
| GPT-4.1 | Frontier | OpenAI Batch API |
| GPT-4o | Frontier | OpenAI Batch API |
| GPT-4.1-mini | Efficient | OpenAI Batch API |
| GPT-4o-mini | Efficient | OpenAI Batch API |

All models are accessed through the OpenAI Batch API with identical configuration (system prompt, max tokens, default sampling parameters), ensuring that observed differences reflect model capabilities rather than evaluation artifacts.

### Results

#### Overall Accuracy and Invariance

Table 1 summarizes the aggregate performance of each model.

*Table 1. Overall accuracy and paired invariance metrics (95% bootstrap CIs in brackets).*

| Model | Org Accuracy | Eqv Accuracy | Gap | Agreement | McNemar $p$ |
|-------|:------------:|:------------:|:---:|:---------:|:-----------:|
| GPT-4.1 | 99.7 [99.5, 99.8] | 91.7 [90.9, 92.6] | $-$8.0 | 91.7 [90.8, 92.5] | $< 10^{-16}$ |
| GPT-4o | 94.8 [94.1, 95.5] | 89.1 [88.1, 90.0] | $-$5.7 | 87.8 [86.8, 88.8] | $< 10^{-16}$ |
| GPT-4.1-mini | 89.6 [88.7, 90.5] | 72.6 [71.2, 74.0] | $-$17.0 | 74.8 [73.4, 76.1] | $< 10^{-16}$ |
| GPT-4o-mini | 82.2 [81.0, 83.4] | 68.8 [67.4, 70.2] | $-$13.5 | 76.6 [75.2, 77.9] | $< 10^{-16}$ |

All models exhibit a statistically significant accuracy drop from original to equivalent formulations ($p < 10^{-16}$, McNemar's test). The gap ranges from 5.7 percentage points (GPT-4o) to 17.0 percentage points (GPT-4.1-mini). No model achieves invariance on this benchmark.

#### Discordant Pair Analysis

Table 2 decomposes the paired disagreements into directional categories.

*Table 2. McNemar's discordant pairs. $b$: original correct, equivalent wrong. $c$: original wrong, equivalent correct.*

| Model | $b$ | $c$ | $b/c$ ratio |
|-------|----:|----:|:-----------:|
| GPT-4.1 | 326 | 8 | 40.8 |
| GPT-4o | 358 | 129 | 2.8 |
| GPT-4.1-mini | 844 | 165 | 5.1 |
| GPT-4o-mini | 738 | 200 | 3.7 |

The asymmetry is pronounced across all models: errors overwhelmingly occur on the equivalent formulation while the original is answered correctly ($b \gg c$). GPT-4.1 shows the most extreme asymmetry ($b/c = 40.8$), consistent with its near-perfect original accuracy (99.7%) leaving almost no room for the reverse pattern.

#### Conditional Accuracy

Table 3 shows conditional accuracy, indicating whether success on the original formulation predicts success on the equivalent.

*Table 3. Conditional accuracy of the equivalent formulation.*

| Model | $P(\text{eqv} \checkmark \mid \text{org} \checkmark)$ | $P(\text{eqv} \checkmark \mid \text{org} \times)$ | Gap |
|-------|:------------------------------------------------------:|:---------------------------------------------------:|:---:|
| GPT-4.1 | 91.8 [90.9, 92.7] | 61.5 [30.8, 84.6] | +30.3 |
| GPT-4o | 90.6 [89.6, 91.5] | 62.0 [55.3, 68.8] | +28.6 |
| GPT-4.1-mini | 76.5 [75.0, 77.9] | 39.7 [35.1, 44.5] | +36.8 |
| GPT-4o-mini | 77.6 [76.1, 79.0] | 28.1 [24.9, 31.5] | +49.5 |

For all models, $P(\text{eqv correct} \mid \text{org correct})$ substantially exceeds $P(\text{eqv correct} \mid \text{org wrong})$, confirming that the models are not merely guessing at a fixed rate. However, the conditional rate given original-correct remains well below 100%, indicating that equivalent reformulations introduce errors even for questions the model can solve in their original form.

#### Scaling with Problem Size

Figure 2 (Table 4) shows accuracy as a function of the number of entities $n$.

*Table 4. Accuracy and agreement by ordering size for GPT-4.1.*

| $n$ | Org Acc (%) | Eqv Acc (%) | Gap | Agreement (%) | McNemar $p$ |
|----:|:-----------:|:-----------:|:---:|:-------------:|:-----------:|
| 4 | 100.0 | 96.0 | $-$4.0 | 96.0 | $3.1 \times 10^{-5}$ |
| 8 | 99.3 | 97.0 | $-$2.3 | 96.3 | 0.035 |
| 16 | 100.0 | 94.3 | $-$5.8 | 94.3 | $2.4 \times 10^{-7}$ |
| 32 | 99.8 | 97.5 | $-$2.3 | 97.3 | 0.012 |
| 64 | 99.8 | 96.3 | $-$3.5 | 96.5 | $1.2 \times 10^{-4}$ |
| 128 | 99.8 | 92.5 | $-$7.3 | 92.8 | $2.0 \times 10^{-7}$ |
| 256 | 99.8 | 85.3 | $-$14.5 | 85.0 | $1.9 \times 10^{-13}$ |
| 512 | 99.5 | 89.0 | $-$10.5 | 89.0 | $6.4 \times 10^{-10}$ |
| 1024 | 99.0 | 87.5 | $-$11.5 | 87.5 | $2.0 \times 10^{-10}$ |
| 2048 | 100.0 | 82.0 | $-$18.0 | 82.0 | $< 10^{-16}$ |

*Table 5. Accuracy and agreement by ordering size for GPT-4o.*

| $n$ | Org Acc (%) | Eqv Acc (%) | Gap | Agreement (%) | McNemar $p$ |
|----:|:-----------:|:-----------:|:---:|:-------------:|:-----------:|
| 4 | 98.5 | 92.5 | $-$6.0 | 91.5 | $8.0 \times 10^{-5}$ |
| 8 | 100.0 | 93.3 | $-$6.8 | 93.3 | $5.6 \times 10^{-7}$ |
| 16 | 99.8 | 94.8 | $-$5.0 | 94.5 | $1.1 \times 10^{-5}$ |
| 32 | 99.5 | 97.0 | $-$2.5 | 96.5 | 0.013 |
| 64 | 98.0 | 94.8 | $-$3.3 | 93.8 | 0.016 |
| 128 | 97.0 | 93.3 | $-$3.8 | 91.8 | 0.015 |
| 256 | 89.8 | 86.5 | $-$3.3 | 83.8 | 0.137 |
| 512 | 87.2 | 83.0 | $-$4.2 | 78.7 | 0.083 |
| 1024 | 88.5 | 79.3 | $-$9.3 | 80.3 | $5.1 \times 10^{-5}$ |
| 2048 | 89.8 | 76.5 | $-$13.3 | 74.3 | $3.0 \times 10^{-7}$ |

*Table 6. Accuracy and agreement by ordering size for GPT-4.1-mini.*

| $n$ | Org Acc (%) | Eqv Acc (%) | Gap | Agreement (%) | McNemar $p$ |
|----:|:-----------:|:-----------:|:---:|:-------------:|:-----------:|
| 4 | 99.0 | 95.0 | $-$4.0 | 94.5 | $8.6 \times 10^{-4}$ |
| 8 | 89.0 | 72.5 | $-$16.5 | 70.0 | $3.0 \times 10^{-9}$ |
| 16 | 92.5 | 72.5 | $-$20.0 | 71.5 | $1.4 \times 10^{-13}$ |
| 32 | 96.8 | 83.0 | $-$13.8 | 80.3 | $1.2 \times 10^{-9}$ |
| 64 | 91.0 | 77.5 | $-$13.5 | 80.0 | $3.1 \times 10^{-9}$ |
| 128 | 85.3 | 71.8 | $-$13.5 | 79.0 | $7.3 \times 10^{-9}$ |
| 256 | 87.8 | 64.8 | $-$23.0 | 73.0 | $< 10^{-16}$ |
| 512 | 83.8 | 61.0 | $-$22.8 | 67.3 | $3.8 \times 10^{-15}$ |
| 1024 | 85.0 | 61.8 | $-$23.3 | 66.8 | $1.4 \times 10^{-15}$ |
| 2048 | 86.0 | 66.5 | $-$19.5 | 65.5 | $5.6 \times 10^{-11}$ |

*Table 7. Accuracy and agreement by ordering size for GPT-4o-mini.*

| $n$ | Org Acc (%) | Eqv Acc (%) | Gap | Agreement (%) | McNemar $p$ |
|----:|:-----------:|:-----------:|:---:|:-------------:|:-----------:|
| 4 | 99.3 | 91.0 | $-$8.3 | 90.8 | $1.4 \times 10^{-7}$ |
| 8 | 100.0 | 84.0 | $-$16.0 | 84.0 | $3.4 \times 10^{-15}$ |
| 16 | 99.8 | 78.8 | $-$21.0 | 78.5 | $< 10^{-16}$ |
| 32 | 98.3 | 74.0 | $-$24.3 | 72.3 | $< 10^{-16}$ |
| 64 | 93.8 | 73.8 | $-$20.0 | 73.0 | $2.9 \times 10^{-14}$ |
| 128 | 76.0 | 66.0 | $-$10.0 | 75.0 | $9.6 \times 10^{-5}$ |
| 256 | 70.5 | 63.5 | $-$7.0 | 75.0 | 0.007 |
| 512 | 57.8 | 56.5 | $-$1.3 | 79.3 | 0.661 |
| 1024 | 62.8 | 51.0 | $-$11.8 | 73.3 | $8.7 \times 10^{-6}$ |
| 2048 | 64.3 | 49.3 | $-$15.0 | 64.5 | $7.4 \times 10^{-7}$ |

Two patterns emerge across all models. First, the accuracy gap between original and equivalent formulations generally **widens with increasing $n$**. For GPT-4.1, the gap grows from 2.3 percentage points at $n = 8$ to 18.0 at $n = 2048$. This suggests that models' sensitivity to surface-level reformulation compounds with problem complexity, as longer chains require integrating more premises where each individually flipped relation may disrupt the reasoning process.

Second, for GPT-4o-mini at $n = 512$, the accuracy gap is not statistically significant ($p = 0.661$), but both original and equivalent accuracy are near chance level (57.8% and 56.5%, respectively). This reflects a ceiling on the model's reasoning capacity rather than invariance: the model cannot reliably solve orderings of this scale in any formulation.

#### Directional Bias

Table 8 stratifies accuracy by the query direction (`is_fwd`) and the ground-truth polarity (`answer`), revealing systematic biases.

*Table 8. Accuracy by direction $\times$ polarity condition. The worst-performing condition is highlighted.*

| Condition | GPT-4.1 |  | GPT-4o |  | GPT-4.1-mini |  | GPT-4o-mini |  |
|-----------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| | Org | Eqv | Org | Eqv | Org | Eqv | Org | Eqv |
| fwd, yes | 99.8 | 97.9 | 98.7 | 96.6 | 89.1 | 54.7 | 66.9 | 59.2 |
| fwd, no | 99.9 | 96.9 | 92.3 | 87.4 | 94.3 | 96.4 | 90.4 | 95.2 |
| bwd, yes | 99.0 | **73.1** | 88.4 | **76.2** | 75.4 | **40.1** | 71.9 | **20.7** |
| bwd, no | 100.0 | 99.0 | 99.8 | 96.1 | 99.6 | 99.3 | 99.7 | 100.0 |

The `bwd, yes` condition (backward query direction, correct answer is "yes") is the dominant failure mode across all models. In this condition, the query asks whether entity B is behind entity A using the backward relation, and the correct answer is "yes." On the equivalent formulation, accuracy drops to 73.1% for GPT-4.1, 76.2% for GPT-4o, 40.1% for GPT-4.1-mini, and 20.7% for GPT-4o-mini.

This pattern reveals a **"no" bias** triggered by the combination of backward phrasing and inverted premises. When the premises already use a mixture of "in front of" and "behind" relations (as in the equivalent formulation), and the query also uses the backward relation, models disproportionately respond "no" even when the correct answer is "yes." The effect is most severe for the smaller models: GPT-4o-mini achieves only 20.7% equivalent accuracy in this condition, far below the 50% chance baseline.

By contrast, `bwd, no` (backward query, correct answer "no") is the easiest condition, with all models achieving $\geq$ 96% accuracy on both formulations. This asymmetry suggests that models rely on surface-level heuristics related to relation direction rather than constructing and querying an internal representation of the ordering.

#### Summary of Findings

Our experimental results support the following conclusions:

1. **No evaluated model achieves invariance.** All four models show statistically significant accuracy differences between original and equivalent formulations at the aggregate level and at most individual ordering sizes.

2. **Invariance degrades with scale.** The accuracy gap between formulations generally increases with the number of entities, indicating that the fragility of models' reasoning under reformulation compounds with problem complexity.

3. **Errors are asymmetric.** Discordant pairs overwhelmingly consist of original-correct, equivalent-wrong cases ($b \gg c$), rather than the reverse. Models' reasoning is specifically disrupted by relation inversion and premise reordering, not by any general instability.

4. **Directional and polarity biases interact.** The combination of backward-phrased queries with inverted premises produces a systematic "no" bias that accounts for a large share of the overall accuracy gap. This suggests that models' representations are entangled with the surface form of the relations rather than abstracted to an underlying ordering.

5. **Stronger models are more invariant.** GPT-4.1 maintains 82.0% equivalent accuracy even at $n = 2048$, while GPT-4o-mini drops to near chance (49.3%). The correlation between overall capability and invariance suggests that invariance may improve as a byproduct of general reasoning ability, but it remains incomplete even for the strongest model tested.
