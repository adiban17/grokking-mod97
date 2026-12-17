# Grokking: a small reproduction

A small reproduction of the main result from **"Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets"** (Power et al., 2022, [arXiv:2201.02177](https://arxiv.org/abs/2201.02177)), trained on a single free Kaggle T4 GPU in about 10 minutes.

**Grokking** is when a neural network memorises its training data early on, shows almost no generalisation for a long time, and then suddenly generalises much later in training. The paper also reports that **weight decay** is one of the most effective ways to make this happen sooner.

This repo tests both claims on modular addition.

![Grokking results](results/grokking.png)

## Task

The model learns the full addition table for **(a + b) mod 97**:

- All 97 × 97 = **9,409** equations are generated.
- Each equation is written as a 4-token sequence `[a, +, b, =]`. Numbers 0–96 are tokens 0–96, `+` is token 97 and `=` is token 98.
- The target is `(a + b) mod 97`.
- The table is randomly split **50% train / 50% validation** using the run's seed.

## Setup

Kept close to the paper:

| Setting | Value |
|---|---|
| Model | 2-layer transformer, width 128, 4 attention heads, feed-forward size 512 |
| Attention | Causal mask (decoder-only style); answer read at the `=` position |
| Other | Pre-LayerNorm, no dropout, learned position embeddings |
| Optimiser | AdamW, lr 1e-3, betas (0.9, 0.98), 10-step linear warmup |
| Batch size | 512 (sampled randomly from the training set each step) |
| Training | 20,000 steps per run |
| Evaluation | Full train and validation accuracy every 100 steps |
| Compute | 1 × NVIDIA T4 (Kaggle), ~2.3 min per run |

### Runs

| Run | Weight decay | Seed | Purpose |
|---|---|---|---|
| 1 | 1.0 | 0 | Main experiment |
| 2 | 1.0 | 1 | Repeat with a different seed |
| 3 | 1.0 | 2 | Repeat with a different seed |
| 4 | 0.0 | 0 | Same as run 1, with weight decay switched off |

Runs 1 and 4 share the same seed, so they have the same data split and starting weights. Weight decay is the only difference between them.

## Results

| Run | Train ≥ 99% at step | Val ≥ 99% at step | Final val accuracy |
|---|---|---|---|
| wd = 1.0, seed 0 | 400 | 2,700 | 1.000 |
| wd = 1.0, seed 1 | 400 | 2,700 | 1.000 |
| wd = 1.0, seed 2 | 400 | 2,200 | 1.000 |
| wd = 0.0, seed 0 | 300 | never | 0.504 |

*Steps are measured at 100-step resolution, since accuracy was checked every 100 steps.*

**Main takeaways**

1. **Grokking reproduced.** With weight decay, all 3 seeds memorised the training set by step 400, but validation accuracy only reached 99% around steps 2,200–2,700. That's roughly 5–7× later.
2. **Weight decay matters.** Without weight decay, the model fit the training set just as quickly, but validation accuracy stayed at about 50% for all 20,000 steps.
3. **Repeatable.** All three weight decay seeds grokked at a similar point.

## Observations

**Validation sat at ~50% before grokking, not near chance (~1%).**
My best explanation is that addition is commutative: `a + b = b + a`. With a random 50/50 split, about half the validation pairs `(a, b)` have their swapped pair `(b, a)` in the training set, so a model that has only memorised (plus learned the symmetry) can still get about half the validation set right. This means a random split of a commutative table is less clean than it first looks. I haven't tested this directly yet.

**The transition was not smooth.**
Just before grokking, training accuracy dropped from 100% to around 93%, and validation accuracy briefly crashed (to about 10% for seed 1) before jumping to 100%. The paper's main plots don't show this kind of instability so clearly.

## Limitations

- This is a **small** reproduction: one operation (addition), one training fraction (50%), and a 20,000-step budget.
- The paper's best-known figure uses **division**, which takes far longer to grok. Addition with strong weight decay is one of the easier settings, so grokking here happens much sooner than in that figure.
- The no-weight-decay run used **only one seed**, and "never grokked" only means "not within 20,000 steps".
- The 50% plateau explanation is a hypothesis, not yet verified.

## Possible next steps

- Test the 50% hypothesis: measure validation accuracy separately for pairs whose swapped version is or isn't in training, or split the table so that `(a, b)` and `(b, a)` always land in the same set.
- Sweep the training fraction (e.g. 30%–70%) to see how the delay grows with less data.
- Try division mod 97 and compare with the paper's main figure.
- Run more seeds for the no-weight-decay setting, with a longer step budget.

## How to run

1. Open a Kaggle notebook and set the accelerator to **GPU T4**.
2. Paste the code from `grokking_repro.py` into the notebook and run all cells.
3. It prints a summary table and saves `grokking.png` and `results.json`.

Requirements: Python 3, PyTorch, NumPy, Matplotlib (all preinstalled on Kaggle).

## Files

- `grokking_repro.py`: full experiment (data, model, training, evaluation, plotting)
- `grokking.png`: train and validation accuracy curves for all 4 runs
- `results.json`: all logged metrics (accuracy and loss every 100 steps, per run)

## References

- Power, A., Burda, Y., Edwards, H., Babuschkin, I., & Misra, V. (2022). *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets.* [arXiv:2201.02177](https://arxiv.org/abs/2201.02177)
- Nanda, N., Chan, L., Lieberum, T., Smith, J., & Steinhardt, J. (2023). *Progress measures for grokking via mechanistic interpretability.* [arXiv:2301.05217](https://arxiv.org/abs/2301.05217)  
