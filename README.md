# Predicting Human Preferences Between LLM Responses

Given a prompt and two LLM answers (A and B) from the
[LMSYS Chatbot Arena conversations](https://huggingface.co/datasets/lmsys/chatbot_arena_conversations)
(~33K battles), predict whether people prefer **A**, **B**, or call it a **tie**
(`tie (bothbad)` counts as a tie), and analyse which features go with winning.
The metric is **log loss**, with accuracy alongside.

## Setup
```bash
cd ~/code/llm-preference-prediction
python3 -m venv --system-site-packages .venv && source .venv/bin/activate
pip install -r requirements.txt
hf auth login        # then accept the dataset terms on its Hugging Face page (it is gated)
```

## Run
```bash
python scripts/analyze.py                  # -> reports/feature_analysis.md + figures
python scripts/train.py --model all        # prior, lr, lgbm, embed, embed_ids, stack -> reports/results.md
python scripts/train.py --model deberta --hf-model microsoft/deberta-v3-base --max-len 384 --batch-size 8 --grad-accum 2 --epochs 1   # optional, needs a GPU
python scripts/train.py --model stack      # re-blend once deberta predictions exist
python scripts/train.py --model reward_lr embed_rm stack   # reward-model features (GPU recommended)
python scripts/diagnose.py                 # bootstrap CIs, paired comparisons, error analysis (CPU)
pytest -q                                  # unit tests (offline, synthetic data)
```
DeBERTa runs out of memory on an 8 GB Mac; use `notebooks/colab_deberta.ipynb` on a free Colab T4 GPU (~1.5 h),
then copy its `reports/` back and run `--model stack`.
The reward-model experiments and diagnostics run end to end in `notebooks/colab_experiments.ipynb` (clones this repo,
keeps caches in Google Drive).

`--sample N` subsamples for quick runs. `--synthetic N` runs fully offline on fake data
(outputs go to `reports/synthetic/`).

## Results
Held-out test set: 3,343 battles, no prompt shared with training. Full table: [`reports/results.md`](reports/results.md).

| model | test log loss ↓ | accuracy (A / B / tie) | accuracy, no ties |
|---|---|---|---|
| class frequencies (baseline) | 1.096 | 35.1% | 50.0% |
| logistic regression, hand-built features | 1.024 | 48.6% | 68.3% |
| LightGBM, hand-built features | 0.980 | 51.9% | 70.8% |
| LightGBM + MiniLM embeddings | 0.975 | 52.5% | 72.2% |
| DeBERTa-v3-base, fine-tuned 1 epoch | 0.995 | 51.1% | 68.6% |
| **blend: LightGBM + embeddings + DeBERTa** (best text-only) | **0.964** | **53.7%** | **72.1%** |
| ablation: + which chatbot wrote each answer | 0.893 | 58.5% | 78.4% |

Simply picking the longer answer gets 65.4% on battles without a tie.

**Findings** (details in [`reports/feature_analysis.md`](reports/feature_analysis.md))
- **Length wins.** A much longer answer wins 71% of decisive battles; a much shorter one wins 29%.
- Structure (numbered lists, bullets, code blocks) and overlap with the prompt help a little; **refusals lose**.
- **Ties are hard to predict**: they're 29% of battles and most common when both answers are very similar.
- A fine-tuned DeBERTa reading the text did *not* beat the length/format features on its own, but it adds a little in the blend.
- Knowing which chatbot wrote the answer adds much more than any content feature (log loss 0.964 → 0.893).
- Position bias is small: A wins 35.8%, B 35.1%.

## Robustness and error analysis
`scripts/diagnose.py` checks whether the results hold up:
- **Bootstrap confidence intervals** (2,000 resamples of the test set) for log loss and accuracy of every model
  → `reports/significance.md`.
- **Paired comparisons** against the best content-only model: every model is scored on the same resampled rows,
  giving a CI and two-sided p-value for each difference (e.g. is the blend *really* better than LightGBM?).
- **Error analysis** → `reports/error_analysis.md`: per-class precision/recall, accuracy on the most confident
  X% of battles (coverage curve), how the model handles ties, and the most confident mistakes with their text.

## Reward-model features
`src/prefpred/reward.py` scores each (prompt, response) with an off-the-shelf reward model
(`OpenAssistant/reward-model-deberta-v3-large-v2`, trained on separate human-preference data; not fine-tuned here).
Features: score of A and B, A−B, |A−B|, min and max (the last three help with ties). Scores are cached per text pair.
- `reward_lr`: logistic regression on the reward scores alone (does an independent quality judge transfer to Arena votes?)
- `embed_rm`: LightGBM on hand-built features + MiniLM embeddings + reward scores; added to the blend.

## Approach
| Step | What |
|---|---|
| Data (`data.py`) | Flatten multi-turn conversations, map labels, drop duplicate battles, 80/10/10 split **grouped by prompt** (no prompt in two splits), stratified by label |
| Position bias | Train on original + **A/B-swapped** copies; predict both orders and average |
| Features (`features.py`) | Per response: length, lines, headers, bullets, numbered lists, code blocks, bold, questions, URLs, digits, emoji, refusal and hedge phrases, Flesch readability, sentence/word length, type-token ratio, TF-IDF and word overlap with the prompt. Combined as A, B and A−B, plus A/B similarity (tie signal), TF-IDF SVD components |
| Models (`models.py`) | 0 class prior · 1 logistic regression · 2 LightGBM · 3 LightGBM + MiniLM embeddings · 4 ablation with model identity · 5 DeBERTa-v3 cross-encoder (`finetune.py`) · 6 log-prob blend |
| Calibration | Temperature scaling fitted on validation |
| Evaluation (`evaluate.py`) | Test log loss and accuracy, confusion matrix, reliability diagram, breakdown by language, turns and length difference |
| Analysis (`analysis.py`) | Spearman / point-biserial correlation of each A−B feature with "A wins", win rate by length ratio, tie rate by similarity, Bradley-Terry model ranking and win-rate heatmap, SHAP |

Model names are **not** used by the content models (#1–3, #5); #4 adds them to show how much
"who wrote it" explains beyond the text itself.

## Ideas to go further
- Larger cross-encoders (DeBERTa-v3-base/large) or LoRA on a small LLM (e.g. Gemma-2B, Llama-3-8B) on a GPU.
- Add the larger `lmsys-arena-human-preference-55k` (Kaggle) data for training.
- Train with label smoothing for ties; per-language models.
