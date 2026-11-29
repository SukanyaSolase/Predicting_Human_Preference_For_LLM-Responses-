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
python scripts/train.py --model deberta --hf-model microsoft/deberta-v3-small   # optional, best on a GPU
# on an 8 GB Mac (MPS) use the small-memory settings (~2-3 h per epoch on the full data):
python scripts/train.py --model deberta --hf-model microsoft/deberta-v3-xsmall --max-len 256 --batch-size 4 --grad-accum 4 --epochs 1
python scripts/train.py --model stack      # re-blend once deberta predictions exist
pytest -q                                  # unit tests (offline, synthetic data)
```
`--sample N` subsamples for quick runs. `--synthetic N` runs fully offline on fake data
(outputs go to `reports/synthetic/`).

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
- Reward-model scores (an off-the-shelf reward model's score for each response) as features.
- Train with label smoothing for ties; per-language models.
