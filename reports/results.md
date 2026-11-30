# Results (held-out test set)

Log loss is the main metric (lower is better). Predictions are averaged over the A/B and swapped B/A order, then temperature-calibrated on the validation set. "Accuracy, no ties" picks A or B on battles that had a winner (coin flip = 0.50).

| model | description | test log loss | test accuracy | accuracy, no ties | val log loss | n test |
|---|---|---|---|---|---|---|
| embed_ids | ablation: + model identity (not content-only) | 0.8933 | 0.5851 | 0.7840 | 0.8829 | 3343 |
| stack | blend of lgbm×0.33, embed×0.42, deberta×0.25 | 0.9635 | 0.5366 | 0.7213 | 0.9505 | 3343 |
| embed | LightGBM, + MiniLM sentence embeddings | 0.9751 | 0.5253 | 0.7222 | 0.9618 | 3343 |
| lgbm | LightGBM, hand-built features + TF-IDF SVD | 0.9797 | 0.5187 | 0.7077 | 0.9633 | 3343 |
| deberta | fine-tuned microsoft/deberta-v3-base cross-encoder | 0.9954 | 0.5112 | 0.6864 | 0.9952 | 3343 |
| lr | logistic regression, hand-built A-B features | 1.0243 | 0.4855 | 0.6826 | 1.0218 | 3343 |
| prior | class frequencies | 1.0959 | 0.3509 | 0.4998 | 1.0970 | 3343 |
