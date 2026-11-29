# Results (held-out test set)

Log loss is the main metric (lower is better). Predictions are averaged over the A/B and swapped B/A order, then temperature-calibrated on the validation set.

| model | description | test log loss | test accuracy | val log loss | n test |
|---|---|---|---|---|---|
| embed_ids | ablation: + model identity (not content-only) | 0.8933 | 0.5851 | 0.8829 | 3343 |
| stack | blend of lgbm×0.46, embed×0.54 | 0.9727 | 0.5286 | 0.9573 | 3343 |
| embed | LightGBM, + MiniLM sentence embeddings | 0.9751 | 0.5253 | 0.9618 | 3343 |
| lgbm | LightGBM, hand-built features + TF-IDF SVD | 0.9797 | 0.5187 | 0.9633 | 3343 |
| lr | logistic regression, hand-built A-B features | 1.0243 | 0.4855 | 1.0218 | 3343 |
| prior | class frequencies | 1.0959 | 0.3509 | 1.0970 | 3343 |
