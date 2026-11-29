# What makes a response win?

Computed on the training split (26,293 battles). Each feature is measured for both
responses; `_diff` means A minus B. A positive correlation with "A wins" means "more of this
than the other answer → more likely to win". Correlations use decisive battles only (ties removed).

## Position bias
Raw outcome rates: A wins 0.358, B wins 0.351, tie 0.291.
The models remove any position effect by training on swapped copies and averaging both orders.

## Features most correlated with winning (top 20 by |Spearman ρ|)
| feature | spearman | point_biserial | p_value |
|---|---|---|---|
| n_paragraphs_diff | 0.347 | 0.280 | 0.0e+00 |
| n_lines_diff | 0.328 | 0.237 | 0.0e+00 |
| n_chars_diff | 0.321 | 0.288 | 0.0e+00 |
| n_words_diff | 0.304 | 0.271 | 0.0e+00 |
| log_chars_diff | 0.298 | 0.265 | 0.0e+00 |
| log_len_ratio | 0.298 | 0.265 | 0.0e+00 |
| len_ratio | 0.298 | 0.042 | 0.0e+00 |
| word_overlap_prompt_diff | 0.217 | 0.212 | 1.1e-196 |
| n_digits_diff | 0.209 | 0.074 | 2.7e-182 |
| n_numbered_diff | 0.160 | 0.096 | 2.8e-107 |
| n_bullets_diff | 0.153 | 0.085 | 1.7e-97 |
| n_exclaims_diff | 0.150 | 0.082 | 2.3e-94 |
| ttr_diff | -0.132 | -0.124 | 9.7e-74 |
| avg_word_len_diff | 0.130 | 0.007 | 2.8e-71 |
| refusal_diff | -0.114 | -0.114 | 1.5e-54 |
| n_code_blocks_diff | 0.112 | 0.071 | 2.2e-53 |
| n_hedges_diff | 0.083 | 0.079 | 8.0e-30 |
| tfidf_sim_prompt_diff | 0.063 | 0.064 | 6.1e-18 |
| flesch_diff | -0.050 | -0.027 | 9.8e-12 |
| n_inline_code_diff | 0.049 | 0.032 | 1.8e-11 |

## Features most correlated with a tie
| feature | spearman | point_biserial |
|---|---|---|
| both_refuse | 0.052 | 0.052 |
| ab_tfidf_sim | 0.051 | 0.077 |
| prompt_chars | 0.029 | 0.005 |
| prompt_log_chars | 0.029 | 0.021 |
| n_turns | -0.010 | -0.007 |

## Win rate by relative length
![](figures/win_rate_by_length.png)

| bucket | n | p_a_wins_decisive | p_tie |
|---|---|---|---|
| (-inf, -1.5] | 2524 | 0.291 | 0.288 |
| (-1.5, -1.0] | 1954 | 0.310 | 0.255 |
| (-1.0, -0.5] | 3155 | 0.369 | 0.274 |
| (-0.5, -0.2] | 2893 | 0.396 | 0.297 |
| (-0.2, 0.2] | 5177 | 0.497 | 0.345 |
| (0.2, 0.5] | 2991 | 0.607 | 0.298 |
| (0.5, 1.0] | 3103 | 0.656 | 0.277 |
| (1.0, 1.5] | 2003 | 0.709 | 0.257 |
| (1.5, inf] | 2493 | 0.713 | 0.265 |

## Tie rate by A/B similarity (TF-IDF cosine, quintiles)
| sim_bucket | size | p_tie |
|---|---|---|
| (-0.001, 0.103] | 5259 | 0.300 |
| (0.103, 0.214] | 5258 | 0.257 |
| (0.214, 0.303] | 5259 | 0.255 |
| (0.303, 0.414] | 5258 | 0.275 |
| (0.414, 1.0] | 5259 | 0.369 |

## Model strength (Bradley-Terry, Elo scale) — context, not used by content models
| model | bt_elo | battles | win_rate_decisive |
|---|---|---|---|
| gpt-4 | 1337.196 | 3309 | 0.860 |
| claude-v1 | 1265.336 | 3117 | 0.794 |
| claude-instant-v1 | 1251.352 | 2079 | 0.769 |
| gpt-3.5-turbo | 1182.302 | 3756 | 0.718 |
| guanaco-33b | 1112.134 | 845 | 0.581 |
| vicuna-13b | 1085.938 | 4736 | 0.630 |
| wizardlm-13b | 1081.859 | 868 | 0.564 |
| palm-2 | 1069.896 | 2348 | 0.535 |
| vicuna-7b | 1036.890 | 2282 | 0.462 |
| koala-13b | 1003.189 | 4436 | 0.490 |
| gpt4all-13b-snoozy | 942.861 | 863 | 0.344 |
| mpt-7b-chat | 929.956 | 2282 | 0.347 |
| RWKV-4-Raven-14B | 926.670 | 2958 | 0.349 |
| oasst-pythia-12b | 896.517 | 3862 | 0.349 |
| alpaca-13b | 895.984 | 3545 | 0.359 |
| fastchat-t5-3b | 855.645 | 2570 | 0.292 |
| chatglm-6b | 845.854 | 2660 | 0.300 |
| stablelm-tuned-alpha-7b | 791.998 | 2230 | 0.263 |
| dolly-v2-12b | 769.132 | 2222 | 0.231 |
| llama-13b | 719.290 | 1618 | 0.211 |

![](figures/model_winrate_heatmap.png)

## SHAP importance for P(A wins) (LightGBM on hand-built features)
![](figures/shap_summary.png)

| feature | mean_abs_shap |
|---|---|
| n_paragraphs_diff | 0.1531 |
| ttr_a | 0.1211 |
| n_chars_diff | 0.1128 |
| ttr_diff | 0.0909 |
| n_paragraphs_a | 0.0473 |
| n_words_diff | 0.0426 |
| n_lines_diff | 0.0409 |
| word_overlap_prompt_diff | 0.0395 |
| avg_word_len_diff | 0.0360 |
| n_paragraphs_b | 0.0325 |
| avg_word_len_a | 0.0320 |
| ttr_b | 0.0311 |
| n_digits_diff | 0.0311 |
| tfidf_sim_prompt_a | 0.0310 |
| refusal_a | 0.0310 |
| avg_word_len_b | 0.0256 |
| n_words_a | 0.0236 |
| tfidf_sim_prompt_b | 0.0236 |
| tfidf_sim_prompt_diff | 0.0232 |
| avg_sent_len_diff | 0.0227 |
