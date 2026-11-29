# Evaluation summary

```
Images evaluated            : 104  (crashes: 0)
Gate accuracy (3 classes)   : 88.5%
Final verdict accuracy      : 86.5%
Gate recall per class       : non_chart 100.0%, unsupported 100.0%, supported 86.7%
Right number of colours     : JPG q75 50.0%, PNG transparent 80.0%, PNG white 80.0%
Score: bad palette < good   : 100.0%  (4 pairs)
Non-charts accepted as charts: 0 of 4
Recoloured charts now good  : 47.2%  (mean 39.1 -> 78.8)
```

## gate_confusion

| expected \ gate says | NON_CHART | CHART_UNSUPPORTED | CHART_SUPPORTED |
|---|---|---|---|
| NON_CHART | 4 | 0 | 0 |
| CHART_UNSUPPORTED | 0 | 10 | 0 |
| CHART_SUPPORTED | 0 | 12 | 78 |

## gate_recall

| class | n | recall_% |
|---|---|---|
| NON_CHART | 4 | 100.0 |
| CHART_UNSUPPORTED | 10 | 100.0 |
| CHART_SUPPORTED | 90 | 86.7 |

## non_chart_outcomes

| final verdict | n |
|---|---|
| NON_CHART | 4 |

## accuracy_by_condition

| condition | n | gate_acc | final_acc | crashes |
|---|---|---|---|---|
| JPG q75 | 30 | 60.0 | 53.3 | 0 |
| PNG transparent | 30 | 100.0 | 100.0 | 0 |
| PNG white | 40 | 100.0 | 100.0 | 0 |
| non-chart image | 4 | 100.0 | 100.0 | 0 |

## accuracy_by_chart_type

| chart_type | n | final_acc |
|---|---|---|
| bar | 16 | 100.0 |
| heatmap | 2 | 100.0 |
| line | 16 | 100.0 |
| pie | 12 | 100.0 |
| scatter | 12 | 100.0 |
| stacked_bar | 12 | 100.0 |

## accuracy_by_library

| library | n | final_acc |
|---|---|---|
| matplotlib | 35 | 100.0 |
| seaborn | 35 | 100.0 |

## extraction

| condition | n | k_correct | mean_matched_dE |
|---|---|---|---|
| JPG q75 | 16 | 50.0 | 4.13 |
| PNG transparent | 30 | 80.0 | 0.04 |
| PNG white | 30 | 80.0 | 0.04 |

## score_by_palette

| palette_name | expected_quality | n | score_true | score_found |
|---|---|---|---|---|
| pastel | bad | 4 | 30.3 | 30.3 |
| tab10 | mixed | 4 | 40.2 | 40.4 |
| red_green | bad | 4 | 53.8 | 54.0 |
| okabe_ito | good | 6 | 85.7 | 85.5 |
| rainbow_jet | mixed | 6 | 87.9 | 87.9 |
| viridis | good | 6 | 90.2 | 90.4 |

## score_order

| bad_vs_good_pairs | bad_below_good_% | mean_abs_diff_found_vs_true |
|---|---|---|
| 4.0 | 100.0 | 0.15 |

## recolouring

| n_recoloured | mean_before | mean_after_proposed | mean_after_rescored | rescored_good_% | categories_preserved_% |
|---|---|---|---|---|---|
| 36.0 | 39.1 | 94.5 | 78.8 | 47.2 | 36.1 |

## recolouring_by_type

| type | before | after |
|---|---|---|
| protan | 20.6 | 97.5 |
| deutan | 32.3 | 99.4 |
| tritan | 64.3 | 86.8 |

## sensitivity_T

| T | mean_score | good_% |
|---|---|---|
| 10.0 | 78.2 | 52.6 |
| 15.0 | 64.7 | 52.6 |
| 20.0 | 50.0 | 0.0 |

## timing

| condition | mean_seconds |
|---|---|
| JPG q75 | 0.56 |
| PNG transparent | 0.82 |
| PNG white | 0.64 |
| non-chart image | 0.09 |
