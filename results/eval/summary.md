# Evaluation summary

```
Images evaluated            : 414  (crashes: 0)
Gate accuracy (3 classes)   : 99.3%
Final verdict accuracy      : 93.2%
Gate recall per class       : non_chart 78.6%, unsupported 100.0%, supported 100.0%
Right number of colours     : JPG q50 25.5%, JPG q75 46.2%, JPG q95 55.8%, PNG transparent 100.0%, PNG white 97.5%
Score: bad palette < good   : 98.8%  (80 pairs)
Non-charts accepted as charts: 2 of 14
Recoloured charts now good  : 54.3%  (mean 40.7 -> 85.7)
```

## gate_confusion

| expected \ gate says | NON_CHART | CHART_UNSUPPORTED | CHART_SUPPORTED |
|---|---|---|---|
| NON_CHART | 11 | 1 | 2 |
| CHART_UNSUPPORTED | 0 | 40 | 0 |
| CHART_SUPPORTED | 0 | 0 | 360 |

## gate_recall

| class | n | recall_% |
|---|---|---|
| NON_CHART | 14 | 78.6 |
| CHART_UNSUPPORTED | 40 | 100.0 |
| CHART_SUPPORTED | 360 | 100.0 |

## non_chart_outcomes

| final verdict | n |
|---|---|
| NON_CHART | 11 |
| CHART_SUPPORTED | 2 |
| CHART_UNSUPPORTED | 1 |

## accuracy_by_condition

| condition | n | gate_acc | final_acc | crashes |
|---|---|---|---|---|
| JPG q50 | 60 | 100.0 | 85.0 | 0 |
| JPG q75 | 60 | 100.0 | 86.7 | 0 |
| JPG q95 | 60 | 100.0 | 86.7 | 0 |
| PNG transparent | 60 | 100.0 | 100.0 | 0 |
| PNG white | 160 | 100.0 | 100.0 | 0 |
| non-chart image | 14 | 78.6 | 78.6 | 0 |

## accuracy_by_chart_type

| chart_type | n | final_acc |
|---|---|---|
| bar | 48 | 100.0 |
| heatmap | 12 | 100.0 |
| line | 48 | 100.0 |
| pie | 36 | 100.0 |
| scatter | 40 | 100.0 |
| stacked_bar | 36 | 100.0 |

## accuracy_by_library

| library | n | final_acc |
|---|---|---|
| matplotlib | 110 | 100.0 |
| seaborn | 110 | 100.0 |

## extraction

| condition | n | k_correct | mean_matched_dE |
|---|---|---|---|
| JPG q50 | 51 | 25.5 | 6.21 |
| JPG q75 | 52 | 46.2 | 3.41 |
| JPG q95 | 52 | 55.8 | 2.32 |
| PNG transparent | 60 | 100.0 | 0.19 |
| PNG white | 120 | 97.5 | 0.11 |

## score_by_palette

| palette_name | expected_quality | n | score_true | score_found |
|---|---|---|---|---|
| pastel | bad | 20 | 30.3 | 29.2 |
| tab10 | mixed | 20 | 40.2 | 40.2 |
| red_green | bad | 20 | 53.8 | 54.2 |
| okabe_ito | good | 20 | 85.7 | 83.1 |
| rainbow_jet | mixed | 20 | 87.9 | 88.3 |
| viridis | good | 20 | 90.2 | 90.0 |

## score_order

| bad_vs_good_pairs | bad_below_good_% | mean_abs_diff_found_vs_true |
|---|---|---|
| 80.0 | 98.8 | 1.0 |

## recolouring

| n_recoloured | mean_before | mean_after_proposed | mean_after_rescored | rescored_good_% | categories_preserved_% |
|---|---|---|---|---|---|
| 184.0 | 40.7 | 90.4 | 85.7 | 54.3 | 50.0 |

## recolouring_by_type

| type | before | after |
|---|---|---|
| protan | 24.6 | 95.3 |
| deutan | 33.2 | 96.7 |
| tritan | 64.2 | 79.4 |

## sensitivity_T

| T | mean_score | good_% |
|---|---|---|
| 10.0 | 75.1 | 46.3 |
| 15.0 | 61.3 | 42.4 |
| 20.0 | 47.7 | 2.7 |

## timing

| condition | mean_seconds |
|---|---|
| JPG q50 | 1.03 |
| JPG q75 | 1.01 |
| JPG q95 | 0.96 |
| PNG transparent | 1.07 |
| PNG white | 2.0 |
| non-chart image | 0.14 |
