# V28 generated tables


## Normalization robustness

| block   | normalization   | rule           | candidate   |   test_mean |   test_regret_oracle |   test_gain_scalar |   rank_rho |    rank_p |
|:--------|:----------------|:---------------|:------------|------------:|---------------------:|-------------------:|-----------:|----------:|
| indep8  | ratio           | mean_min       | pool_2      |    13194    |              492.219 |           1521.55  |   0.564835 | 0.0353302 |
| indep8  | ratio           | cvar           | pool_2      |    13194    |              492.219 |           1521.55  |   0.564835 | 0.0353302 |
| indep8  | ratio           | mean_regret    | pool_2      |    13194    |              492.219 |           1521.55  |   0.564835 | 0.0353302 |
| indep8  | ratio           | max_regret     | pool_4      |     9700.22 |             3986.04  |          -1972.27  |   0.564835 | 0.0353302 |
| indep8  | ratio           | paired         | pool_2      |    13194    |              492.219 |           1521.55  |   0.564835 | 0.0353302 |
| indep8  | ratio           | paired_minimax | pool_11     |    12669    |             1017.29  |            996.479 |   0.564835 | 0.0353302 |
| indep8  | gain_floor      | mean_min       | pool_2      |    13194    |              492.219 |           1521.55  |   0.564835 | 0.0353302 |
| indep8  | gain_floor      | cvar           | pool_2      |    13194    |              492.219 |           1521.55  |   0.564835 | 0.0353302 |
| indep8  | gain_floor      | mean_regret    | pool_2      |    13194    |              492.219 |           1521.55  |   0.564835 | 0.0353302 |
| indep8  | gain_floor      | max_regret     | pool_4      |     9700.22 |             3986.04  |          -1972.27  |   0.564835 | 0.0353302 |
| indep8  | gain_floor      | paired         | pool_2      |    13194    |              492.219 |           1521.55  |   0.564835 | 0.0353302 |
| indep8  | gain_floor      | paired_minimax | pool_11     |    12669    |             1017.29  |            996.479 |   0.564835 | 0.0353302 |
| indep8  | gain_median     | mean_min       | pool_11     |    12669    |             1017.29  |            996.479 |   0.164835 | 0.573346  |
| indep8  | gain_median     | cvar           | pool_11     |    12669    |             1017.29  |            996.479 |   0.164835 | 0.573346  |
| indep8  | gain_median     | mean_regret    | pool_11     |    12669    |             1017.29  |            996.479 |   0.164835 | 0.573346  |
| indep8  | gain_median     | max_regret     | pool_11     |    12669    |             1017.29  |            996.479 |   0.164835 | 0.573346  |
| indep8  | gain_median     | paired         | pool_11     |    12669    |             1017.29  |            996.479 |   0.164835 | 0.573346  |
| indep8  | gain_median     | paired_minimax | pool_11     |    12669    |             1017.29  |            996.479 |   0.164835 | 0.573346  |
| indep8  | log_ratio       | mean_min       | pool_11     |    12669    |             1017.29  |            996.479 |   0.446154 | 0.109807  |
| indep8  | log_ratio       | cvar           | pool_11     |    12669    |             1017.29  |            996.479 |   0.446154 | 0.109807  |
| indep8  | log_ratio       | mean_regret    | pool_9      |    13049.5  |              636.787 |           1376.98  |   0.446154 | 0.109807  |
| indep8  | log_ratio       | max_regret     | pool_10     |    12947.6  |              738.704 |           1275.06  |   0.446154 | 0.109807  |
| indep8  | log_ratio       | paired         | pool_11     |    12669    |             1017.29  |            996.479 |   0.446154 | 0.109807  |
| indep8  | log_ratio       | paired_minimax | pool_11     |    12669    |             1017.29  |            996.479 |   0.446154 | 0.109807  |

## Ten-event selection

| block   | family     | rule            | candidate   |   validation_score |   test_mean |   test_min |   test_regret_oracle |   test_regret_scalar |
|:--------|:-----------|:----------------|:------------|-------------------:|------------:|-----------:|---------------------:|---------------------:|
| indep10 | raw        | mean_min        | pool_11     |       62244.8      |    12669    |    256.061 |             1017.29  |             -996.479 |
| indep10 | raw        | cvar            | pool_11     |       72260.5      |    12669    |    256.061 |             1017.29  |             -996.479 |
| indep10 | raw        | minimax_regret  | pool_11     |      -25372.6      |    12669    |    256.061 |             1017.29  |             -996.479 |
| indep10 | raw        | paired          | pool_11     |       -7599.88     |    12669    |    256.061 |             1017.29  |             -996.479 |
| indep10 | raw        | paired_minimax  | pool_11     |      -37785.5      |    12669    |    256.061 |             1017.29  |             -996.479 |
| indep10 | normalized | mean_min        | pool_2      |           1.55534  |    13194    |    256.061 |              492.219 |            -1521.55  |
| indep10 | normalized | cvar            | pool_2      |           1.83935  |    13194    |    256.061 |              492.219 |            -1521.55  |
| indep10 | normalized | mean_regret     | pool_2      |          -0.172025 |    13194    |    256.061 |              492.219 |            -1521.55  |
| indep10 | normalized | max_regret      | pool_4      |          -0.623844 |     9700.22 |    256.061 |             3986.04  |             1972.27  |
| indep10 | normalized | paired          | pool_2      |           0.339347 |    13194    |    256.061 |              492.219 |            -1521.55  |
| indep10 | normalized | paired_minimax  | pool_11     |          -0.30665  |    12669    |    256.061 |             1017.29  |             -996.479 |
| indep10 | normalized | mixture_matched | pool_2      |           1.83935  |    13194    |    256.061 |              492.219 |            -1521.55  |

## Ten-event leave-one-out

| block   | rule           | heldout                       | candidate   |   test_mean |   test_regret_oracle |   test_regret_scalar |
|:--------|:---------------|:------------------------------|:------------|------------:|---------------------:|---------------------:|
| indep10 | mean_regret    | v27_val_2024_01_long_moderate | pool_2      |     13194   |              492.219 |            -1521.55  |
| indep10 | mean_regret    | v27_val_2024_02_cluster       | pool_2      |     13194   |              492.219 |            -1521.55  |
| indep10 | mean_regret    | v27_val_2024_05_long_highopp  | pool_2      |     13194   |              492.219 |            -1521.55  |
| indep10 | mean_regret    | v27_val_2024_06_calm          | pool_2      |     13194   |              492.219 |            -1521.55  |
| indep10 | mean_regret    | v27_val_2024_08_highopp       | pool_2      |     13194   |              492.219 |            -1521.55  |
| indep10 | mean_regret    | v27_val_2024_09_single15k     | pool_2      |     13194   |              492.219 |            -1521.55  |
| indep10 | mean_regret    | v27_val_2024_11_long          | pool_2      |     13194   |              492.219 |            -1521.55  |
| indep10 | mean_regret    | v27_val_2024_12_short         | pool_2      |     13194   |              492.219 |            -1521.55  |
| indep10 | mean_regret    | v27_val_2025_03_cluster       | pool_2      |     13194   |              492.219 |            -1521.55  |
| indep10 | mean_regret    | v27_val_2025_05_long          | pool_2      |     13194   |              492.219 |            -1521.55  |
| indep10 | paired_minimax | v27_val_2024_01_long_moderate | pool_11     |     12669   |             1017.29  |             -996.479 |
| indep10 | paired_minimax | v27_val_2024_02_cluster       | pool_11     |     12669   |             1017.29  |             -996.479 |
| indep10 | paired_minimax | v27_val_2024_05_long_highopp  | pool_11     |     12669   |             1017.29  |             -996.479 |
| indep10 | paired_minimax | v27_val_2024_06_calm          | pool_11     |     12669   |             1017.29  |             -996.479 |
| indep10 | paired_minimax | v27_val_2024_08_highopp       | pool_11     |     12669   |             1017.29  |             -996.479 |
| indep10 | paired_minimax | v27_val_2024_09_single15k     | pool_11     |     12669   |             1017.29  |             -996.479 |
| indep10 | paired_minimax | v27_val_2024_11_long          | pool_11     |     12669   |             1017.29  |             -996.479 |
| indep10 | paired_minimax | v27_val_2024_12_short         | pool_11     |     12669   |             1017.29  |             -996.479 |
| indep10 | paired_minimax | v27_val_2025_03_cluster       | pool_11     |     12669   |             1017.29  |             -996.479 |
| indep10 | paired_minimax | v27_val_2025_05_long          | pool_11     |     12669   |             1017.29  |             -996.479 |
| indep10 | mean_min       | v27_val_2024_01_long_moderate | pool_2      |     13194   |              492.219 |            -1521.55  |
| indep10 | mean_min       | v27_val_2024_02_cluster       | pool_2      |     13194   |              492.219 |            -1521.55  |
| indep10 | mean_min       | v27_val_2024_05_long_highopp  | pool_2      |     13194   |              492.219 |            -1521.55  |
| indep10 | mean_min       | v27_val_2024_06_calm          | pool_9      |     13049.5 |              636.787 |            -1376.98  |
| indep10 | mean_min       | v27_val_2024_08_highopp       | pool_2      |     13194   |              492.219 |            -1521.55  |

## Ten-event bootstrap

| block   | rule           | selection_counts                                                                                                                                                                                                               |   test_mean_p05 |   test_mean_p50 |   test_mean_p95 |
|:--------|:---------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|----------------:|----------------:|----------------:|
| indep10 | mean_min       | {'pool_0': 0.054, 'pool_1': 0.019, 'pool_10': 0.004, 'pool_11': 0.2675, 'pool_12': 0.001, 'pool_13_consensus': 0.0075, 'pool_2': 0.537, 'pool_3': 0.007, 'pool_6': 0.0035, 'pool_7': 0.002, 'pool_8': 0.019, 'pool_9': 0.0785} |         11215.2 |           13194 |           13194 |
| indep10 | paired_minimax | {'pool_0': 0.003, 'pool_10': 0.0205, 'pool_11': 0.959, 'pool_12': 0.0175}                                                                                                                                                      |         12669   |           12669 |           12669 |

## DASS vs baselines

| design        |   size |   n |   test_mean |   test_p05 |   test_p50 |   test_p95 |   dass_mean |   dass_max | top_candidate   |   top_frequency |   rank_rho_mean |
|:--------------|-------:|----:|------------:|-----------:|-----------:|-----------:|------------:|-----------:|:----------------|----------------:|----------------:|
| chronological |      6 |   1 |     13194   |   13194    |    13194   |    13194   |   0.0345037 |  0.0345037 | pool_2          |        1        |        0.846154 |
| chronological |      8 |   1 |     13194   |   13194    |    13194   |    13194   |   0.0599622 |  0.0599622 | pool_2          |        1        |        0.753846 |
| dass          |      6 | 124 |     12693.9 |   11215.2  |    13194   |    13194   |   0.0457846 |  0.0599622 | pool_2          |        0.685484 |        0.535555 |
| dass          |      8 |  36 |     13155.4 |   13049.5  |    13194   |    13194   |   0.0545288 |  0.0599622 | pool_2          |        0.805556 |        0.644567 |
| random        |      6 | 200 |     12619.4 |    7048.77 |    13194   |    13194   |   0.0431846 |  0.0599622 | pool_2          |        0.65     |        0.563846 |
| random        |      8 | 200 |     13152.9 |   13049.5  |    13194   |    13194   |   0.0536079 |  0.0599622 | pool_2          |        0.755    |        0.645758 |
| regime        |      6 |   1 |     13049.5 |   13049.5  |    13049.5 |    13049.5 |   0.0356556 |  0.0356556 | pool_9          |        1        |        0.815385 |
| regime        |      8 |   1 |     13049.5 |   13049.5  |    13049.5 |    13049.5 |   0.0356556 |  0.0356556 | pool_9          |        1        |        0.824176 |
| severity      |      6 |   1 |     12669   |   12669    |    12669   |    12669   |   0.0356556 |  0.0356556 | pool_11         |        1        |        0.626374 |
| severity      |      8 |   1 |     12669   |   12669    |    12669   |    12669   |   0.0356556 |  0.0356556 | pool_11         |        1        |        0.705495 |
