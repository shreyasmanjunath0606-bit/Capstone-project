# Customer Segmentation Modelling Report

## K-Means Evaluation (K = 2 to 6)

|   K |   inertia |   silhouette_score |
|----:|----------:|-------------------:|
|   2 |   1473.63 |             0.5337 |
|   3 |    465.91 |             0.7    |
|   4 |    362.45 |             0.5825 |
|   5 |    305.23 |             0.5777 |
|   6 |    260.35 |             0.4919 |

## Choice of K = 3

K = 3 was selected because it has the highest silhouette score among the tested values, indicating the strongest separation and cohesion. Inertia was also compared to assess how compact the clusters are as K increases; because inertia always decreases with more clusters, it was considered alongside silhouette rather than used alone.

## Segment Profile Table

| segment   |   num_customers |   mean_orders_last_90d |   mean_avg_order_value_inr |   mean_customer_tenure_days |   order_refund_rate |
|:----------|----------------:|-----------------------:|---------------------------:|----------------------------:|--------------------:|
| Segment 1 |             366 |                  2.221 |                    325.948 |                      60.986 |               0.114 |
| Segment 2 |             412 |                 14.005 |                    278.585 |                     704.573 |               0.099 |
| Segment 3 |             270 |                  5.122 |                    740.004 |                     510.993 |               0.128 |

## Refund prediction diagnostics

The models use the same stratified 80/20 split of `orders_model.csv` with seed 42. Both logistic regressions use the same training-fitted standardization and one-hot encoding, the `saga` solver, and a regularization strength equivalent to `C=1.0` (`alpha=1.0` in scikit-learn 1.10).

| Penalty | Exactly zero coefficients (intercept excluded) |
|:--------|-----------------------------------------------:|
| L2 | 0 of 54 |
| L1 | 19 of 54 |

L1 zeroed `promised_eta_min`, `actual_delivery_min`, `day_of_week`, `delay_ratio`, `value_per_item`, `cuisine_category_North Indian`, `payment_mode_Card`, `payment_mode_Wallet`, `city_Bengaluru`, `city_Chennai`, `city_Delhi`, `city_Jaipur`, `membership_level_Basic`, `membership_level_Gold`, `is_high_value_order_False`, `is_weekend_False`, `distance_band_Long`, `segment_Segment 2`, and `segment_Segment 3`. Names for categorical levels refer to individual encoded coefficients.

The baseline 100-tree random forest had an **out-of-bag accuracy of 0.903750 (90.375%)**. The table ranks features by mean decrease in impurity and gives the mean and standard deviation of the held-out ROC AUC decrease over 30 permutations per feature (seed 42). Permutation importance was used only for reporting.

| Feature | Impurity importance | Test ROC AUC decrease (mean) | Test ROC AUC decrease (SD) |
|:--------|--------------------:|------------------------------:|----------------------------:|
| `delay_ratio` | 0.105180 | 0.017163 | 0.016873 |
| `delay_min` | 0.094779 | 0.014866 | 0.014144 |
| `actual_delivery_min` | 0.089370 | 0.015498 | 0.010924 |
| `value_per_item` | 0.052862 | -0.007043 | 0.008255 |
| `delivery_distance_km` | 0.049673 | -0.007320 | 0.008389 |
| `avg_order_value_inr` | 0.049276 | -0.005728 | 0.007324 |
| `order_value_inr` | 0.048959 | -0.002174 | 0.008404 |
| `restaurant_rating` | 0.048053 | 0.019190 | 0.011553 |
| `promised_eta_min` | 0.044222 | -0.018392 | 0.009123 |
| `customer_tenure_days` | 0.042240 | -0.004902 | 0.006010 |

The strong rankings for delay and actual delivery time make business sense because late deliveries can prompt refund requests. Restaurant rating is also plausible because it can reflect consistent food or service quality, and the synthetic data generator explicitly uses both rating and lateness when assigning refund probabilities.

Six features show no positive standalone signal for this fitted forest on the held-out split. Shuffling `value_per_item`, `delivery_distance_km`, `avg_order_value_inr`, `order_value_inr`, `promised_eta_min`, or `customer_tenure_days` improved ROC AUC on average. Correlated features can share signal, and the generator uses promised ETA to compute lateness and includes a small tenure effect, so these results describe each feature’s contribution when shuffled on its own.
