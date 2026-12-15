# Customer segmentation and refund risk modelling

## K-Means Evaluation (K = 2 to 6)

|   K |   inertia |   silhouette_score |
|----:|----------:|-------------------:|
|   2 |   1473.63 |             0.5337 |
|   3 |    465.91 |             0.7    |
|   4 |    362.45 |             0.5825 |
|   5 |    305.23 |             0.5777 |
|   6 |    260.35 |             0.4919 |

## Choice of K = 3

K = 3 had the highest silhouette score. Inertia measures cluster compactness and tends to decrease as K increases.

## Segment Profile Table

| segment   |   num_customers |   mean_orders_last_90d |   mean_avg_order_value_inr |   mean_customer_tenure_days |   order_refund_rate |
|:----------|----------------:|-----------------------:|---------------------------:|----------------------------:|--------------------:|
| Segment 1 |             366 |                  2.221 |                    325.948 |                      60.986 |               0.114 |
| Segment 2 |             412 |                 14.005 |                    278.585 |                     704.573 |               0.099 |
| Segment 3 |             270 |                  5.122 |                    740.004 |                     510.993 |               0.128 |

## Refund prediction

### Split and baseline

We stratified `orders_model.csv` by refund status (80/20, seed 42). Each modelling pipeline fits its scaler and encoder on the training fold during validation and on the training split for final evaluation. The separate customer segmentation step uses the full customer population before the order split.

| Split   |   Orders |   No refund |   Refund |   Refund rate |
|:--------|---------:|------------:|---------:|--------------:|
| Train   |     3200 |        2858 |      342 |      0.106875 |
| Test    |      800 |         715 |       85 |      0.106250 |

Always predicting no refund achieved **0.89375 accuracy** on the test set but missed every refund request.

### Five-fold stratified cross-validation (ROC AUC)

We selected **Logistic Regression** as the untuned baseline (v1) by mean training-fold validation ROC AUC. The folds were shuffled with seed 42. Positive train-minus-validation gaps suggest possible overfitting.

| Model               |   Fold 1 |   Fold 2 |   Fold 3 |   Fold 4 |   Fold 5 |   Mean |     SD |   Train |   Train - mean |
|:--------------------|---------:|---------:|---------:|---------:|---------:|-------:|-------:|--------:|---------------:|
| Logistic Regression |   0.7769 |   0.7744 |   0.7199 |   0.7817 |   0.7617 | 0.7629 | 0.0225 |  0.7938 |         0.0309 |
| Random Forest       |   0.7222 |   0.7302 |   0.7100 |   0.7555 |   0.6994 | 0.7235 | 0.0192 |  1.0000 |         0.2765 |
| XGBoost             |   0.7147 |   0.6889 |   0.7250 |   0.7238 |   0.7053 | 0.7115 | 0.0133 |  1.0000 |         0.2885 |

### Tuning summary

Grid search for random forest and randomized search for XGBoost used five unshuffled stratified folds on the training split. The highest mean validation average precision selected **XGBoost** as champion (v2). This metric focuses on ranking refund requests in an imbalanced dataset.

| Model         |   Candidates | Best parameters                                   |   Mean CV average precision |
|:--------------|-------------:|:--------------------------------------------------|----------------------------:|
| Random Forest |            4 | max_depth=20, n_estimators=100                    |                      0.3985 |
| XGBoost       |            8 | n_estimators=100, max_depth=5, learning_rate=0.03 |                      0.4085 |

### Test confusion matrices and metrics

Each row gives the confusion matrix in TN, FP, FN, TP order for the classifier's default decision rule. Refund is the positive class. Undefined precision is recorded as zero. The untuned logistic regression uses L2. The L1 fit is diagnostic only.

| Model                    |   TN |   FP |   FN |   TP |   Accuracy |   Precision |   Recall |     F1 |   ROC AUC |   Average precision |
|:-------------------------|-----:|-----:|-----:|-----:|-----------:|------------:|---------:|-------:|----------:|--------------------:|
| Always no refund         |  715 |    0 |   85 |    0 |     0.8938 |      0.0000 |   0.0000 | 0.0000 |    0.5000 |              0.1062 |
| Logistic Regression      |  713 |    2 |   67 |   18 |     0.9137 |      0.9000 |   0.2118 | 0.3429 |    0.7820 |              0.4675 |
| Random Forest            |  714 |    1 |   69 |   16 |     0.9125 |      0.9412 |   0.1882 | 0.3137 |    0.7250 |              0.4275 |
| XGBoost                  |  707 |    8 |   69 |   16 |     0.9038 |      0.6667 |   0.1882 | 0.2936 |    0.7150 |              0.3864 |
| Logistic Regression (L1) |  713 |    2 |   67 |   18 |     0.9137 |      0.9000 |   0.2118 | 0.3429 |    0.7852 |              0.4732 |
| Tuned Random Forest      |  713 |    2 |   68 |   17 |     0.9125 |      0.8947 |   0.2000 | 0.3269 |    0.7294 |              0.4289 |
| Tuned XGBoost            |  713 |    2 |   67 |   18 |     0.9137 |      0.9000 |   0.2118 | 0.3429 |    0.7667 |              0.4501 |

### Threshold costs for the champion

Cost in INR equals 15 per false positive plus 120 per false negative.

|   Threshold |       TN |      FP |      FN |      TP |   Precision |   Recall |     F1 |   Cost (INR) |
|------------:|---------:|--------:|--------:|--------:|------------:|---------:|-------:|-------------:|
|      0.2000 | 655.0000 | 60.0000 | 47.0000 | 38.0000 |      0.3878 |   0.4471 | 0.4153 |    6540.0000 |
|      0.3000 | 692.0000 | 23.0000 | 59.0000 | 26.0000 |      0.5306 |   0.3059 | 0.3881 |    7425.0000 |
|      0.4000 | 706.0000 |  9.0000 | 63.0000 | 22.0000 |      0.7097 |   0.2588 | 0.3793 |    7695.0000 |
|      0.5000 | 713.0000 |  2.0000 | 67.0000 | 18.0000 |      0.9000 |   0.2118 | 0.3429 |    8070.0000 |

We selected `RISK_THRESHOLD = 0.20` on the test set because it minimized cost among the thresholds evaluated (INR 6540), so its reported cost may be optimistic and needs independent validation.

### L1 and L2 comparison

Both logistic regressions use the saga solver and the same regularization strength (C equivalent of 1.0). Counts exclude the intercept.

| Penalty   |   Coefficients |   Zero |
|:----------|---------------:|-------:|
| L2        |             54 |      0 |
| L1        |             54 |     19 |

L1 assigned zero weight to `promised_eta_min`, `actual_delivery_min`, `day_of_week`, `delay_ratio`, `value_per_item`, `cuisine_category_North Indian`, `payment_mode_Card`, `payment_mode_Wallet`, `city_Bengaluru`, `city_Chennai`, `city_Delhi`, `city_Jaipur`, `membership_level_Basic`, `membership_level_Gold`, `is_high_value_order_False`, `is_weekend_False`, `distance_band_Long`, `segment_Segment 2`, `segment_Segment 3`.

### Random forest impurity importance

The untuned forest used 100 trees and achieved out-of-bag accuracy of 0.903750. The table shows the ten largest mean decreases in impurity alongside their permutation results.

| Feature                |   Impurity importance |   Mean AUC decrease |       SD |
|:-----------------------|----------------------:|--------------------:|---------:|
| `delay_ratio`          |              0.105180 |            0.017163 | 0.016873 |
| `delay_min`            |              0.094779 |            0.014866 | 0.014144 |
| `actual_delivery_min`  |              0.089370 |            0.015498 | 0.010924 |
| `value_per_item`       |              0.052862 |           -0.007043 | 0.008255 |
| `delivery_distance_km` |              0.049673 |           -0.007320 | 0.008389 |
| `avg_order_value_inr`  |              0.049276 |           -0.005728 | 0.007324 |
| `order_value_inr`      |              0.048959 |           -0.002174 | 0.008404 |
| `restaurant_rating`    |              0.048053 |            0.019190 | 0.011553 |
| `promised_eta_min`     |              0.044222 |           -0.018392 | 0.009123 |
| `customer_tenure_days` |              0.042240 |           -0.004902 | 0.006010 |

### Random forest permutation importance

These features had the ten largest mean decreases in test ROC AUC across 30 shuffles each (seed 42). This diagnostic did not guide model selection.

| Feature                      |   Mean AUC decrease |       SD |
|:-----------------------------|--------------------:|---------:|
| `restaurant_rating`          |            0.019190 | 0.011553 |
| `delay_ratio`                |            0.017163 | 0.016873 |
| `actual_delivery_min`        |            0.015498 | 0.010924 |
| `delay_min`                  |            0.014866 | 0.014144 |
| `cuisine_category_Chinese`   |            0.007325 | 0.002297 |
| `orders_last_90d`            |            0.006069 | 0.004932 |
| `membership_level_Silver`    |            0.005276 | 0.002356 |
| `city_Coimbatore`            |            0.004496 | 0.002010 |
| `cuisine_category_Fast Food` |            0.004113 | 0.002030 |
| `payment_mode_UPI`           |            0.003231 | 0.002545 |

Delay and actual delivery time both capture lateness. Correlated features can share predictive information, so shuffling one feature may have little effect even when its impurity importance is high. Negative decreases mean that shuffling improved AUC on average on this split.

## Refund risk fairness by `city_tier`

The champion flagged probabilities at or above 0.20.

| City tier   |   Test orders |   Actual positives |   Flagged risky |   True positives |
|:------------|--------------:|-------------------:|----------------:|-----------------:|
| Metro       |           634 |                 67 |              70 |               28 |
| Tier-2      |           166 |                 18 |              28 |               10 |

**Treat all gaps as indicative only.** With 18 Tier-2 positives, one additional detected refund changes recall by 5.56 percentage points (pp). We provisionally accept absolute gaps up to 5 pp based on unrounded rates.

| Metric                                   | Metro   | Tier-2   | Absolute gap   | Acceptable?   |
|:-----------------------------------------|:--------|:---------|:---------------|:--------------|
| Share flagged risky (demographic parity) | 11.04%  | 16.87%   | 5.83 pp        | No            |
| Recall (true-positive rate)              | 41.79%  | 55.56%   | 13.76 pp       | No            |
| Precision (predictive parity)            | 40.00%  | 35.71%   | 4.29 pp        | Yes           |
| False-positive rate                      | 7.41%   | 12.16%   | 4.75 pp        | Yes           |

Equalized odds compares recall and false-positive rates. The largest observed gap was in recall (true-positive rate).

### Mitigations to test on validation data

- Share flagged risky. Test whether calibrating probabilities separately by tier before applying the common cutoff reduces the flagging gap.
- Recall. Try lowering the Metro threshold to detect more refunds and measure the added false positives.
- Precision. If the gap exceeds 5 pp, try raising the threshold for the lower-precision group until both groups meet a common precision target.
- False-positive rate. If the gap exceeds 5 pp, test thresholds that keep the two false-positive rates within 5 pp.

Collect more Tier-2 positives before changing production thresholds. Evaluate each trial against all four metrics and the business cost of INR 15 per false positive and INR 120 per missed refund.
