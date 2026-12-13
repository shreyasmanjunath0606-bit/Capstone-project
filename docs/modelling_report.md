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
