|    | Shape      | Information   |   Duplicates | Missing Values              | Description                                                                 |
|---:|:-----------|:--------------|-------------:|:----------------------------|:----------------------------------------------------------------------------|
|  0 | (4080, 21) |               |           80 | order_id                  0 | order_hour  items_count  ...  avg_order_value_inr  refund_requested         |
|    |            |               |              | customer_id               0 | count  4080.000000  4080.000000  ...          4080.000000       4080.000000 |
|    |            |               |              | order_date                0 | mean     17.283333     3.589216  ...           370.720343          0.106863 |
|    |            |               |              | order_hour                0 | std       3.780392     1.583620  ...           184.174252          0.308977 |
|    |            |               |              | city                      0 | min      10.000000     1.000000  ...           156.000000          0.000000 |
|    |            |               |              | city_tier                 0 | 25%      14.000000     2.000000  ...           262.000000          0.000000 |
|    |            |               |              | cuisine_category          0 | 50%      18.000000     3.000000  ...           298.500000          0.000000 |
|    |            |               |              | membership_level          0 | 75%      20.000000     5.000000  ...           355.000000          0.000000 |
|    |            |               |              | payment_mode              0 | max      23.000000     9.000000  ...           963.000000          1.000000 |
|    |            |               |              | weather                   0 |                                                                             |
|    |            |               |              | items_count               0 | [8 rows x 12 columns]                                                       |
|    |            |               |              | order_value_inr           0 |                                                                             |
|    |            |               |              | delivery_distance_km      0 |                                                                             |
|    |            |               |              | promised_eta_min          0 |                                                                             |
|    |            |               |              | actual_delivery_min       0 |                                                                             |
|    |            |               |              | restaurant_rating       169 |                                                                             |
|    |            |               |              | customer_age            195 |                                                                             |
|    |            |               |              | customer_tenure_days      0 |                                                                             |
|    |            |               |              | orders_last_90d           0 |                                                                             |
|    |            |               |              | avg_order_value_inr       0 |                                                                             |
|    |            |               |              | refund_requested          0 |                                                                             |
|    |            |               |              | dtype: int64                |                                                                             |
I used median for restaurant_rating because it is less sensitive to outliers, and mean for customer_age because it provides a better measure of central tendency for the given data.

Deleting the outliers would affect the mean which could lead to a loss of important information and potentially bias the analysis.


The edges are 0 to 7, 7 to 12, and 12 till the end. 
This is considered because till 7 km is considered close, and from 9 to 12, it's like medium distance. After 12 km, that almost takes an hour to travel.

Alphabetical integer encoding would assign Basic = 0, Gold = 1, and Silver = 2, incorrectly placing Silver above Gold. An explicit mapping of Basic = 0, Silver = 1, and Gold = 2 preserves the intended membership hierarchy.

The original `customer_id` and `order_id` columns are retained for later joins, and `refund_requested` is retained as the target; these columns are excluded from model inputs. Scaling is deferred to Part B and fitted only on the training data, so test-set values do not influence the scaling parameters.

As a known simplification, cleaning and segmentation statistics in Parts A and B are computed on all rows by design. This allows test-set information to influence preprocessing, so the overall evaluation is not fully isolated from the test set.
I used median for restaurant_rating because it is less sensitive to outliers, and mean for customer_age because it provides a better measure of central tendency for the given data.Deleting the outliers would affect the mean which could lead to a loss of important information and potentially bias the analysis.
