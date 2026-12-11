## Exploratory Data Analysis Findings

```text
ORDER_VALUE_INR :
MINIMUM:95.0
Q1:244.75
MEDIAN:312.0
Q3:430.0
MAXIMUM:8874.0
OUTLIERS COUNT:421

DELIVERY_DISTANCE_KM :
MINIMUM:0.4
Q1:2.4
MEDIAN:3.7
Q3:5.4
MAXIMUM:14.0
OUTLIERS COUNT:106

ACTUAL_DELIVERY_MIN :
MINIMUM:13.0
Q1:39.0
MEDIAN:49.0
Q3:59.0
MAXIMUM:290.0
OUTLIERS COUNT:108

RESTAURANT_RATING :
MINIMUM:2.5
Q1:3.7
MEDIAN:4.1
Q3:4.4
MAXIMUM:5.0
OUTLIERS COUNT:13

The order_value_inr is highly skewed towards the left because the mean and the quantiles are much less than the maximum value.
```

## Correlation Analysis

```text
                      refund_requested
actual_delivery_min           0.334324
restaurant_rating             0.120365
order_hour                    0.076916
items_count                   0.051157
orders_last_90d               0.033670
avg_order_value_inr           0.033371
delivery_distance_km          0.019707
promised_eta_min              0.017014
customer_tenure_days          0.015389
customer_age                  0.006183
order_value_inr               0.000405
```

## Refund Rate Analysis

```text
city_tier  payment_mode      weather
Metro      Card              Clear     10.23%
                             Rain      10.40%
           Cash on Delivery  Clear      9.91%
                             Rain      21.10%
           UPI               Clear      8.41%
                             Rain      12.46%
           Wallet            Clear     11.24%
                             Rain      10.00%
Tier-2     Card              Clear     12.59%
                             Rain      17.24%
           Cash on Delivery  Clear     11.65%
                             Rain      13.33%
           UPI               Clear     12.26%
                             Rain      18.29%
           Wallet            Clear      8.43%
                             Rain      35.29%
```

