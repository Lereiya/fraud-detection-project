# Feature Documentation

The model uses **36 features** built from raw transaction records. All of
them are created in `src/feature_engineering.py`, which is imported by
both the training script and the inference path — so there's no
train/serve skew.

## Feature groups

### Temporal (8)

| Feature | Description |
|---------|-------------|
| `hour` | Hour of day, 0–23 |
| `day_of_week` | Day of week, 0=Mon |
| `day_num` | Alias of day_of_week (kept for compatibility) |
| `day_of_month` | Day of month, 1–31 |
| `month` | Month, 1–12 |
| `is_weekend` | 1 if Sat/Sun |
| `is_night` | 1 if hour in [22, 23, 0, 1, 2, 3, 4, 5] |
| `is_midnight` | 1 if hour is 0 or 23 |

EDA showed fraud spikes to ~25% at midnight versus a ~4% baseline.
`is_night` captures a wider window.

### Amount (7)

| Feature | Description |
|---------|-------------|
| `amount` | Raw amount in KES |
| `amount_log` | log1p(amount) — handles the long tail |
| `is_high_amount` | 1 if amount > 10,000 |
| `sender_balance_change` | before − after |
| `receiver_balance_change` | after − before |
| `amount_to_sender_balance_ratio` | amount / (before + 1) |
| `is_account_drained` | 1 if sender_balance_after < 100 |

Fraud averages ~11x the amount of legitimate transactions (29,619 vs
2,560 KES). The balance-change features catch account-takeover patterns
where the sender is wiped out.

### Anomaly (2)

| Feature | Description |
|---------|-------------|
| `negative_balance_flag` | 1 if sender_balance_after < 0 |
| `is_far_from_nairobi` | 1 if distance from Nairobi > 2 degrees |

A negative post-transaction balance is impossible in a real ledger.
Only shows up once in training, but it's a strong signal when present.

### Geographic (3)

| Feature | Description |
|---------|-------------|
| `location_lat` | Latitude |
| `location_lon` | Longitude |
| `distance_from_nairobi` | Euclidean distance from (-1.2921, 36.8219) |

Legit users cluster around Nairobi. Fraud shows up at unusual coordinates.

### Velocity (3)

| Feature | Description |
|---------|-------------|
| `time_since_last_txn_sender` | Seconds since sender's previous txn |
| `time_to_next_txn_sender` | Seconds until sender's next txn |
| `is_rapid_sender` | 1 if time_since_last < 300s |

Rapid-fire transactions from one sender are a strong fraud signal.
First-seen senders get a fill value of 9,999,999 rather than NaN.

### Device & frequency (5)

| Feature | Description |
|---------|-------------|
| `device_transaction_count` | Total transactions from this device |
| `sender_transaction_count` | Total transactions by this sender |
| `receiver_transaction_count` | Total transactions to this receiver |
| `is_new_device` | 1 if device seen ≤ 2 times |

Legit users reuse a device up to ~36 times. Fraudsters cycle devices —
each one usually only appears 3-4 times.

### Transaction type (5)

| Feature | Description |
|---------|-------------|
| `type_send_money` | One-hot encoded |
| `type_pay_bill` | One-hot encoded |
| `type_buy_goods` | One-hot encoded |
| `type_withdraw` | One-hot encoded |
| `type_deposit` | One-hot encoded |

One-hot encoded to avoid implying an order between transaction types.
Deposit has the highest fraud rate (4.50%), pay_bill the lowest (3.71%).

## Top features by importance

From XGBoost gain on the final model:

| Rank | Feature | Importance |
|------|---------|-----------|
| 1 | `receiver_balance_change` | 0.110 |
| 2 | `sender_balance_change` | 0.099 |
| 3 | `is_high_amount` | 0.086 |
| 4 | `distance_from_nairobi` | 0.079 |
| 5 | `hour` | 0.075 |
| 6 | `type_withdraw` | 0.069 |
| 7 | `amount` | 0.062 |
| 8 | `type_deposit` | 0.061 |
| 9 | `device_transaction_count` | 0.043 |
| 10 | `type_pay_bill` | 0.043 |

SHAP analysis in the notebook (§6) shows `distance_from_nairobi` as the
top signal by mean absolute impact — which lines up with the geographic
patterns we saw in EDA.

## Adding a new feature

1. Add the transformation in `src/feature_engineering.py`
2. Re-run `python -m src.train_model`
3. Update the count in this doc and `README.md`
4. If the feature is critical, add a check in `src/validate_data.py`