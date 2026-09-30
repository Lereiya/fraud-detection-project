# Pipeline Architecture

## What the pipeline does

Takes raw transaction records and produces a trained fraud detection model.
Five stages, run in order. Each stage is a separate container.

validate → feature-eng → train → evaluate → export

## The stages

1. validate (`src/validate_data.py`)
Quick sanity check on the raw CSV before anything expensive runs.
Confirms the required columns exist, no nulls in key fields, and the
fraud rate is in a plausible range. Fails fast if data looks wrong.

2. feature-eng (`src/feature_engineering.py`)
Builds the 36 model features. This module is imported by *both* training
and inference — one source of truth so they can't drift apart.

3. train (`src/train_model.py`)
Splits the data 80/20 (stratified), applies SMOTE to the training half
only, fits XGBoost with the hyperparameters we tuned in the notebook.

4. evaluate (`src/evaluate_model.py`)
Loads the saved model, scores the held-out 20%, and writes the metrics
to `models/eval_metrics.json`. Downstream tools can read that file to
alert if AUC drops.

5. export (`src/export_model.py`)
Packages the model + scaler + feature schema + a metadata JSON
(version, training timestamp, metrics snapshot) for deployment.

## Design choices

Data stays out of the image. The Docker image is code-only. Data is
mounted at runtime. Keeps the image small and lets us version code and
data independently.

Pinned dependencies. `dockerfiles/requirements.txt` pins exact
versions. We hit a version clash early on — the local env runs Python
3.14 but our first base image was 3.11, which couldn't satisfy the
pinned numpy/pandas versions. Switched to a matching base image and
it works.

No retry on train in Argo. Training is deterministic with a fixed
seed. If it fails, retrying just fails the same way and wastes cluster
time. Everything else retries on failure.

SMOTE after the split. Doing it before would leak synthetic samples
into validation and inflate the reported AUC.

## Known limitations

SMOTE leakage in cross-validation. GridSearch reported AUC 0.9996
but the real holdout AUC is 0.9885. That gap is a sign of mild leakage 
synthetic samples from SMOTE appear in both train and validation folds
during CV. Time-based splits would fix this.

Frequency features use train+test combined.`device_transaction_count`,
`sender_transaction_count`, and `receiver_transaction_count` are computed
on the concatenated dataset. Fine for batch scoring, but a real-time
system would need to use only past data.

No drift detection. If the input distribution changes, the pipeline
won't notice. A production version should log feature statistics per run
and alert on drift.

No retraining schedule. Currently manual. A CronWorkflow would
trigger weekly retraining on fresh data.

## What I'd add next

- Time-based train/test split instead of random
- Great Expectations or Pandera for schema validation (currently hand-rolled)
- MLflow for experiment tracking instead of hardcoded params
- Shadow deployment: run new model alongside old, compare metrics before promoting