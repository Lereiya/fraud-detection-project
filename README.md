# Mobile Money Fraud Detection

Fraud detection pipeline for a mobile money platform. 

## What's here

| Folder | Contents |
|--------|----------|
| `notebooks/` | EDA, feature engineering, model development |
| `src/` | Pipeline scripts (validate, features, train, evaluate, export) |
| `models/` | Saved model, scaler, schema, metadata |
| `dockerfiles/` | Container build |
| `argo/` | Argo Workflow for orchestration |
| `docs/` | Architecture notes and feature reference |

## Results

Final model: **Tuned XGBoost** — winner after hyperparameter tuning all three models.

| Metric | Value |
|--------|-------|
| **AUC-ROC** | **0.9921** |
| **Precision** | **0.8775** |
| **Recall** | **0.7700** |
| **F1-Score** | **0.8202** |
| **Accuracy** | **0.9865** |

On the held-out 10,000 transactions: **308 frauds caught, 92 missed, 43 false alarms, 9,557 correctly cleared.**

**Tuned model comparison:**

| Model | AUC | Precision | Recall | F1 |
|-------|-----|-----------|--------|-----|
| **XGBoost** | **0.9921** | **0.8775** | **0.7700** | **0.8202** |
| Random Forest | 0.9855 | 0.6803 | 0.7500 | 0.7134 |
| Logistic Regression | 0.9421 | 0.4964 | 0.6800 | 0.5738 |

All three were tuned with GridSearchCV on identical data. XGBoost won every metric, including the recall and FN metrics prioritized during review.

**Note on accuracy:** only ~4% of transactions are fraudulent, so accuracy is misleading. AUC-ROC and F1 were the focus.

## Run it locally

```bash
conda env create -f environment.yml
conda activate fraud_env

python -m src.validate_data
python -m src.train_model
python -m src.evaluate_model
python -m src.export_model