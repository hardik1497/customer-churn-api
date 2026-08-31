# Customer Churn Prediction API

This project contains a real-time HTTP API and a batch scoring script for a customer churn prediction model.

## Setup Instructions

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the API server**:
   From the project root:
   ```bash
   python -m app.main
   ```
   The API will be available at `http://localhost:8000`.

3. **Run Batch Scoring**:
   ```bash
   python batch.py --input test_data/all_customers.csv
   ```
   The results will be saved in `scored_customers.csv` and logs will be written to `logs/batch_log.txt`.

## Maintenance Plan

### Retraining
**When and how to retrain:**
The model should be retrained periodically on a scheduled basis (e.g., quarterly) to adapt to shifting user behaviors. Additionally, retraining should be triggered automatically if drift metrics (monitored in the logs) show a significant drop in accuracy below a pre-defined threshold (e.g., 5%). Retraining involves fetching the latest historical data, running it through the standard preprocessing pipeline, tuning hyperparameters using cross-validation, and producing updated `model.pkl` and `transformer.pkl` artifacts.

### Drift detection
**How to monitor for data or model drift:**
Data drift can be detected by monitoring the statistical distribution of key input features over time and comparing them against the training baseline using statistical tests (e.g., Kolmogorov-Smirnov test). Concept drift (model drift) should be monitored by comparing model predictions with actual outcomes (when churn labels become available at the end of billing cycles). Both the `predict` endpoint and batch jobs should log prediction probabilities so we can alert on significant shifts in average churn probability.

### Versioning
**Strategy for model and pipeline updates:**
Models, transformers, and the codebase will be versioned together using Git and DVC (Data Version Control) or a model registry like MLflow. The API will use semantic versioning (e.g., `/v1/predict`) to ensure backward compatibility. When a new model is deployed, it will initially run in "shadow mode" to compare predictions with the live model without affecting business logic, followed by an A/B test rollout before full deployment.
