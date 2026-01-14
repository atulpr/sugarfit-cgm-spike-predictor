# CGM Spike Predictor & Coaching Assistant (MVP)

## Overview
This repository contains an MVP early-warning system that predicts whether a user is likely to experience a glucose spike (≥140 mg/dL) within the next 2 hours using Continuous Glucose Monitor (CGM) data and recent meal information.

In addition to a probabilistic risk score, the system provides a clear, coach-friendly explanation describing the key factors contributing to the predicted risk. The solution prioritizes correct time-series handling, interpretability, and product-oriented explanations.

## How to Run the Service

### Prerequisites
- Python 3.9 or higher
- pip

### Install dependencies
```bash
pip install -r requirements.txt
```

### Generate data and train the model
```bash
python data/generate_synthetic_data.py
python features/label_spikes.py
python features/build_features.py
python model/train.py
```

### Start the API
```bash
python -m uvicorn api.main:app --reload
```

Open API documentation in a browser:
http://127.0.0.1:8000/docs

## Architecture Overview

### End-to-end pipeline
Synthetic CGM and Meal Data
→ Future-aware spike labeling using a 2-hour lookahead window
→ Causal feature engineering using rolling time windows
→ Baseline logistic regression with time-ordered train-test split
→ Rule-based explanation generation
→ FastAPI /predict endpoint

### Core principles
- Strict causality: features are derived only from past data
- Time-aware evaluation: no random data splits
- Interpretability-first modeling

### Design Choices

#### Data
- Synthetic CGM data generated at 15-minute intervals
- Meals modeled as sparse events with post-prandial glucose responses
- Synthetic data chosen to focus on system design rather than data cleaning

#### Labeling
- Binary target: `will_spike`
- Defined as glucose crossing ≥140 mg/dL within the next 2 hours
- Future data used only during labeling, never for feature generation

#### Feature Engineering
- Glucose trends: 30-minute and 60-minute deltas and slope
- Meal context: recent carbohydrate intake and time since last meal
- Temporal context: hour of day
- All features are causal and robust to missing history

#### Model
- Logistic regression baseline model
- Time-ordered 80/20 train-test split
- Chosen for stability and interpretability

#### Explanations
- Deterministic, rule-based explanation layer
- Highlights dominant factors such as recent carb intake and rising glucose trends
- Designed to be understandable by coaches and users

### Trade-offs (MVP Scope)
The following were intentionally excluded to keep the solution focused and robust:
- Deep learning or sequence models (LSTM, Transformers)
- User-level personalization
- Insulin, activity, stress, or sleep signals
- Hyperparameter tuning and class rebalancing
- Black-box explainability tools such as SHAP

These are natural extensions once the core system is validated.

## API Specification

### Endpoint
POST /predict

### Input format
- user_id
- recent_data: list of timestamped glucose and carb entries

### Output format
- will_spike: boolean
- risk_score: float between 0 and 1
- explanation: human-readable reasoning

## Testing Examples

### High-risk scenario
```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "USR_001",
    "recent_data": [
      { "timestamp": "2023-10-01 13:00:00", "glucose": 105, "carbs": 60 },
      { "timestamp": "2023-10-01 13:15:00", "glucose": 120, "carbs": 0 },
      { "timestamp": "2023-10-01 13:30:00", "glucose": 138, "carbs": 0 }
    ]
  }'
```

### Low-risk scenario
```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "USR_001",
    "recent_data": [
      { "timestamp": "2023-10-01 16:00:00", "glucose": 98, "carbs": 0 },
      { "timestamp": "2023-10-01 16:15:00", "glucose": 97, "carbs": 0 },
      { "timestamp": "2023-10-01 16:30:00", "glucose": 99, "carbs": 0 }
    ]
  }'
```
