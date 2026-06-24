# Crop Yield Prediction Agent

This project trains multiple regression models on the Kaggle crop yield dataset, compares them using MAE, RMSE, and R², and serves the best model through a FastAPI agent.

## Phase 1: Train and compare models

Place the Kaggle CSV in one of these paths:

- `crop_yield_agent/data/yield_df.csv`
- `crop_yield_agent/data/crop_yield.csv`
- `crop_yield_agent/data/yield.csv`

Then run:

```bash
python train.py --data-path path/to/your/csv
```

The training script compares:

- Linear Regression
- Random Forest Regressor
- XGBoost Regressor
- SVR
- Decision Tree Regressor
- MLP Regressor

It saves the best pipeline to `models/best_yield_model.joblib` and stores metrics in SQLite.

## Phase 2: AI agent API

Start the API:

```bash
uvicorn app:app --reload
```

Endpoints:

- `POST /predict-yield`
- `GET /history`
- `GET /model-metrics`
- `GET /health`

The agent stores every prediction in SQLite and returns a short planning report.
