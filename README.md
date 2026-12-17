# 🍷 Wine Quality Predictor

A machine learning web app that predicts a wine's quality score (0–10) from its lab test results, built with scikit-learn and Streamlit.

Wineries usually rely on expert tasting panels to grade their wines, which is slow, costly and subjective. This app gives producers a quick quality estimate for a batch from its lab measurements (acidity, sugar, alcohol and so on), and shows which chemical properties matter most for quality.

**🚀 Live app:** [wine-quality-prediction.streamlit.app](https://wine-quality-prediction-ewdjbyuascpktazxshz35s.streamlit.app/)

**Built by:** Gan Xu Rui, Diploma in Applied Artificial Intelligence, Temasek Polytechnic

## Features

- Enter a wine's 11 lab measurements and wine type (red/white) with sliders in the sidebar
- Get a predicted quality score with a plain-English verdict (high, average or below-average quality)
- See a chart of how the predicted quality changes with alcohol content, holding the other inputs fixed
- Compare wines in a prediction history table for the session

## Dataset

[UCI Wine Quality dataset](https://archive.ics.uci.edu/dataset/186/wine+quality): real lab measurements of Portuguese "Vinho Verde" wines.

- 1,599 red and 4,898 white wines (6,497 rows; 5,320 after removing duplicates)
- 11 physicochemical features, plus a wine type column added when combining the two files
- Target: `quality`, a score from 0 to 10, so this is a **regression** problem

Citation: P. Cortez, A. Cerdeira, F. Almeida, T. Matos and J. Reis. *Modeling wine preferences by data mining from physicochemical properties.* Decision Support Systems, 47(4):547-553, 2009.

## Approach

1. **EDA:** most wines score 5–6, so the target is imbalanced. Alcohol has the strongest positive correlation with quality and volatile acidity the strongest negative one.
2. **Cleaning:** removed 1,177 duplicate rows so the same wine can't appear in both the train and test sets, one-hot encoded wine type, then did a 70/30 train-test split.
3. **Models:** Linear Regression (baseline), Decision Tree and Random Forest.
4. **Tuning:** tuned the best model (Random Forest) with `RandomizedSearchCV` and 5-fold cross-validation.

## Results (test set)

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression (baseline) | 0.569 | 0.730 | 0.303 |
| Decision Tree | 0.673 | 0.985 | -0.269 |
| Random Forest (default) | 0.522 | 0.679 | 0.398 |
| **Random Forest (tuned)** | **0.519** | **0.677** | **0.401** |

The single Decision Tree overfit the training data and did worse than the baseline. Random Forest fixed this by averaging many trees. The final model is off by about 0.5 quality points on average.

## Run it locally

```bash
pip install -r requirements.txt
streamlit run wine-app.py
```

To rerun the analysis notebook:

```bash
pip install -r notebooks/requirements.txt
jupyter notebook notebooks/wine-quality-prediction.ipynb
```

## Repository structure

```
├── wine-app.py                  # Streamlit app
├── requirements.txt             # App dependencies
├── wine_quality_model.pkl       # Trained model used by the app
├── wine-bg.jpg                  # App background image
├── notebooks/
│   ├── wine-quality-prediction.ipynb   # EDA, modelling and tuning
│   └── requirements.txt               # Notebook dependencies
├── models/
│   ├── wine_quality_model.pkl          # Model saved by the notebook
│   └── wine_quality_columns.pkl        # Feature column order
└── data/
    ├── winequality-red.csv
    ├── winequality-white.csv
    └── winequality.names               # Dataset description
```

## Tech stack

Python · pandas · NumPy · scikit-learn · Streamlit · Altair · Matplotlib · Seaborn
