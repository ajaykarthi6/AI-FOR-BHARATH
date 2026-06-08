# Predictive Modeling Using Machine Learning

Build a model to predict outcomes based on given data.

## Key Features

- **Algorithms Applied:** Linear Regression (Logistic), Decision Trees, Random Forest
- **Train and test models** for accuracy with 5-fold cross-validation
- **Visualize performance** using Confusion Matrices and ROC Curves
- **Feature Importance** analysis using Random Forest

## Dataset

Breast Cancer Wisconsin dataset (sklearn built-in):
- 569 samples, 30 features
- Binary classification: malignant / benign

## Results

| Model | Test Accuracy | ROC-AUC |
|---|---|---|
| Linear Regression (Logistic) | 98.25% | 0.9954 |
| Decision Tree | 92.11% | 0.9163 |
| Random Forest | 95.61% | 0.9937 |

## Visualizations

| Plot | Description |
|---|---|
| `results/confusion_matrices.png` | Confusion matrix for each model |
| `results/roc_curves.png` | ROC curves with AUC scores |
| `results/model_comparison.png` | Accuracy & AUC bar charts |
| `results/feature_importance.png` | Top 15 features (Random Forest) |

## How to Run

```bash
pip install -r requirements.txt
python predictive_model.py
# or open predictive_model.ipynb in Jupyter
```

## Expected Outcome

Gain experience in supervised learning and model evaluation by comparing three ML algorithms across accuracy, cross-validation scores, confusion matrices, and ROC-AUC metrics.

---
> Pushed to `predictive-modeling-using-ML` repository — June 2026
