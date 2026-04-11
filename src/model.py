"""
model.py — Training, evaluation, and model comparison utilities
for the Freelance Tech Rate Classifier project.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import (
    cross_val_score,
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
)
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize
import joblib
import os


# ---------------------------------------------------------------------------
# Default models & hyperparameter grids
# ---------------------------------------------------------------------------

def get_default_models() -> dict:
    """Return a dictionary of model name → (estimator, param_grid) tuples."""
    return {
        'Logistic Regression': (
            LogisticRegression(max_iter=1000, random_state=42),
            {
                'C': [0.01, 0.1, 1, 10],
                'solver': ['lbfgs', 'saga'],
            }
        ),
        'Random Forest': (
            RandomForestClassifier(random_state=42, n_jobs=-1),
            {
                'n_estimators': [100, 200, 300],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5],
            }
        ),
        'XGBoost': (
            XGBClassifier(random_state=42, eval_metric='mlogloss', n_jobs=-1),
            {
                'n_estimators': [100, 200, 300],
                'max_depth': [3, 6, 10],
                'learning_rate': [0.01, 0.1, 0.2],
                'subsample': [0.8, 1.0],
            }
        ),
    }


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_and_tune(model, param_grid: dict,
                   X_train, y_train,
                   cv: int = 5,
                   scoring: str = 'f1_macro',
                   search: str = 'grid',
                   n_iter: int = 20,
                   verbose: int = 0):
    """
    Train a model with hyperparameter search.

    Parameters
    ----------
    model : sklearn-compatible estimator
    param_grid : dict of parameters to search
    X_train, y_train : training data
    cv : cross-validation folds
    scoring : scoring metric
    search : 'grid' or 'random'
    n_iter : iterations for RandomizedSearchCV
    verbose : verbosity level

    Returns
    -------
    best_model : fitted model with best parameters
    results : dict with cv scores, best params, etc.
    """
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)

    if search == 'random':
        searcher = RandomizedSearchCV(
            model, param_grid, n_iter=n_iter,
            cv=skf, scoring=scoring, n_jobs=-1,
            random_state=42, verbose=verbose
        )
    else:
        searcher = GridSearchCV(
            model, param_grid,
            cv=skf, scoring=scoring, n_jobs=-1,
            verbose=verbose
        )

    searcher.fit(X_train, y_train)

    results = {
        'best_params': searcher.best_params_,
        'best_cv_score': searcher.best_score_,
        'cv_results': searcher.cv_results_,
    }
    return searcher.best_estimator_, results


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_model(model, X_test, y_test, class_names: list = None) -> dict:
    """
    Evaluate a trained model on test data.

    Returns
    -------
    dict with accuracy, f1_macro, f1_weighted, classification_report,
    confusion_matrix, and optionally roc_auc.
    """
    y_pred = model.predict(X_test)
    
    report = classification_report(y_test, y_pred,
                                    target_names=class_names,
                                    output_dict=True)
    cm = confusion_matrix(y_test, y_pred)

    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'f1_macro': f1_score(y_test, y_pred, average='macro'),
        'f1_weighted': f1_score(y_test, y_pred, average='weighted'),
        'classification_report': report,
        'confusion_matrix': cm,
        'y_pred': y_pred,
    }

    # AUC-ROC (One-vs-Rest) if model supports predict_proba
    if hasattr(model, 'predict_proba'):
        try:
            y_proba = model.predict_proba(X_test)
            unique_classes = np.unique(y_test)
            if len(unique_classes) == 2:
                metrics['roc_auc'] = roc_auc_score(y_test, y_proba[:, 1])
            else:
                y_test_bin = label_binarize(y_test, classes=unique_classes)
                metrics['roc_auc'] = roc_auc_score(
                    y_test_bin, y_proba, multi_class='ovr', average='macro'
                )
        except Exception:
            metrics['roc_auc'] = None

    return metrics


# ---------------------------------------------------------------------------
# Model comparison
# ---------------------------------------------------------------------------

def compare_models(results_dict: dict) -> pd.DataFrame:
    """
    Create a comparison DataFrame from multiple model results.

    Parameters
    ----------
    results_dict : {model_name: {'metrics': {...}, 'tuning': {...}}}

    Returns
    -------
    DataFrame with one row per model and columns for each metric
    """
    rows = []
    for name, data in results_dict.items():
        m = data['metrics']
        row = {
            'Model': name,
            'Accuracy': round(m['accuracy'], 4),
            'F1 (Macro)': round(m['f1_macro'], 4),
            'F1 (Weighted)': round(m['f1_weighted'], 4),
            'ROC-AUC': round(m['roc_auc'], 4) if m.get('roc_auc') else 'N/A',
            'Best Params': str(data.get('tuning', {}).get('best_params', '')),
        }
        rows.append(row)
    return pd.DataFrame(rows).sort_values('F1 (Macro)', ascending=False)


# ---------------------------------------------------------------------------
# Save / Load
# ---------------------------------------------------------------------------

def save_model(model, filepath: str):
    """Save a trained model to disk using joblib."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(model, filepath)
    print(f"✅ Model saved to {filepath}")


def load_model(filepath: str):
    """Load a trained model from disk."""
    return joblib.load(filepath)
