"""
utils.py — General helper functions for the Freelance Tech Rate Classifier project.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_dataset(filepath: str, **kwargs) -> pd.DataFrame:
    """
    Load a CSV dataset and print basic info.

    Parameters
    ----------
    filepath : path to CSV file
    **kwargs : additional pandas.read_csv arguments

    Returns
    -------
    pd.DataFrame
    """
    df = pd.read_csv(filepath, **kwargs)
    print(f"📊 Dataset loaded: {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"📁 Source: {os.path.basename(filepath)}")
    return df


# ---------------------------------------------------------------------------
# EDA helpers
# ---------------------------------------------------------------------------

def plot_distribution(df: pd.DataFrame, col: str, title: str = None,
                      figsize: tuple = (10, 5), bins: int = 30,
                      color: str = '#4C72B0'):
    """Plot the distribution of a numerical column."""
    fig, ax = plt.subplots(figsize=figsize)
    df[col].dropna().hist(bins=bins, ax=ax, color=color, edgecolor='white', alpha=0.85)
    ax.set_title(title or f'Distribution of {col}', fontsize=14, fontweight='bold')
    ax.set_xlabel(col)
    ax.set_ylabel('Count')
    plt.tight_layout()
    return fig


def plot_class_balance(series: pd.Series, title: str = 'Class Distribution',
                       figsize: tuple = (8, 5), palette: str = 'viridis'):
    """Plot a bar chart of class frequencies."""
    fig, ax = plt.subplots(figsize=figsize)
    counts = series.value_counts().sort_index()
    counts.plot(kind='bar', ax=ax, color=sns.color_palette(palette, len(counts)),
                edgecolor='white')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_ylabel('Count')
    for i, v in enumerate(counts):
        ax.text(i, v + 0.5, str(v), ha='center', fontweight='bold')
    plt.xticks(rotation=0)
    plt.tight_layout()
    return fig


def plot_confusion_matrix(y_true, y_pred, class_names: list = None,
                          figsize: tuple = (8, 6), cmap: str = 'Blues'):
    """Plot a confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=figsize)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, cmap=cmap, values_format='d')
    ax.set_title('Confusion Matrix', fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig


def plot_top_features(feature_names: list, importances: np.ndarray,
                      top_n: int = 20, title: str = 'Top Feature Importances',
                      figsize: tuple = (10, 8)):
    """Plot top N feature importances as a horizontal bar chart."""
    idx = np.argsort(importances)[-top_n:]
    fig, ax = plt.subplots(figsize=figsize)
    ax.barh(range(len(idx)), importances[idx], color='#4C72B0', edgecolor='white')
    ax.set_yticks(range(len(idx)))
    ax.set_yticklabels([feature_names[i] for i in idx])
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel('Importance')
    plt.tight_layout()
    return fig


def plot_missing_values(df: pd.DataFrame, figsize: tuple = (12, 6)):
    """Plot missing values heatmap."""
    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if len(missing) == 0:
        print("✅ No missing values found!")
        return None
    fig, ax = plt.subplots(figsize=figsize)
    missing.plot(kind='bar', ax=ax, color='#E74C3C', edgecolor='white')
    ax.set_title('Missing Values by Column', fontsize=14, fontweight='bold')
    ax.set_ylabel('Missing Count')
    for i, v in enumerate(missing):
        pct = round(v / len(df) * 100, 1)
        ax.text(i, v + 0.5, f'{v}\n({pct}%)', ha='center', fontsize=9)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def print_separator(title: str = "", char: str = "=", width: int = 60):
    """Print a visual separator for notebook outputs."""
    if title:
        padding = (width - len(title) - 2) // 2
        print(f"\n{char * padding} {title} {char * padding}")
    else:
        print(f"\n{char * width}")
