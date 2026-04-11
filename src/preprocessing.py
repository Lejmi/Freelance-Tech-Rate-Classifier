"""
preprocessing.py — Data cleaning and feature engineering utilities
for the Freelance Tech Rate Classifier project.
"""

import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder, StandardScaler
from scipy.sparse import issparse
import nltk
from nltk.corpus import stopwords

# Download NLTK data (run once)
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)


# ---------------------------------------------------------------------------
# Text cleaning
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    """Clean a single text string: lowercase, remove URLs, HTML, punctuation, extra spaces."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'http\S+|www\.\S+', '', text)           # URLs
    text = re.sub(r'<[^>]+>', '', text)                      # HTML tags
    text = re.sub(r'[^a-z0-9\s]', ' ', text)                # non-alphanumeric
    text = re.sub(r'\s+', ' ', text).strip()                 # extra whitespace
    return text


def remove_stopwords(text: str, language: str = 'english') -> str:
    """Remove English stopwords from cleaned text."""
    stop_words = set(stopwords.words(language))
    return ' '.join(w for w in text.split() if w not in stop_words)


# ---------------------------------------------------------------------------
# Budget parsing (specific to the Upwork dataset)
# ---------------------------------------------------------------------------

def parse_dollar_amount(val) -> float:
    """Parse a dollar string like '$2,500 ' or '$35.00' into a float."""
    if pd.isna(val) or not isinstance(val, str):
        return np.nan
    val = val.strip().replace('$', '').replace(',', '')
    try:
        return float(val)
    except ValueError:
        return np.nan


def create_unified_budget(df: pd.DataFrame) -> pd.Series:
    """
    Create a unified budget column from the Upwork dataset.

    - For Fixed-price jobs: use Job_Cost directly
    - For Hourly jobs: use the midpoint of Hourly_Rate range, or Start_rate/End_rate

    Returns
    -------
    pd.Series of float budget values
    """
    budget = pd.Series(np.nan, index=df.index)

    # Fixed-price: parse Job_Cost
    fixed_mask = df['Payment_type'] == 'Fixed-price'
    budget[fixed_mask] = df.loc[fixed_mask, 'Job_Cost'].apply(parse_dollar_amount)

    # Hourly: parse the rate range and compute midpoint
    hourly_mask = df['Payment_type'] == 'Hourly'
    for idx in df[hourly_mask].index:
        rate_str = df.loc[idx, 'Hourly_Rate']
        if pd.notna(rate_str) and isinstance(rate_str, str):
            rate_str = rate_str.strip()
            if '-' in rate_str:
                parts = rate_str.split('-')
                low = parse_dollar_amount(parts[0])
                high = parse_dollar_amount(parts[1])
                if not np.isnan(low) and not np.isnan(high):
                    budget[idx] = (low + high) / 2
                elif not np.isnan(low):
                    budget[idx] = low
            else:
                budget[idx] = parse_dollar_amount(rate_str)
        else:
            # Fallback to Start_rate / End_rate
            start = parse_dollar_amount(df.loc[idx, 'Start_rate'])
            end = parse_dollar_amount(df.loc[idx, 'End_rate'])
            if not np.isnan(start) and not np.isnan(end) and start > 0:
                budget[idx] = (start + end) / 2
            elif not np.isnan(start) and start > 0:
                budget[idx] = start

    return budget


def combine_skills(row: pd.Series) -> str:
    """Combine Category_1 through Category_9 into a single comma-separated string."""
    skills = []
    for i in range(1, 10):
        col = f'Category_{i}'
        if col in row.index and pd.notna(row[col]) and isinstance(row[col], str):
            skills.append(row[col].strip())
    return ', '.join(skills) if skills else ''


# ---------------------------------------------------------------------------
# Target variable creation
# ---------------------------------------------------------------------------

def create_budget_classes(df: pd.DataFrame, budget_col: str,
                          n_classes: int = 3,
                          labels: list = None) -> pd.Series:
    """
    Bin a continuous budget column into discrete classes using quantiles.

    Parameters
    ----------
    df : DataFrame
    budget_col : str — column name with numeric budget values
    n_classes : int — number of bins (default 3: Low, Medium, High)
    labels : list — custom label names

    Returns
    -------
    pd.Series of class labels
    """
    if labels is None:
        labels = ['Low', 'Medium', 'High'][:n_classes]
    return pd.qcut(df[budget_col], q=n_classes, labels=labels, duplicates='drop')


# ---------------------------------------------------------------------------
# Feature engineering pipeline
# ---------------------------------------------------------------------------

def build_features(df: pd.DataFrame,
                   text_col: str,
                   cat_cols: list = None,
                   num_cols: list = None,
                   max_tfidf_features: int = 500,
                   tfidf_vectorizer: TfidfVectorizer = None,
                   scaler: StandardScaler = None,
                   label_encoders: dict = None,
                   fit: bool = True):
    """
    Build the full feature matrix from raw dataframe.

    Parameters
    ----------
    df : DataFrame with raw data
    text_col : column containing free-text (job description / skills)
    cat_cols : list of categorical column names to encode
    num_cols : list of numerical column names to scale
    max_tfidf_features : max number of TF-IDF features
    tfidf_vectorizer : fitted TfidfVectorizer (pass for transform-only)
    scaler : fitted StandardScaler (pass for transform-only)
    label_encoders : dict of fitted LabelEncoders (pass for transform-only)
    fit : if True, fit transformers; if False, only transform

    Returns
    -------
    X : feature matrix (dense numpy array)
    artifacts : dict with fitted transformers for reuse
    """
    artifacts = {}
    parts = []

    # --- TF-IDF on text ---
    if text_col and text_col in df.columns:
        cleaned = df[text_col].apply(clean_text).apply(remove_stopwords)
        if fit or tfidf_vectorizer is None:
            tfidf_vectorizer = TfidfVectorizer(max_features=max_tfidf_features,
                                                ngram_range=(1, 2),
                                                sublinear_tf=True)
            tfidf_matrix = tfidf_vectorizer.fit_transform(cleaned)
        else:
            tfidf_matrix = tfidf_vectorizer.transform(cleaned)
        parts.append(tfidf_matrix)
        artifacts['tfidf_vectorizer'] = tfidf_vectorizer

    # --- Categorical encoding ---
    if cat_cols:
        if fit or label_encoders is None:
            label_encoders = {}
        encoded_cats = []
        for col in cat_cols:
            if col not in df.columns:
                continue
            if fit:
                le = LabelEncoder()
                encoded = le.fit_transform(df[col].astype(str).fillna('unknown'))
                label_encoders[col] = le
            else:
                le = label_encoders[col]
                # Handle unseen labels gracefully
                known = set(le.classes_)
                encoded = df[col].astype(str).fillna('unknown').apply(
                    lambda x: le.transform([x])[0] if x in known else -1
                ).values
            encoded_cats.append(encoded.reshape(-1, 1))
        if encoded_cats:
            cat_matrix = np.hstack(encoded_cats)
            parts.append(cat_matrix)
        artifacts['label_encoders'] = label_encoders

    # --- Numerical scaling ---
    if num_cols:
        num_data = df[num_cols].fillna(0).values
        if fit or scaler is None:
            scaler = StandardScaler()
            num_scaled = scaler.fit_transform(num_data)
        else:
            num_scaled = scaler.transform(num_data)
        parts.append(num_scaled)
        artifacts['scaler'] = scaler

    # --- Combine all parts ---
    if len(parts) == 0:
        raise ValueError("No features were built. Check column names.")

    # Convert sparse matrices to dense for hstack compatibility
    dense_parts = []
    for p in parts:
        if issparse(p):
            dense_parts.append(p.toarray())
        elif isinstance(p, np.ndarray):
            dense_parts.append(p)
        else:
            dense_parts.append(np.array(p))

    X = np.hstack(dense_parts)
    return X, artifacts
