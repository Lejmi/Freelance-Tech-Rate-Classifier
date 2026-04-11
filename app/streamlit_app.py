"""
Freelance Tech Rate Classifier — Streamlit Web Application
===========================================================
Interactive dashboard for predicting freelance tech mission budget ranges
and exploring the Upwork jobs dataset.

Authors: Ahmed Ameur LEJMI & Abdelmajid TABESSI
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import os
import sys

# Add parent directory to path to import src modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.preprocessing import build_features

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Freelance Tech Rate Classifier",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------------------------
# Custom CSS for Premium Look
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* Global */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Main header */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        color: white;
        box-shadow: 0 10px 40px rgba(102, 126, 234, 0.3);
    }
    .main-header h1 {
        margin: 0;
        font-size: 2.2rem;
        font-weight: 700;
        letter-spacing: -0.5px;
    }
    .main-header p {
        margin: 0.5rem 0 0 0;
        font-size: 1.05rem;
        opacity: 0.9;
        font-weight: 300;
    }

    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0,0,0,0.08);
        transition: transform 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-3px);
    }
    .metric-card h3 {
        margin: 0;
        font-size: 2rem;
        font-weight: 700;
        color: #2d3436;
    }
    .metric-card p {
        margin: 0.3rem 0 0 0;
        color: #636e72;
        font-size: 0.9rem;
        font-weight: 500;
    }

    /* Prediction result */
    .prediction-box {
        padding: 2rem;
        border-radius: 16px;
        text-align: center;
        margin: 1.5rem 0;
        box-shadow: 0 8px 30px rgba(0,0,0,0.12);
    }
    .prediction-low {
        background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);
    }
    .prediction-medium {
        background: linear-gradient(135deg, #ffecd2 0%, #fcb69f 100%);
    }
    .prediction-high {
        background: linear-gradient(135deg, #a18cd1 0%, #fbc2eb 100%);
    }
    .prediction-box h2 {
        margin: 0;
        font-size: 2.5rem;
        font-weight: 700;
    }
    .prediction-box p {
        margin: 0.5rem 0 0 0;
        font-size: 1.1rem;
        font-weight: 400;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #2d3436 0%, #0d1b2a 100%);
    }
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, 
    [data-testid="stSidebar"] h3, [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] p, [data-testid="stSidebar"] span {
        color: #dfe6e9 !important;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 10px 20px;
        font-weight: 600;
    }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

# Keep inference columns aligned with the training notebook.
INFER_CAT_COLS = [
    'Client_Country',
    'EX_level_demand',
    'Payment_type',
    'Search_Keyword',
    'Payment_Situation',
]

INFER_NUM_COLS = [
    'Freelancers_Num',
    'Spent($)',
    'Connects_Num',
    'New_Connects_Num',
    'Rating',
    'Feedback_Num',
]


# ---------------------------------------------------------------------------
# Helper: load resources
# ---------------------------------------------------------------------------

@st.cache_data
def load_data():
    """Load the dataset for EDA dashboard."""
    csv_files = [f for f in os.listdir(DATA_DIR) if f.endswith('.csv')]
    if not csv_files:
        return None
    df = pd.read_csv(os.path.join(DATA_DIR, csv_files[0]))
    return df


@st.cache_resource
def load_artifacts():
    """Load the trained model and preprocessing artifacts."""
    model_path = os.path.join(MODELS_DIR, 'best_model.pkl')
    artifacts_path = os.path.join(MODELS_DIR, 'preprocessing_artifacts.pkl')
    results_path = os.path.join(MODELS_DIR, 'model_results.pkl')

    model = joblib.load(model_path) if os.path.exists(model_path) else None
    artifacts = joblib.load(artifacts_path) if os.path.exists(artifacts_path) else None
    results = joblib.load(results_path) if os.path.exists(results_path) else None

    return model, artifacts, results


# ---------------------------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------------------------

st.sidebar.markdown("## 💼 Navigation")
page = st.sidebar.radio(
    "Go to",
    ["🏠 Home", "🔮 Predict", "📊 EDA Dashboard", "🏆 Model Comparison"],
    label_visibility="collapsed"
)

st.sidebar.markdown("---")
st.sidebar.markdown("""
### About
**Freelance Tech Rate Classifier**  
ML project predicting budget ranges  
for freelance tech missions.

**Authors:**  
 Ahmed Ameur LEJMI & Abdelmajid TABESSI
                    
**Dataset:** Upwork ~60K Jobs
""")


# ---------------------------------------------------------------------------
# PAGE: Home
# ---------------------------------------------------------------------------

if page == "🏠 Home":
    st.markdown("""
    <div class="main-header">
        <h1>💼 Freelance Tech Rate Classifier</h1>
        <p>Predict budget ranges for freelance tech missions using Machine Learning</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    
    df = load_data()
    if df is not None:
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <h3>{df.shape[0]:,}</h3>
                <p>Total Jobs</p>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <h3>{df.shape[1]}</h3>
                <p>Features</p>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            n_countries = df.iloc[:, :].select_dtypes(include='object').nunique().max()
            st.markdown(f"""
            <div class="metric-card">
                <h3>3</h3>
                <p>ML Models</p>
            </div>
            """, unsafe_allow_html=True)
        with col4:
            st.markdown(f"""
            <div class="metric-card">
                <h3>3</h3>
                <p>Budget Classes</p>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("### 📋 Dataset Preview")
        st.dataframe(df.head(10), use_container_width=True)

        st.markdown("### 📈 Quick Statistics")
        st.dataframe(df.describe(), use_container_width=True)
    else:
        st.warning("⚠️ No dataset found in `data/` folder. Please add a CSV file to get started.")

    st.markdown("""
    ### 🚀 How It Works
    1. **Upload or Load** the Upwork freelance jobs dataset
    2. **Explore** the data through interactive visualizations
    3. **Predict** budget ranges for new job descriptions
    4. **Compare** model performance across algorithms
    """)


# ---------------------------------------------------------------------------
# PAGE: Predict
# ---------------------------------------------------------------------------

elif page == "🔮 Predict":
    st.markdown("""
    <div class="main-header">
        <h1>🔮 Budget Range Predictor</h1>
        <p>Enter a job description and skills to predict the budget class</p>
    </div>
    """, unsafe_allow_html=True)

    model, artifacts, _ = load_artifacts()

    if model is None or artifacts is None:
        st.info("🔧 **Model not yet trained.** Please run the modeling notebook first to generate the model files.")
        st.markdown("""
        **Steps to enable predictions:**
        1. Run `notebooks/02_Modeling.ipynb` to train and save the best model
        2. The model will be saved to `models/best_model.pkl`
        3. Come back here and refresh!
        """)
    else:
        col1, col2 = st.columns([2, 1])

        with col1:
            job_description = st.text_area(
                "📝 Job Description",
                placeholder="e.g., Looking for an experienced React/Node.js developer to build a full-stack web application with payment integration...",
                height=150,
                key="job_desc_input"
            )

        with col2:
            skills = st.text_input(
                "🛠️ Required Skills (comma-separated)",
                placeholder="e.g., React, Node.js, MongoDB, AWS",
                key="skills_input"
            )
            country = st.selectbox(
                "🌍 Client Country",
                options=["United States", "United Kingdom", "Canada", "Australia",
                         "Germany", "India", "Other"],
                key="country_input"
            )

        if st.button("🔮 Predict Budget Range", use_container_width=True, type="primary"):
            if not job_description.strip():
                st.error("Please enter a job description.")
            else:
                tfidf = artifacts.get('tfidf_vectorizer')
                label_encoders = artifacts.get('label_encoders')
                scaler = artifacts.get('scaler')

                if tfidf is None:
                    st.error("Missing TF-IDF artifacts. Re-run the modeling notebook to regenerate model files.")
                else:
                    # Build one-row input with the same schema used during training.
                    input_row = {
                        'combined_text': f"{job_description} {skills}",
                        'Client_Country': country,
                        'EX_level_demand': 'Unknown',
                        'Payment_type': 'Unknown',
                        'Search_Keyword': 'Unknown',
                        'Payment_Situation': 'Unknown',
                        'Freelancers_Num': 0.0,
                        'Spent($)': 0.0,
                        'Connects_Num': 0.0,
                        'New_Connects_Num': 0.0,
                        'Rating': 0.0,
                        'Feedback_Num': 0.0,
                    }
                    input_df = pd.DataFrame([input_row])

                    # Use categorical columns available in artifacts when possible.
                    if isinstance(label_encoders, dict) and label_encoders:
                        cat_cols = [c for c in INFER_CAT_COLS if c in label_encoders]
                    else:
                        cat_cols = INFER_CAT_COLS

                    X, _ = build_features(
                        input_df,
                        text_col='combined_text',
                        cat_cols=cat_cols,
                        num_cols=INFER_NUM_COLS,
                        tfidf_vectorizer=tfidf,
                        scaler=scaler,
                        label_encoders=label_encoders,
                        fit=False,
                    )

                    prediction = model.predict(X)[0]

                    # Map prediction to class name using saved target encoder if present.
                    target_encoder = artifacts.get('target_encoder')
                    if target_encoder is not None and isinstance(prediction, (int, np.integer)):
                        pred_label = str(target_encoder.inverse_transform([int(prediction)])[0])
                    elif isinstance(prediction, (int, np.integer)):
                        class_map = {0: 'Low', 1: 'Medium', 2: 'High'}
                        pred_label = class_map.get(int(prediction), str(prediction))
                    else:
                        pred_label = str(prediction)

                    css_class = f"prediction-{pred_label.lower()}"
                    emoji = {'Low': '💚', 'Medium': '🟡', 'High': '🔥'}.get(pred_label, '📊')

                    st.markdown(f"""
                    <div class="prediction-box {css_class}">
                        <h2>{emoji} {pred_label} Budget</h2>
                        <p>Predicted budget range for this freelance mission</p>
                    </div>
                    """, unsafe_allow_html=True)

                    if hasattr(model, 'predict_proba'):
                        proba = model.predict_proba(X)[0]
                        if target_encoder is not None and hasattr(target_encoder, 'classes_'):
                            class_labels = [str(c) for c in target_encoder.classes_][:len(proba)]
                        else:
                            class_labels = ['Low', 'Medium', 'High'][:len(proba)]

                        prob_df = pd.DataFrame({'Class': class_labels, 'Probability': proba})
                        fig = px.bar(
                            prob_df, x='Class', y='Probability',
                            color='Class',
                            color_discrete_map={
                                'Low': '#00b894', 'Medium': '#fdcb6e', 'High': '#e17055'
                            },
                            title='Prediction Confidence'
                        )
                        fig.update_layout(
                            showlegend=False,
                            plot_bgcolor='rgba(0,0,0,0)',
                            paper_bgcolor='rgba(0,0,0,0)',
                        )
                        st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------------
# PAGE: EDA Dashboard
# ---------------------------------------------------------------------------

elif page == "📊 EDA Dashboard":
    st.markdown("""
    <div class="main-header">
        <h1>📊 Exploratory Data Analysis</h1>
        <p>Interactive visualizations of the Upwork freelance jobs dataset</p>
    </div>
    """, unsafe_allow_html=True)

    df = load_data()

    if df is None:
        st.warning("⚠️ No dataset found. Please add a CSV file to `data/` folder.")
    else:
        tab1, tab2, tab3, tab4 = st.tabs([
            "📈 Distributions", "🗺️ Geographic", "🛠️ Skills", "🔍 Data Quality"
        ])

        with tab1:
            st.markdown("### Distribution Analysis")
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            if numeric_cols:
                selected_col = st.selectbox("Select a numeric column", numeric_cols, key="dist_col")
                fig = px.histogram(
                    df, x=selected_col, nbins=50,
                    color_discrete_sequence=['#667eea'],
                    title=f'Distribution of {selected_col}'
                )
                fig.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
                st.plotly_chart(fig, use_container_width=True)

            # Correlation heatmap
            if len(numeric_cols) > 1:
                st.markdown("### Correlation Heatmap")
                corr = df[numeric_cols].corr()
                fig = px.imshow(
                    corr, text_auto='.2f',
                    color_continuous_scale='RdBu_r',
                    title='Feature Correlations'
                )
                st.plotly_chart(fig, use_container_width=True)

        with tab2:
            st.markdown("### Geographic Distribution")
            # Try to find a country column
            obj_cols = df.select_dtypes(include='object').columns.tolist()
            country_col = None
            for col in obj_cols:
                if 'country' in col.lower() or 'location' in col.lower():
                    country_col = col
                    break
            
            if country_col:
                top_countries = df[country_col].value_counts().head(15)
                fig = px.bar(
                    x=top_countries.index, y=top_countries.values,
                    labels={'x': 'Country', 'y': 'Number of Jobs'},
                    color=top_countries.values,
                    color_continuous_scale='Viridis',
                    title='Top 15 Client Countries'
                )
                fig.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No country/location column detected in the dataset.")

        with tab3:
            st.markdown("### Skills Analysis")
            skill_col = None
            for col in obj_cols:
                if 'skill' in col.lower() or 'tech' in col.lower() or 'stack' in col.lower():
                    skill_col = col
                    break
            
            if skill_col:
                # Extract and count individual skills
                all_skills = df[skill_col].dropna().str.split(',').explode().str.strip()
                top_skills = all_skills.value_counts().head(20)
                fig = px.bar(
                    x=top_skills.values, y=top_skills.index,
                    orientation='h',
                    labels={'x': 'Count', 'y': 'Skill'},
                    color=top_skills.values,
                    color_continuous_scale='Plasma',
                    title='Top 20 Most Requested Skills'
                )
                fig.update_layout(
                    plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                    yaxis={'categoryorder': 'total ascending'}
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No skills column detected. Adjust the column detection logic if needed.")

        with tab4:
            st.markdown("### Data Quality Report")
            
            # Missing values
            missing = df.isnull().sum()
            missing = missing[missing > 0].sort_values(ascending=False)
            if len(missing) > 0:
                pct = (missing / len(df) * 100).round(2)
                quality_df = pd.DataFrame({'Missing Count': missing, 'Percentage': pct})
                fig = px.bar(
                    quality_df, x=quality_df.index, y='Missing Count',
                    text='Percentage',
                    color='Percentage',
                    color_continuous_scale='Reds',
                    title='Missing Values by Column'
                )
                fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
                fig.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.success("✅ No missing values in the dataset!")

            # Data types
            st.markdown("### Column Types")
            type_df = pd.DataFrame({
                'Column': df.columns,
                'Type': df.dtypes.astype(str),
                'Non-Null': df.notnull().sum(),
                'Unique': df.nunique()
            })
            st.dataframe(type_df, use_container_width=True)


# ---------------------------------------------------------------------------
# PAGE: Model Comparison
# ---------------------------------------------------------------------------

elif page == "🏆 Model Comparison":
    st.markdown("""
    <div class="main-header">
        <h1>🏆 Model Performance Comparison</h1>
        <p>Compare classification metrics across trained models</p>
    </div>
    """, unsafe_allow_html=True)

    _, _, results = load_artifacts()

    if results is None:
        st.info("🔧 **No model results found.** Please run the modeling notebook first.")
        st.markdown("""
        After running the modeling notebook, results will be saved and displayed here with:
        - Accuracy, F1-Score, ROC-AUC comparisons
        - Confusion matrices per model
        - Best hyperparameters
        """)
    else:
        # Build comparison DataFrame
        comp_data = []
        for name, data in results.items():
            m = data['metrics']
            comp_data.append({
                'Model': name,
                'Accuracy': m['accuracy'],
                'F1 (Macro)': m['f1_macro'],
                'F1 (Weighted)': m['f1_weighted'],
                'ROC-AUC': m.get('roc_auc', 'N/A'),
            })
        comp_df = pd.DataFrame(comp_data)

        st.markdown("### 📊 Metrics Overview")
        st.dataframe(comp_df.style.highlight_max(
            subset=['Accuracy', 'F1 (Macro)', 'F1 (Weighted)'],
            color='#00b894'
        ), use_container_width=True)

        # Bar chart comparison
        metric_cols = ['Accuracy', 'F1 (Macro)', 'F1 (Weighted)']
        melted = comp_df.melt(id_vars='Model', value_vars=metric_cols,
                              var_name='Metric', value_name='Score')
        fig = px.bar(
            melted, x='Model', y='Score', color='Metric',
            barmode='group',
            color_discrete_sequence=['#667eea', '#764ba2', '#f093fb'],
            title='Model Performance Comparison'
        )
        fig.update_layout(
            plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
            yaxis_range=[0, 1]
        )
        st.plotly_chart(fig, use_container_width=True)

        # Confusion matrices
        st.markdown("### 🔢 Confusion Matrices")
        cols = st.columns(len(results))
        for idx, (name, data) in enumerate(results.items()):
            with cols[idx]:
                st.markdown(f"**{name}**")
                cm = data['metrics']['confusion_matrix']
                fig = px.imshow(
                    cm, text_auto=True,
                    labels=dict(x="Predicted", y="Actual"),
                    color_continuous_scale='Blues',
                    title=name
                )
                fig.update_layout(width=350, height=350)
                st.plotly_chart(fig)

        # Best hyperparameters
        st.markdown("### ⚙️ Best Hyperparameters")
        for name, data in results.items():
            with st.expander(f"🔧 {name}"):
                params = data.get('tuning', {}).get('best_params', {})
                if params:
                    st.json(params)
                else:
                    st.write("Default parameters used.")
