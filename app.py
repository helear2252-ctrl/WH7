import streamlit as st
import pandas as pd
import numpy as np
import altair as alt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LinearRegression, LassoCV, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import (
    SelectKBest,
    f_regression,
    mutual_info_regression,
    RFE,
    SequentialFeatureSelector
)

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import spearmanr

# ==============================================================================
# Page Configuration & Styling
# ==============================================================================
st.set_page_config(
    page_title="Boston Housing AI Lab",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Premium Google Fonts & Custom CSS Injection for Modern Dark Mode Aesthetics
st.markdown("""
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&family=Plus+Jakarta+Sans:wght@300;400;600;700&display=swap" rel="stylesheet">
    
    <style>
    /* Main body and app container alignment */
    .stApp {
        background: radial-gradient(circle at 50% 10%, #e0f2fe 0%, #f8fafc 100%);
        font-family: 'Plus Jakarta Sans', sans-serif;
        color: #0f172a;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #f1f5f9 !important;
        border-right: 1px solid rgba(15, 23, 42, 0.08);
    }

    /* Sidebar text colors */
    section[data-testid="stSidebar"] h1, 
    section[data-testid="stSidebar"] h2, 
    section[data-testid="stSidebar"] h3, 
    section[data-testid="stSidebar"] h4, 
    section[data-testid="stSidebar"] h5, 
    section[data-testid="stSidebar"] h6, 
    section[data-testid="stSidebar"] p, 
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] .stMarkdown,
    section[data-testid="stSidebar"] div[data-testid="stWidgetLabel"] p {
        color: #0f172a !important;
    }
    
    /* Headers & Typography */
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Outfit', sans-serif !important;
        font-weight: 600 !important;
        letter-spacing: -0.02em !important;
        color: #0f172a !important;
    }
    
    .gradient-title {
        background: linear-gradient(135deg, #4f46e5 0%, #0ea5e9 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800 !important;
        font-size: 2.8rem !important;
        margin-bottom: 0.5rem !important;
        text-shadow: 0 0 30px rgba(79, 70, 229, 0.1);
    }
    
    .gradient-subtitle {
        color: #475569;
        font-size: 1.1rem !important;
        font-weight: 400 !important;
        margin-bottom: 2rem !important;
        line-height: 1.6;
    }
    
    /* Custom Card Design (Glassmorphism) */
    .glass-card {
        background: rgba(255, 255, 255, 0.7);
        border: 1px solid rgba(99, 102, 241, 0.12);
        border-radius: 16px;
        padding: 24px;
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        box-shadow: 0 8px 32px 0 rgba(15, 23, 42, 0.05);
        margin-bottom: 1.5rem;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        color: #334155;
    }
    
    .glass-card:hover {
        transform: translateY(-4px);
        border-color: rgba(99, 102, 241, 0.3);
        box-shadow: 0 12px 40px 0 rgba(99, 102, 241, 0.12);
    }
    
    /* KPI Metric styling overrides */
    div[data-testid="stMetricValue"] {
        font-family: 'Outfit', sans-serif !important;
        font-size: 2.2rem !important;
        font-weight: 700 !important;
        background: linear-gradient(135deg, #4f46e5 0%, #0ea5e9 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    div[data-testid="stMetricLabel"] {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        color: #475569 !important;
        font-size: 0.9rem !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    /* Custom badges */
    .feature-badge {
        display: inline-block;
        background: rgba(14, 165, 233, 0.1);
        color: #0369a1;
        border: 1px solid rgba(14, 165, 233, 0.25);
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.8rem;
        margin: 4px;
        font-weight: 600;
    }
    
    .feature-badge-gold {
        display: inline-block;
        background: rgba(79, 70, 229, 0.1);
        color: #4338ca;
        border: 1px solid rgba(79, 70, 229, 0.25);
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.8rem;
        margin: 4px;
        font-weight: 600;
    }
    
    /* Interactive Element Enhancements */
    .stSlider > div {
        padding-top: 1rem;
    }
    
    /* Footer Style */
    .footer-text {
        text-align: center;
        color: #64748b;
        font-size: 0.85rem;
        margin-top: 4rem;
        border-top: 1px solid rgba(15, 23, 42, 0.08);
        padding-top: 2rem;
    }

    /* 10 Algorithms Showcase Styling */
    .algo-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
        gap: 20px;
        margin-top: 20px;
    }

    .algo-card {
        background: linear-gradient(#ffffff, #ffffff) padding-box,
                    linear-gradient(135deg, rgba(99, 102, 241, 0.2), rgba(56, 189, 248, 0.2)) border-box;
        border: 1.5px solid transparent;
        border-radius: 12px;
        padding: 20px;
        backdrop-filter: blur(12px);
        transition: all 0.3s ease;
        min-height: 260px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }

    .algo-card:hover {
        transform: translateY(-6px);
        box-shadow: 0 12px 30px rgba(99, 102, 241, 0.15);
        border-color: transparent;
        background: linear-gradient(#ffffff, #ffffff) padding-box,
                    linear-gradient(135deg, #4f46e5, #0ea5e9) border-box;
    }

    .algo-icon-wrapper {
        width: 44px;
        height: 44px;
        background: rgba(99, 102, 241, 0.08);
        border-radius: 8px;
        display: flex;
        align-items: center;
        justify-content: center;
        margin-bottom: 15px;
        color: #0284c7;
    }

    .algo-title {
        font-family: 'Outfit', sans-serif;
        font-size: 1.15rem;
        font-weight: 700;
        color: #0f172a;
        margin-bottom: 8px;
    }

    .algo-desc {
        font-size: 0.85rem;
        color: #475569;
        line-height: 1.5;
        margin-bottom: 15px;
        flex-grow: 1;
    }

    .algo-badge {
        display: inline-block;
        padding: 3px 8px;
        font-size: 0.75rem;
        font-weight: 600;
        border-radius: 4px;
        align-self: flex-start;
    }

    .badge-regression {
        background-color: rgba(14, 165, 233, 0.1);
        color: #0369a1;
        border: 1px solid rgba(14, 165, 233, 0.25);
    }

    .badge-classification {
        background-color: rgba(79, 70, 229, 0.1);
        color: #4338ca;
        border: 1px solid rgba(79, 70, 229, 0.25);
    }

    .badge-clustering {
        background-color: rgba(16, 185, 129, 0.15);
        color: #047857;
        border: 1px solid rgba(16, 185, 129, 0.25);
    }

    /* Table Styling */
    table.table {
        width: 100%;
        border-collapse: collapse;
        margin: 1.5rem 0;
        background: rgba(255, 255, 255, 0.7);
        border-radius: 12px;
        overflow: hidden;
        border: 1px solid rgba(99, 102, 241, 0.12);
    }
    table.table th {
        background: rgba(99, 102, 241, 0.08);
        color: #0f172a;
        font-weight: 700;
        padding: 12px 16px;
        text-align: left;
        border-bottom: 2px solid rgba(99, 102, 241, 0.15);
    }
    table.table td {
        padding: 12px 16px;
        border-bottom: 1px solid rgba(99, 102, 241, 0.08);
        color: #334155;
    }
    table.table tr:hover {
        background: rgba(99, 102, 241, 0.04);
    }
    </style>
""", unsafe_allow_html=True)

# ==============================================================================
# Helper Data Sourcing & Preprocessing
# ==============================================================================
@st.cache_data
def load_and_preprocess_data():
    try:
        data = pd.read_csv("boston_housing.csv")
    except FileNotFoundError:
        data = pd.read_csv("data.csv")
    return data

df = load_and_preprocess_data()

# ==============================================================================
# Sidebar - Configuration Panel
# ==============================================================================
st.sidebar.markdown("### ⚙️ Split & Selection Settings")
test_size = st.sidebar.slider("Test Split Size (%)", min_value=10, max_value=40, value=20, step=5) / 100.0
random_seed = st.sidebar.number_input("Random Seed", min_value=0, max_value=1000, value=42)
top_k = st.sidebar.slider("Target Number of Features (k)", min_value=1, max_value=8, value=3)

st.sidebar.markdown("---")
st.sidebar.markdown("### 🤖 Model Architecture Selection")
model_type = st.sidebar.selectbox(
    "Choose Evaluator Model:",
    ["Linear Regression", "Lasso (L1 Regularized)", "Random Forest Regressor", "Decision Tree Regressor"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📂 View Navigator")
view_options = [
    "📋 Complete Comparison Table",
    "🔍 Detailed Method Inspector",
    "🔮 Live House Price Simulator",
    "📈 Stepwise Curves (All-in-One)",
    "🏆 Best Method per k",
    "🤖 10 Algorithms Showcase"
]
selected_view = st.sidebar.radio(
    "Select Analysis View:",
    view_options,
    index=0,
    label_visibility="collapsed"
)
st.sidebar.markdown("---")

# Setup data partitions
X = df.drop(columns=['medv'])
y = df['medv']
feature_cols = list(X.columns)

# Preprocessing Pipeline (Standardize all variables)
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), feature_cols)
    ]
)

# Train-Test Split based on inputs
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=random_seed
)

# Transform Data
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)
feature_names = preprocessor.get_feature_names_out()

clean_feature_names = np.array([
    name.replace("num__", "") for name in feature_names
])

# Helper to instantiate selected model architecture
def get_model_instance(model_name):
    if model_name == "Linear Regression":
        return LinearRegression()
    elif model_name == "Lasso (L1 Regularized)":
        return Lasso(alpha=0.1, random_state=random_seed)
    elif model_name == "Random Forest Regressor":
        return RandomForestRegressor(n_estimators=100, random_state=random_seed)
    elif model_name == "Decision Tree Regressor":
        return DecisionTreeRegressor(max_depth=4, random_state=random_seed)

# ==============================================================================
# Header Section
# ==============================================================================
st.markdown('<div class="gradient-title">Boston Housing AI Lab</div>', unsafe_allow_html=True)
st.markdown('<div class="gradient-subtitle">Predicting Housing Value with CRISP-DM, Machine Learning, and Multiple Linear Regression.</div>', unsafe_allow_html=True)

# ==============================================================================
# Run All Feature Selection Algorithms (Full Ranking Computations)
# ==============================================================================
results = []
feature_selections = {}

# Evaluation Helper
def evaluate_selected(name, indices):
    X_tr = X_train_processed[:, indices]
    X_te = X_test_processed[:, indices]
    
    model = get_model_instance(model_type)
    model.fit(X_tr, y_train)
    y_pred = model.predict(X_te)
    
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    selected_feats = clean_feature_names[indices]
    feature_selections[name] = selected_feats
    
    return {
        "Method": name,
        "Selected Features": list(selected_feats),
        "Number of Features": len(indices),
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "Model": model,
        "Indices": indices
    }

# 1. Pearson Correlation
pearson_scores = [abs(np.corrcoef(X_train_processed[:, i], y_train)[0, 1]) for i in range(X_train_processed.shape[1])]
pearson_all_ranks = np.argsort(pearson_scores)[::-1]
results.append(evaluate_selected("Pearson Correlation", pearson_all_ranks[:top_k]))

# 2. Spearman Correlation
spearman_scores = [abs(spearmanr(X_train_processed[:, i], y_train)[0]) for i in range(X_train_processed.shape[1])]
spearman_all_ranks = np.argsort(spearman_scores)[::-1]
results.append(evaluate_selected("Spearman Correlation", spearman_all_ranks[:top_k]))

# 3. F-test Regression
f_selector = SelectKBest(score_func=f_regression, k='all')
f_selector.fit(X_train_processed, y_train)
f_all_ranks = np.argsort(f_selector.scores_)[::-1]
results.append(evaluate_selected("F-test Regression", f_all_ranks[:top_k]))

# 4. Mutual Information Regression
mi_scores = mutual_info_regression(X_train_processed, y_train, random_state=random_seed)
mi_all_ranks = np.argsort(mi_scores)[::-1]
results.append(evaluate_selected("Mutual Information", mi_all_ranks[:top_k]))

# 5. RFE
if "Forest" in model_type:
    rfe_est = RandomForestRegressor(n_estimators=50, random_state=random_seed)
elif "Tree" in model_type:
    rfe_est = DecisionTreeRegressor(max_depth=4, random_state=random_seed)
else:
    rfe_est = LinearRegression()
rfe_selector = RFE(estimator=rfe_est, n_features_to_select=1)
rfe_selector.fit(X_train_processed, y_train)
rfe_all_ranks = np.argsort(rfe_selector.ranking_)
results.append(evaluate_selected("RFE Selection Path", rfe_all_ranks[:top_k]))

# 6. SFS Forward
sfs_forward_features = []
max_eval_k = min(8, X_train_processed.shape[1])
for k in range(1, max_eval_k + 1):
    if k == X_train_processed.shape[1]:
        sfs_forward_features.append(np.arange(X_train_processed.shape[1]))
    else:
        sfs = SequentialFeatureSelector(get_model_instance(model_type), n_features_to_select=k, direction="forward", cv=3)
        sfs.fit(X_train_processed, y_train)
        sfs_forward_features.append(np.where(sfs.get_support())[0])

sfs_f_rank_order = []
for k in range(max_eval_k):
    for idx in sfs_forward_features[k]:
        if idx not in sfs_f_rank_order:
            sfs_f_rank_order.append(idx)
            break
# Fill remaining if any
for i in range(X_train_processed.shape[1]):
    if i not in sfs_f_rank_order:
        sfs_f_rank_order.append(i)
results.append(evaluate_selected("Sequential Forward Selection", sfs_f_rank_order[:top_k]))

# 7. SBS Backward
sfs_backward_features = []
for k in range(1, max_eval_k + 1):
    if k == X_train_processed.shape[1]:
        sfs_backward_features.append(np.arange(X_train_processed.shape[1]))
    else:
        sfs = SequentialFeatureSelector(get_model_instance(model_type), n_features_to_select=k, direction="backward", cv=3)
        sfs.fit(X_train_processed, y_train)
        sfs_backward_features.append(np.where(sfs.get_support())[0])

sfs_b_rank_order = []
# greedy extraction
for k in range(max_eval_k):
    for idx in sfs_backward_features[k]:
        if idx not in sfs_b_rank_order:
            sfs_b_rank_order.append(idx)
            break
for i in range(X_train_processed.shape[1]):
    if i not in sfs_b_rank_order:
        sfs_b_rank_order.append(i)
results.append(evaluate_selected("Sequential Backward Selection", sfs_b_rank_order[:top_k]))

# 8. Lasso Selection Model
lasso = LassoCV(cv=3, random_state=random_seed)
lasso.fit(X_train_processed, y_train)
lasso_all_ranks = np.argsort(abs(lasso.coef_))[::-1]
results.append(evaluate_selected("Lasso L1 Selection", lasso_all_ranks[:top_k]))

# 9. Random Forest Selection Model
rf = RandomForestRegressor(n_estimators=100, random_state=random_seed)
rf.fit(X_train_processed, y_train)
rf_all_ranks = np.argsort(rf.feature_importances_)[::-1]
results.append(evaluate_selected("Random Forest Importance", rf_all_ranks[:top_k]))

# Convert to DataFrame
results_df = pd.DataFrame(results)
results_df_sorted = results_df.sort_values(by="R2", ascending=False).reset_index(drop=True)

# Find the best method
best_method_row = results_df_sorted.iloc[0]
sorted_methods = results_df_sorted['Method'].tolist()

# ==============================================================================
# Overview Metrics Section (KPI Row) - Only displayed if not viewing 10 algos
# ==============================================================================
if selected_view != "🤖 10 Algorithms Showcase":
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(f"""
            <div class="glass-card" style="margin-bottom: 0;">
                <div style="font-size: 0.9rem; color: #475569; text-transform: uppercase; letter-spacing: 0.05em;">Best Selection Strategy</div>
                <div style="font-size: 1.6rem; font-family: 'Outfit'; font-weight: 700; color: #0284c7; margin-top: 8px;">{best_method_row['Method']}</div>
            </div>
        """, unsafe_allow_html=True)

    with col2:
        st.metric(
            label=f"Max {model_type} R²",
            value=f"{best_method_row['R2']:.4f}",
            delta=f"{(best_method_row['R2'] - results_df['R2'].mean()):.4f} vs Avg"
        )

    with col3:
        st.metric(
            label="Lowest Test RMSE",
            value=f"${best_method_row['RMSE']:.2f}k",
            delta=f"-${(results_df['RMSE'].mean() - best_method_row['RMSE']):.2f}k",
            delta_color="inverse"
        )

    with col4:
        st.markdown(f"""
            <div class="glass-card" style="padding: 20px; margin-bottom: 0;">
                <div style="font-size: 0.9rem; color: #475569; text-transform: uppercase; letter-spacing: 0.05em;">Optimal Feature Count</div>
                <div style="font-size: 2.2rem; font-family: 'Outfit'; font-weight: 700; color: #4f46e5; margin-top: 4px;">{best_method_row['Number of Features']}</div>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

# ==============================================================================
# Stepwise Evaluation Data Prep (for charting views)
# ==============================================================================
stepwise_methods = {
    "Pearson Corr": lambda k: pearson_all_ranks[:k],
    "Spearman Corr": lambda k: spearman_all_ranks[:k],
    "F-test Reg": lambda k: f_all_ranks[:k],
    "Mutual Info": lambda k: mi_all_ranks[:k],
    "RFE": lambda k: rfe_all_ranks[:k],
    "SFS (Forward)": lambda k: sfs_f_rank_order[:k],
    "SBS (Backward)": lambda k: sfs_b_rank_order[:k],
    "Lasso (L1)": lambda k: lasso_all_ranks[:k],
    "Random Forest": lambda k: rf_all_ranks[:k]
}

stepwise_records = []
for m_name, get_indices in stepwise_methods.items():
    for k in range(1, 6):
        indices = get_indices(k)
        X_tr = X_train_processed[:, indices]
        X_te = X_test_processed[:, indices]
        mdl = get_model_instance(model_type)
        mdl.fit(X_tr, y_train)
        y_pred = mdl.predict(X_te)
        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        stepwise_records.append({
            "Method": m_name,
            "Number of Features (k)": k,
            "R2": r2,
            "RMSE": rmse
        })
stepwise_df = pd.DataFrame(stepwise_records)

# ==============================================================================
# Main Content View Dispatch
# ==============================================================================
st.markdown(f"""
    <div style="display:flex; align-items:center; gap:12px; margin-bottom:1.5rem;">
        <div style="font-size:1.6rem;">{selected_view.split()[0]}</div>
        <div style="font-size:1.3rem; font-family:'Outfit',sans-serif; font-weight:600; color:#0f172a;">
            {' '.join(selected_view.split()[1:])}
        </div>
    </div>
""", unsafe_allow_html=True)

show_comparison  = selected_view == "📋 Complete Comparison Table"
show_inspector   = selected_view == "🔍 Detailed Method Inspector"
show_simulator   = selected_view == "🔮 Live House Price Simulator"
show_stepwise    = selected_view == "📈 Stepwise Curves (All-in-One)"
show_frontier    = selected_view == "🏆 Best Method per k"
show_algos       = selected_view == "🤖 10 Algorithms Showcase"

if show_comparison:
    st.markdown(f"#### 📋 Performance Metrics Comparison (Evaluated via {model_type})")
    
    # Display formatted DataFrame
    display_df = results_df_sorted.copy()
    display_df['MAE'] = display_df['MAE'].map('${:,.3f}k'.format)
    display_df['RMSE'] = display_df['RMSE'].map('${:,.3f}k'.format)
    display_df['R2'] = display_df['R2'].map('{:.5f}'.format)
    
    # Style features as badge lists
    def format_badges(feat_list):
        return " ".join([f'<span class="feature-badge">{f}</span>' for f in feat_list])
        
    display_df['Selected Features'] = display_df['Selected Features'].apply(format_badges)
    
    st.write(
        display_df[['Method', 'Selected Features', 'Number of Features', 'MAE', 'RMSE', 'R2']]
        .to_html(escape=False, index=False, classes="table table-hover"), 
        unsafe_allow_html=True
    )
    st.markdown("<br>", unsafe_allow_html=True)

elif show_inspector:
    st.markdown("#### 🔍 Model Weights & Feature Importance Inspector")
    selected_method_name = st.selectbox("Select a Selection Strategy to Inspect:", sorted_methods)
    
    method_data = next(item for item in results if item["Method"] == selected_method_name)
    selected_model = method_data["Model"]
    indices = method_data["Indices"]
    
    col_left, col_right = st.columns([1, 1])
    
    with col_left:
        st.markdown(f"##### Selected Feature Set ({len(indices)} features)")
        for f in clean_feature_names[indices]:
            st.markdown(f'<span class="feature-badge-gold">{f}</span>', unsafe_allow_html=True)
            
        st.markdown(f"##### Model Internal Weights ({model_type})")
        
        # Display coefficients for linear models, or importances for tree models
        if hasattr(selected_model, "coef_"):
            st.markdown(f"**Intercept**: `${selected_model.intercept_:.2f}k`")
            for coef, idx in zip(selected_model.coef_, indices):
                st.markdown(f"* **{clean_feature_names[idx]} (Weight)**: `{coef:.4f}`")
        elif hasattr(selected_model, "feature_importances_"):
            for imp, idx in zip(selected_model.feature_importances_, indices):
                st.markdown(f"* **{clean_feature_names[idx]} (Tree Importance)**: `{imp:.4f}`")
        else:
            st.write("This model does not expose feature coefficients or importances directly.")
            
    with col_right:
        st.markdown("##### Performance Metrics")
        st.write(f"- **R-squared Score**: `{method_data['R2']:.6f}`")
        st.write(f"- **Root Mean Squared Error (RMSE)**: `${method_data['RMSE']:.2f}k`")
        st.write(f"- **Mean Absolute Error (MAE)**: `${method_data['MAE']:.2f}k`")
        
        # Educational Insight Box
        if "Linear" in model_type or "Lasso" in model_type:
            st.markdown("""
                <div style="background-color: rgba(99, 102, 241, 0.08); border-left: 4px solid #6366f1; padding: 15px; border-radius: 4px; margin-top: 15px;">
                    <h6 style="color:#4338ca; margin-top:0; font-family:'Outfit',sans-serif; font-weight:700;">💡 Linear Model Interpretation:</h6>
                    Coefficients represent the change in target value (medv in $1000s) per standard deviation change of the feature.
                    Standardization helps prevent columns with larger scales (like tax) from artificially dominating weights.
                </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
                <div style="background-color: rgba(56, 189, 248, 0.08); border-left: 4px solid #38bdf8; padding: 15px; border-radius: 4px; margin-top: 15px;">
                    <h6 style="color:#0369a1; margin-top:0; font-family:'Outfit',sans-serif; font-weight:700;">🌲 Tree Model Interpretation:</h6>
                    Tree-based models calculate feature importance based on split variance reduction (MSE reduction). 
                    These importances sum to 1.0, representing each feature's contribution to tree splits.
                </div>
            """, unsafe_allow_html=True)

elif show_simulator:
    st.markdown("#### 🔮 Live Price Simulator")
    st.markdown("Predict the expected price of a house using any of the fitted configurations.")
    
    sim_col_left, sim_col_mid, sim_col_right = st.columns([1.1, 0.9, 1])
    
    with sim_col_left:
        st.markdown("##### 1. Input Property Specifications")
        crim = st.number_input("crim (Per capita crime rate)", min_value=0.0, max_value=100.0, value=0.1, step=0.05)
        zn = st.slider("zn (Res. land zoned for lots >25k sq.ft. %)", min_value=0.0, max_value=100.0, value=12.5, step=1.0)
        indus = st.slider("indus (Non-retail business acres %)", min_value=0.0, max_value=30.0, value=7.8, step=0.5)
        chas_val = st.selectbox("chas (Bounds Charles River)", ["No", "Yes"])
        chas = 1 if chas_val == "Yes" else 0
        nox = st.slider("nox (Nitric oxides conc. parts/10M)", min_value=0.3, max_value=0.9, value=0.53, step=0.01)
        rm = st.slider("rm (Avg rooms per dwelling)", min_value=3.0, max_value=9.0, value=6.5, step=0.1)
        age = st.slider("age (Owner units built prior to 1940 %)", min_value=0.0, max_value=100.0, value=65.0, step=1.0)
        dis = st.slider("dis (Weighted dist to employment centres)", min_value=1.0, max_value=12.0, value=4.0, step=0.1)
        rad = st.slider("rad (Index of highway accessibility)", min_value=1, max_value=24, value=4, step=1)
        tax = st.number_input("tax (Full tax rate per $10k)", min_value=180.0, max_value=720.0, value=300.0, step=10.0)
        ptratio = st.slider("ptratio (Pupil-teacher ratio)", min_value=12.0, max_value=23.0, value=18.0, step=0.2)
        b = st.slider("b (1000(Bk - 0.63)^2 population metric)", min_value=0.0, max_value=400.0, value=396.9, step=10.0)
        lstat = st.slider("lstat (% lower status of population)", min_value=1.0, max_value=40.0, value=12.0, step=0.5)
        
    with sim_col_mid:
        st.markdown("##### 2. Choose Model Configuration")
        sim_method_name = st.selectbox("Model Feature Selection:", sorted_methods, key="sim_method")
        
        sim_method_data = next(item for item in results if item["Method"] == sim_method_name)
        sim_model = sim_method_data["Model"]
        sim_indices = sim_method_data["Indices"]
        
        st.markdown("##### Model Architecture Active:")
        st.markdown(f'<span class="feature-badge-gold">{model_type}</span>', unsafe_allow_html=True)
        
        st.markdown("##### Features Used by Model:")
        for f in clean_feature_names[sim_indices]:
            st.markdown(f'<span class="feature-badge">{f}</span>', unsafe_allow_html=True)

    with sim_col_right:
        st.markdown("##### 3. Live Prediction Results")
        
        # Prepare inputs in dataframe structure
        input_dict = {
            'crim': [crim],
            'zn': [zn],
            'indus': [indus],
            'chas': [chas],
            'nox': [nox],
            'rm': [rm],
            'age': [age],
            'dis': [dis],
            'rad': [rad],
            'tax': [tax],
            'ptratio': [ptratio],
            'b': [b],
            'lstat': [lstat]
        }
        input_df = pd.DataFrame(input_dict)
        
        # Transform inputs using the fitted preprocessor
        input_processed = preprocessor.transform(input_df)
        
        # Filter processed inputs to only columns that the selected model expects
        input_filtered = input_processed[:, sim_indices]
        
        # Predict price (medv in $1000s)
        predicted_price = sim_model.predict(input_filtered)[0]
        
        # Clamp prediction to avoid negative values
        predicted_price = max(0.0, predicted_price)
        
        # Display visually
        st.markdown(f"""
            <div style="background: linear-gradient(135deg, rgba(255, 255, 255, 0.9) 0%, rgba(240, 249, 255, 0.9) 100%); 
                        border: 1px solid rgba(99, 102, 241, 0.25); 
                        border-radius: 12px; 
                        padding: 30px; 
                        text-align: center;
                        box-shadow: 0 10px 30px rgba(15, 23, 42, 0.08);
                        margin-top: 20px;">
                <div style="font-size: 1rem; color: #475569; text-transform: uppercase; letter-spacing: 0.08em; font-weight:600;">Predicted House Value</div>
                <div style="font-size: 2.8rem; font-family: 'Outfit'; font-weight: 800; color: #0284c7; margin: 15px 0;">${predicted_price * 1000:,.2f}</div>
                <div style="font-size: 0.85rem; color: #64748b; font-style: italic;">
                    Fitted model: {model_type} | selection: {sim_method_name} (Scale: {predicted_price:.2f}k)
                </div>
            </div>
        """, unsafe_allow_html=True)

elif show_stepwise:
    st.markdown("#### 📈 Stepwise Performance Curves (9 Algorithms)")
    st.markdown(f"Compare how different feature selection paths perform under **{model_type}** as the feature count $k$ increases from 1 to 5.")

    col_c1, col_c2 = st.columns(2)
    
    with col_c1:
        # R2 Line Chart
        r2_line_chart = alt.Chart(stepwise_df).mark_line(point=True).encode(
            x=alt.X('Number of Features (k):O', title="Number of Features (k)"),
            y=alt.Y('R2:Q', title="Test R-squared Score", scale=alt.Scale(domain=[max(0.0, stepwise_df['R2'].min() - 0.05), min(1.0, stepwise_df['R2'].max() + 0.05)])),
            color=alt.Color('Method:N', title="Algorithm", scale=alt.Scale(scheme='tableau10')),
            tooltip=['Method', 'Number of Features (k)', alt.Tooltip('R2:Q', format='.5f'), alt.Tooltip('RMSE:Q', format='.2f')]
        ).properties(
            title=f"Test R-squared ($R^2$) vs. Subset Size ({model_type})",
            height=380
        ).interactive()
        
        st.altair_chart(r2_line_chart, use_container_width=True)
        
    with col_c2:
        # RMSE Line Chart
        rmse_line_chart = alt.Chart(stepwise_df).mark_line(point=True).encode(
            x=alt.X('Number of Features (k):O', title="Number of Features (k)"),
            y=alt.Y('RMSE:Q', title="Test RMSE ($k)", scale=alt.Scale(domain=[max(0.0, stepwise_df['RMSE'].min() - 0.5), stepwise_df['RMSE'].max() + 0.5])),
            color=alt.Color('Method:N', title="Algorithm", scale=alt.Scale(scheme='tableau10')),
            tooltip=['Method', 'Number of Features (k)', alt.Tooltip('R2:Q', format='.5f'), alt.Tooltip('RMSE:Q', format='.2f')]
        ).properties(
            title=f"Test RMSE ($k) vs. Subset Size ({model_type})",
            height=380
        ).interactive()
        
        st.altair_chart(rmse_line_chart, use_container_width=True)
        
    st.markdown("##### 📋 Stepwise Feature Selections (Rank 1 to 5)")
    row_data = []
    for r in range(5):
        row_data.append({
            "Rank": f"Rank {r+1}",
            "Pearson": clean_feature_names[pearson_all_ranks[r]],
            "Spearman": clean_feature_names[spearman_all_ranks[r]],
            "F-test": clean_feature_names[f_all_ranks[r]],
            "Mutual Info": clean_feature_names[mi_all_ranks[r]],
            "RFE": clean_feature_names[rfe_all_ranks[r]],
            "SFS (Fwd)": clean_feature_names[sfs_f_rank_order[r]],
            "SBS (Bwd)": clean_feature_names[sfs_b_rank_order[r]],
            "Lasso (L1)": clean_feature_names[lasso_all_ranks[r]],
            "Random Forest": clean_feature_names[rf_all_ranks[r]]
        })
    table_df = pd.DataFrame(row_data)
    st.dataframe(table_df, use_container_width=True, hide_index=True)

elif show_frontier:
    st.markdown("#### 🏆 Best Feature Selection Method at Each Feature Count (k)")
    st.markdown(
        f"For each value of **k** (1 to 5 features), this shows the **best-performing method** "
        f"evaluated via **{model_type}**. This is the performance frontier — the ceiling you can "
        f"expect when you know exactly how many features to use and pick optimally."
    )

    # Build the best-per-k table
    best_per_k_rows = []
    for k_val in range(1, 6):
        subset = stepwise_df[stepwise_df["Number of Features (k)"] == k_val]
        best_idx = subset["R2"].idxmax()
        worst_idx = subset["R2"].idxmin()
        best_row = subset.loc[best_idx]
        worst_row = subset.loc[worst_idx]

        best_method_name = best_row["Method"]
        best_indices = stepwise_methods[best_method_name](k_val)
        chosen_features = ", ".join(clean_feature_names[best_indices])

        best_per_k_rows.append({
            "Number of Features (k)": k_val,
            "Best Method": best_method_name,
            "R2": round(float(best_row["R2"]), 5),
            "RMSE": round(float(best_row["RMSE"]), 2),
            "Worst R2": round(float(worst_row["R2"]), 5),
            "R2 Spread": round(float(best_row["R2"]) - float(worst_row["R2"]), 5),
            "Features Selected": chosen_features,
        })

    best_per_k_df = pd.DataFrame(best_per_k_rows)

    # Performance Frontier charts
    frontier_col1, frontier_col2 = st.columns(2)

    r2_min = float(stepwise_df["R2"].min()) - 0.05
    r2_max = float(stepwise_df["R2"].max()) + 0.05
    rmse_min = float(stepwise_df["RMSE"].min()) - 0.5
    rmse_max = float(stepwise_df["RMSE"].max()) + 0.5

    with frontier_col1:
        # Faded background
        bg_r2 = alt.Chart(stepwise_df).mark_line(
            opacity=0.18, strokeWidth=1.5
        ).encode(
            x=alt.X("Number of Features (k):O", title="Number of Features (k)"),
            y=alt.Y("R2:Q", scale=alt.Scale(domain=[max(0.0, r2_min), min(1.0, r2_max)]),
                    title="Test R²"),
            color=alt.Color("Method:N", legend=None)
        )

        # Gold frontier line
        frontier_r2 = alt.Chart(best_per_k_df).mark_line(
            strokeWidth=3, color="#f59e0b",
            point=alt.OverlayMarkDef(filled=True, size=120, color="#f59e0b")
        ).encode(
            x=alt.X("Number of Features (k):O"),
            y=alt.Y("R2:Q", scale=alt.Scale(domain=[max(0.0, r2_min), min(1.0, r2_max)])),
            tooltip=[
                alt.Tooltip("Number of Features (k):O", title="k"),
                alt.Tooltip("Best Method:N"),
                alt.Tooltip("R2:Q", format=".5f", title="Best R²"),
                alt.Tooltip("Features Selected:N"),
            ]
        )

        label_r2 = alt.Chart(best_per_k_df).mark_text(
            dy=-14, fontSize=9, fontWeight="bold", color="#fbbf24"
        ).encode(
            x=alt.X("Number of Features (k):O"),
            y=alt.Y("R2:Q"),
            text=alt.Text("Best Method:N")
        )

        st.altair_chart(
            (bg_r2 + frontier_r2 + label_r2)
            .resolve_scale(y="shared")
            .properties(title=f"R² Frontier — Best Method per k ({model_type})", height=380)
            .interactive(),
            use_container_width=True
        )

    with frontier_col2:
        # Faded background
        bg_rmse = alt.Chart(stepwise_df).mark_line(
            opacity=0.18, strokeWidth=1.5
        ).encode(
            x=alt.X("Number of Features (k):O", title="Number of Features (k)"),
            y=alt.Y("RMSE:Q", scale=alt.Scale(domain=[rmse_min, rmse_max]),
                    title="Test RMSE ($k)"),
            color=alt.Color("Method:N", legend=None)
        )

        # Green frontier line
        frontier_rmse = alt.Chart(best_per_k_df).mark_line(
            strokeWidth=3, color="#10b981",
            point=alt.OverlayMarkDef(filled=True, size=120, color="#10b981")
        ).encode(
            x=alt.X("Number of Features (k):O"),
            y=alt.Y("RMSE:Q", scale=alt.Scale(domain=[rmse_min, rmse_max])),
            tooltip=[
                alt.Tooltip("Number of Features (k):O", title="k"),
                alt.Tooltip("Best Method:N"),
                alt.Tooltip("RMSE:Q", format=".2f", title="Best RMSE"),
                alt.Tooltip("Features Selected:N"),
            ]
        )

        label_rmse = alt.Chart(best_per_k_df).mark_text(
            dy=-14, fontSize=9, fontWeight="bold", color="#34d399"
        ).encode(
            x=alt.X("Number of Features (k):O"),
            y=alt.Y("RMSE:Q"),
            text=alt.Text("Best Method:N")
        )

        st.altair_chart(
            (bg_rmse + frontier_rmse + label_rmse)
            .resolve_scale(y="shared")
            .properties(title=f"RMSE Frontier — Best Method per k ({model_type})", height=380)
            .interactive(),
            use_container_width=True
        )

    st.markdown("##### 📏 Impact of Method Choice at Each k (R² Spread)")
    st.markdown(
        "A taller bar = bigger penalty for picking the wrong method at that k."
    )
    range_chart = alt.Chart(best_per_k_df).mark_bar(
        cornerRadiusTopLeft=6, cornerRadiusTopRight=6, color="#6366f1"
    ).encode(
        x=alt.X("Number of Features (k):O", title="Number of Features (k)"),
        y=alt.Y("R2 Spread:Q", title="R² Spread (Best − Worst)"),
        tooltip=[
            alt.Tooltip("Number of Features (k):O", title="k"),
            alt.Tooltip("Best Method:N"),
            alt.Tooltip("R2:Q", format=".5f", title="Best R²"),
            alt.Tooltip("Worst R2:Q", format=".5f", title="Worst R²"),
            alt.Tooltip("R2 Spread:Q", format=".5f"),
        ]
    ).properties(title="R² Spread Between Best and Worst Method at Each k", height=220)
    st.altair_chart(range_chart, use_container_width=True)

    st.markdown("##### 🥇 Winner Summary Table")
    display_best = best_per_k_df.rename(columns={
        "Number of Features (k)": "k",
        "R2": "Best R²",
        "RMSE": "Best RMSE ($k)",
        "Worst R2": "Worst R² (same k)",
        "R2 Spread": "Range (R²)"
    })

    def highlight_winner(row):
        if row["Best R²"] == display_best["Best R²"].max():
            return ["background-color: rgba(99,102,241,0.18); font-weight:bold"] * len(row)
        return [""] * len(row)

    st.dataframe(
        display_best.style
            .apply(highlight_winner, axis=1)
            .format({
                "Best R²": "{:.5f}",
                "Best RMSE ($k)": "${:,.2f}k",
                "Worst R² (same k)": "{:.5f}",
                "Range (R²)": "{:.5f}",
            }),
        use_container_width=True, hide_index=True
    )

    best_k_overall = best_per_k_df.loc[best_per_k_df["R2"].idxmax()]
    st.markdown(f"""
        <div style="background: linear-gradient(135deg, rgba(99, 102, 241, 0.08), rgba(56, 189, 248, 0.04));
                    border-left: 4px solid #6366f1; padding: 18px 22px;
                    border-radius: 8px; margin-top: 16px;">
            <h6 style="color:#4338ca; margin:0 0 8px 0; font-family:'Outfit',sans-serif; font-weight:700;">💡 Optimal Configuration</h6>
            <p style="margin:0; color:#334155;">
                Best overall: <b style="color:#0369a1;">k = {int(best_k_overall['Number of Features (k)'])} features</b>
                using <b style="color:#0369a1;">{best_k_overall['Best Method']}</b> —
                R² = <b>{best_k_overall['R2']:.5f}</b>,
                RMSE = <b>${best_k_overall['RMSE']:.2f}k</b><br>
                <span style="color:#64748b;">Features: <i>{best_k_overall['Features Selected']}</i></span>
            </p>
        </div>
    """, unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

elif show_algos:
    st.markdown("""
        <p style="color:#94a3b8; margin-bottom: 25px;">
            Here is a showcase of the 10 most common machine learning algorithms used in the field, 
            categorized by their task suitability. Both the frontend dashboard and this research interface 
            allow you to understand their inner workings and typical use cases.
        </p>
        
        <div class="algo-grid">
            <!-- 1. Linear Regression -->
            <div class="algo-card">
                <div>
                    <div class="algo-icon-wrapper">
                        <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                            <line x1="18" y1="20" x2="18" y2="10"></line>
                            <line x1="12" y1="20" x2="12" y2="4"></line>
                            <line x1="6" y1="20" x2="6" y2="14"></line>
                            <line x1="3" y1="12" x2="21" y2="3"></line>
                        </svg>
                    </div>
                    <div class="algo-title">Linear Regression</div>
                    <div class="algo-desc">Models a linear relationship between a continuous target variable and one or more independent variables.</div>
                </div>
                <div class="algo-badge badge-regression">Regression</div>
            </div>
            
            <!-- 2. Logistic Regression -->
            <div class="algo-card">
                <div>
                    <div class="algo-icon-wrapper">
                        <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                            <path d="M3 3v18h18"></path>
                            <path d="M18.7 8l-5.1 5.2-2.8-2.7L7 14.3"></path>
                            <circle cx="18.7" cy="8" r="1" fill="currentColor"></circle>
                        </svg>
                    </div>
                    <div class="algo-title">Logistic Regression</div>
                    <div class="algo-desc">Estimates probability scores for binary outcomes using a logistic/sigmoid function.</div>
                </div>
                <div class="algo-badge badge-classification">Classification</div>
            </div>
            
            <!-- 3. Decision Tree -->
            <div class="algo-card">
                <div>
                    <div class="algo-icon-wrapper">
                        <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                            <circle cx="12" cy="5" r="3"></circle>
                            <circle cx="6" cy="19" r="3"></circle>
                            <circle cx="18" cy="19" r="3"></circle>
                            <path d="M9 8l-3 8M15 8l3 8"></path>
                        </svg>
                    </div>
                    <div class="algo-title">Decision Tree</div>
                    <div class="algo-desc">Performs recursive binary splits on feature variables to predict continuous values or discrete classes.</div>
                </div>
                <div class="algo-badge badge-classification" style="background-color:rgba(148, 163, 184, 0.15); color:#cbd5e1; border:1px solid rgba(148, 163, 184, 0.3);">Reg / Class</div>
            </div>
            
            <!-- 4. Random Forest -->
            <div class="algo-card">
                <div>
                    <div class="algo-icon-wrapper">
                        <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                            <path d="M12 2L2 7l10 5 10-5-10-5z"></path>
                            <path d="M2 17l10 5 10-5"></path>
                            <path d="M2 12l10 5 10-5"></path>
                        </svg>
                    </div>
                    <div class="algo-title">Random Forest</div>
                    <div class="algo-desc">Combines multiple decision tree predictors via bootstrap aggregating (bagging) to improve accuracy.</div>
                </div>
                <div class="algo-badge badge-classification" style="background-color:rgba(148, 163, 184, 0.15); color:#cbd5e1; border:1px solid rgba(148, 163, 184, 0.3);">Reg / Class</div>
            </div>
            
            <!-- 5. Support Vector Machine -->
            <div class="algo-card">
                <div>
                    <div class="algo-icon-wrapper">
                        <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                            <path d="M4 15s1-1 4-1 5 2 8 2 4-1 4-1V3s-1 1-4 1-5-2-8-2-4 1-4 1z"></path>
                            <line x1="4" y1="22" x2="4" y2="15"></line>
                        </svg>
                    </div>
                    <div class="algo-title">Support Vector Machine</div>
                    <div class="algo-desc">Finds an optimal separating hyperplane that maximizes the margin distance between classification classes.</div>
                </div>
                <div class="algo-badge badge-classification" style="background-color:rgba(148, 163, 184, 0.15); color:#cbd5e1; border:1px solid rgba(148, 163, 184, 0.3);">Reg / Class</div>
            </div>
            
            <!-- 6. K-Nearest Neighbors -->
            <div class="algo-card">
                <div>
                    <div class="algo-icon-wrapper">
                        <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                            <path d="M12 22c5.523 0 10-4.477 10-10S17.523 2 12 2 2 6.477 2 12s4.477 10 10 10z"></path>
                            <path d="M12 6v6l4 2"></path>
                        </svg>
                    </div>
                    <div class="algo-title">K-Nearest Neighbors</div>
                    <div class="algo-desc">Predicts outcomes based on the majority target values of the 'k' closest points in the feature space.</div>
                </div>
                <div class="algo-badge badge-classification" style="background-color:rgba(148, 163, 184, 0.15); color:#cbd5e1; border:1px solid rgba(148, 163, 184, 0.3);">Reg / Class</div>
            </div>
            
            <!-- 7. Naive Bayes -->
            <div class="algo-card">
                <div>
                    <div class="algo-icon-wrapper">
                        <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                            <circle cx="18" cy="18" r="3"></circle>
                            <circle cx="6" cy="6" r="3"></circle>
                            <path d="M13 6h3a2 2 0 0 1 2 2v7"></path>
                            <line x1="6" y1="9" x2="6" y2="21"></line>
                        </svg>
                    </div>
                    <div class="algo-title">Naive Bayes</div>
                    <div class="algo-desc">Calculates probabilistic class memberships based on Bayes' theorem under strict feature independence assumptions.</div>
                </div>
                <div class="algo-badge badge-classification">Classification</div>
            </div>
            
            <!-- 8. K-Means Clustering -->
            <div class="algo-card">
                <div>
                    <div class="algo-icon-wrapper">
                        <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                            <circle cx="12" cy="12" r="10"></circle>
                            <circle cx="8" cy="10" r="1"></circle>
                            <circle cx="16" cy="10" r="1"></circle>
                            <circle cx="12" cy="14" r="1"></circle>
                        </svg>
                    </div>
                    <div class="algo-title">K-Means Clustering</div>
                    <div class="algo-desc">Partitions dataset into K distinct subgroups by iteratively updating cluster centroids and distance metrics.</div>
                </div>
                <div class="algo-badge badge-clustering">Clustering</div>
            </div>
            
            <!-- 9. Gradient Boosting -->
            <div class="algo-card">
                <div>
                    <div class="algo-icon-wrapper">
                        <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                            <polyline points="23 6 13.5 15.5 8.5 10.5 1 18"></polyline>
                            <polyline points="17 6 23 6 23 12"></polyline>
                        </svg>
                    </div>
                    <div class="algo-title">Gradient Boosting</div>
                    <div class="algo-desc">Builds additive decision tree ensembles sequentially to minimize predictive loss residuals.</div>
                </div>
                <div class="algo-badge badge-classification" style="background-color:rgba(148, 163, 184, 0.15); color:#cbd5e1; border:1px solid rgba(148, 163, 184, 0.3);">Reg / Class</div>
            </div>
            
            <!-- 10. Neural Network -->
            <div class="algo-card">
                <div>
                    <div class="algo-icon-wrapper">
                        <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                            <circle cx="12" cy="12" r="3"></circle>
                            <circle cx="4" cy="5" r="2"></circle>
                            <circle cx="4" cy="12" r="2"></circle>
                            <circle cx="4" cy="19" r="2"></circle>
                            <circle cx="20" cy="5" r="2"></circle>
                            <circle cx="20" cy="12" r="2"></circle>
                            <circle cx="20" cy="19" r="2"></circle>
                            <line x1="6" y1="5" x2="9" y2="10.5"></line>
                            <line x1="6" y1="12" x2="9" y2="12"></line>
                            <line x1="6" y1="19" x2="9" y2="13.5"></line>
                            <line x1="15" y1="10.5" x2="18" y2="5"></line>
                            <line x1="15" y1="12" x2="18" y2="12"></line>
                            <line x1="15" y1="13.5" x2="18" y2="19"></line>
                        </svg>
                    </div>
                    <div class="algo-title">Neural Network</div>
                    <div class="algo-desc">Employs layers of computational nodes (neurons) connected to model highly complex non-linear patterns.</div>
                </div>
                <div class="algo-badge badge-classification" style="background-color:rgba(148, 163, 184, 0.15); color:#cbd5e1; border:1px solid rgba(148, 163, 184, 0.3);">Reg / Class</div>
            </div>
        </div>
    """, unsafe_allow_html=True)

# Footer
st.markdown("""
    <div class="footer-text">
        Boston Housing AI Lab &copy; 2026. Made with 💜 using Streamlit and Altair.
    </div>
""", unsafe_allow_html=True)
