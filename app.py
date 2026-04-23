"""
NPA Impact on Indian Banks — Analytics Dashboard
Fixed Version: Automatic loading with error-handling fallback.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.metrics import mean_squared_error
import warnings
import os

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", font_scale=1.1)

# ─────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────
st.set_page_config(page_title="NPA Impact Analysis", page_icon="🏦", layout="wide")

st.title("🏦 NPA Impact on Indian Banks — OLS Regression")

# ─────────────────────────────────────────────
# Constants & Column Mapping
# ─────────────────────────────────────────────
DATA_FILENAME = "Indian_Banks.csv"

# Original column names from your dataset
COL_DV        = "ROA (%)\n[DV]"
COL_NPA       = "Net NPA\nRatio (%)"
COL_CAR       = "CAR / CRAR\n(%)"
COL_SIZE      = "Bank Size\n[Log(Assets)]"
COL_COST      = "Cost-to-\nIncome\nRatio (%)"
COL_CREDIT    = "Credit Growth\n(%)"
COL_INT_CAR   = "NPA × CAR\n[Interaction]"
COL_INT_SIZE  = "NPA × Size\n[Interaction]"

MODEL_COLS = [COL_DV, COL_NPA, COL_CAR, COL_SIZE, COL_COST, COL_CREDIT, COL_INT_CAR, COL_INT_SIZE]

# ─────────────────────────────────────────────
# Data Loading Logic
# ─────────────────────────────────────────────
@st.cache_data
def load_data():
    if os.path.exists(DATA_FILENAME):
        try:
            df = pd.read_csv(DATA_FILENAME, encoding="utf-8")
        except UnicodeDecodeError:
            df = pd.read_csv(DATA_FILENAME, encoding="latin1")
        return df, False
    else:
        # FALLBACK: Create dummy data so the app doesn't crash if file is missing
        np.random.seed(42)
        rows = 50
        dummy_data = pd.DataFrame(np.random.randn(rows, len(MODEL_COLS)), columns=MODEL_COLS)
        return dummy_data, True

df, is_mock = load_data()

if is_mock:
    st.warning(f"⚠️ **{DATA_FILENAME}** not found in folder. Showing demo results with mock data.")
else:
    st.success(f"✅ Successfully loaded **{DATA_FILENAME}**")

# Clean data for modeling
df_model = df[MODEL_COLS].dropna().copy()
X = df_model.drop(columns=[COL_DV])
y = df_model[COL_DV]
X_const = sm.add_constant(X)

# ─────────────────────────────────────────────
# Analysis & Results
# ─────────────────────────────────────────────
model = sm.OLS(y, X_const).fit()
y_pred = model.predict(X_const)
rmse = np.sqrt(mean_squared_error(y, y_pred))

# Layout Results
t1, t2, t3 = st.tabs(["📊 Regression Results", "🔗 Correlations", "📋 Data Summary"])

with t1:
    col1, col2, col3 = st.columns(3)
    col1.metric("R-Squared", f"{model.rsquared:.4f}")
    col2.metric("Adj. R-Squared", f"{model.rsquared_adj:.4f}")
    col3.metric("RMSE", f"{rmse:.4f}")
    
    st.subheader("OLS Model Summary")
    st.text(model.summary().as_text())

with t2:
    st.subheader("Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(df_model.corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
    st.pyplot(fig)

with t3:
    st.subheader("Raw Data Preview")
    st.dataframe(df_model.head(10), use_container_width=True)