import streamlit as st
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error

# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

# -------------------------------------------------
# HEADER
# -------------------------------------------------
st.markdown(
    """
    <h1 style='text-align: center;'>🏠 House Price Prediction</h1>
    <p style='text-align: center; font-size:18px;'>
    End-to-End Machine Learning App built with Streamlit
    </p>
    <hr>
    """,
    unsafe_allow_html=True
)

# -------------------------------------------------
# SIDEBAR (CONTROLS)
# -------------------------------------------------
st.sidebar.header("⚙️ Configuration")

uploaded_file = st.sidebar.file_uploader(
    "Upload House Price Dataset (CSV)",
    type=["csv"]
)

if uploaded_file is None:
    st.info("👈 Upload a dataset from the sidebar to get started.")
    st.stop()

df = pd.read_csv(uploaded_file)
df.columns = df.columns.str.strip()

target_col = st.sidebar.selectbox(
    "Select Target Column",
    df.columns
)

model_choice = st.sidebar.radio(
    "Select Model",
    ("Linear Regression", "Random Forest")
)

# -------------------------------------------------
# DATA OVERVIEW
# -------------------------------------------------
with st.expander("📄 Dataset Preview"):
    st.dataframe(df.head())

# -------------------------------------------------
# FEATURE ENGINEERING
# -------------------------------------------------
X = df.drop(columns=[target_col])
y = df[target_col]

cat_cols = X.select_dtypes(include=["object"]).columns
X = pd.get_dummies(X, columns=cat_cols, drop_first=True)

# -------------------------------------------------
# TRAIN TEST SPLIT
# -------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------------------------
# MODEL TRAINING
# -------------------------------------------------
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)

rf_model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)
rf_model.fit(X_train, y_train)

# -------------------------------------------------
# EVALUATION (TEST SET)
# -------------------------------------------------
lr_pred = lr_model.predict(X_test)
rf_pred = rf_model.predict(X_test)

lr_r2 = r2_score(y_test, lr_pred)
rf_r2 = r2_score(y_test, rf_pred)

lr_rmse = np.sqrt(mean_squared_error(y_test, lr_pred))
rf_rmse = np.sqrt(mean_squared_error(y_test, rf_pred))

# -------------------------------------------------
# CROSS VALIDATION
# -------------------------------------------------
st.subheader("🔁 Cross-Validation (5-Fold)")

lr_cv_scores = cross_val_score(
    LinearRegression(),
    X,
    y,
    cv=5,
    scoring="r2"
)

rf_cv_scores = cross_val_score(
    RandomForestRegressor(n_estimators=200, random_state=42),
    X,
    y,
    cv=5,
    scoring="r2"
)

cv_col1, cv_col2 = st.columns(2)

with cv_col1:
    st.markdown("### Linear Regression CV")
    st.write("Fold Scores:", np.round(lr_cv_scores, 3))
    st.write("Mean CV R²:", round(lr_cv_scores.mean(), 3))

with cv_col2:
    st.markdown("### Random Forest CV")
    st.write("Fold Scores:", np.round(rf_cv_scores, 3))
    st.write("Mean CV R²:", round(rf_cv_scores.mean(), 3))

# -------------------------------------------------
# METRICS (TEST SET)
# -------------------------------------------------
st.subheader("📊 Model Performance (Test Set)")

c1, c2 = st.columns(2)

with c1:
    st.markdown(
        f"""
        ### Linear Regression
        **R² Score:** {lr_r2:.3f}  
        **RMSE:** {lr_rmse:.2f}
        """
    )

with c2:
    st.markdown(
        f"""
        ### Random Forest
        **R² Score:** {rf_r2:.3f}  
        **RMSE:** {rf_rmse:.2f}
        """
    )

# -------------------------------------------------
# FEATURE IMPORTANCE
# -------------------------------------------------
st.subheader("📈 Feature Importance (Random Forest)")

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf_model.feature_importances_
}).sort_values(by="Importance", ascending=False)

st.dataframe(feature_importance.head(10), use_container_width=True)

# -------------------------------------------------
# PREDICTION SECTION
# -------------------------------------------------
st.subheader("🔢 Predict House Price")

with st.form("prediction_form"):
    cols = st.columns(3)
    user_input = {}

    for i, col in enumerate(X.columns):
        user_input[col] = cols[i % 3].number_input(
            col,
            value=float(X[col].mean())
        )

    submit = st.form_submit_button("💰 Predict Price")

if submit:
    input_df = pd.DataFrame([user_input])

    if model_choice == "Linear Regression":
        prediction = lr_model.predict(input_df)[0]
    else:
        prediction = rf_model.predict(input_df)[0]

    st.success(f"🏷️ Estimated House Price: ₹ {prediction:,.2f}")

# -------------------------------------------------
# FOOTER
# -------------------------------------------------
st.markdown("---")
st.markdown(
    "<p style='text-align:center;'>Built with ❤️ using Streamlit & Scikit-Learn</p>",
    unsafe_allow_html=True
)
