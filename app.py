import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Industrial Machine Health",
    page_icon="⚙️",
    layout="wide"
)

st.title("⚙️ Industrial Machine Health & Maintenance Priority")
st.write("ML-based Machine Failure Prediction and Maintenance Dashboard")

# ---------------- DATA UPLOAD ----------------

st.sidebar.header("Upload Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload predictive_maintenance.csv",
    type=["csv"]
)

if uploaded_file is None:
    st.info("Please upload your predictive_maintenance.csv file to start.")
    st.stop()

df = pd.read_csv(uploaded_file)

st.success("Dataset uploaded successfully!")

# ---------------- DATA VALIDATION ----------------

required_columns = [
    "Target", "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

missing = [c for c in required_columns if c not in df.columns]

if missing:
    st.error(f"Missing columns: {missing}")
    st.stop()

df = df.dropna(subset=["Target"]).copy()
df["Target"] = df["Target"].astype(int)

if df["Target"].nunique() < 2 or df["Target"].value_counts().min() < 2:
    st.error("The dataset needs at least two examples of each Target class.")
    st.stop()

# ---------------- DATA PREPROCESSING ----------------

X = df.drop(
    columns=["UDI", "Product ID", "Target", "Failure Type"],
    errors="ignore"
)

y = df["Target"]

X = pd.get_dummies(X, columns=["Type"], drop_first=False)
X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(X.median(numeric_only=True)).fillna(0)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ---------------- RANDOM FOREST MODEL ----------------

with st.spinner("Training Random Forest model..."):

    rf_model = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    rf_model.fit(X_train, y_train)

    y_pred = rf_model.predict(X_test)
    y_prob = rf_model.predict_proba(X_test)[:, 1]

st.success("Random Forest model trained!")

# ---------------- ISOLATION FOREST ----------------

with st.spinner("Detecting machine anomalies..."):

    iso_model = IsolationForest(
        contamination=0.03,
        random_state=42
    )

    iso_model.fit(X_train)

    raw_anomaly = -iso_model.decision_function(X)

# ---------------- SCORING FUNCTIONS ----------------

def normalize(series):
    series = pd.Series(series, index=df.index, dtype=float)

    if series.max() == series.min():
        return pd.Series(0.0, index=df.index)

    return (
        (series - series.min()) /
        (series.max() - series.min())
    ) * 100

# Failure probability
df["Failure Probability"] = (
    rf_model.predict_proba(X)[:, 1] * 100
)

# Anomaly score
df["Anomaly Score"] = normalize(raw_anomaly)

# Tool wear
tool_wear = normalize(df["Tool wear [min]"])

# Temperature stress
temp_difference = (
    df["Process temperature [K]"] -
    df["Air temperature [K]"]
)

temp_stress = normalize(temp_difference)

# Torque stress
torque_stress = normalize(df["Torque [Nm]"])

# Operating stress
df["Operating Stress"] = (
    0.5 * temp_stress +
    0.5 * torque_stress
)

# Maintenance Priority Score
df["Maintenance Priority Score"] = (
    0.50 * df["Failure Probability"] +
    0.25 * df["Anomaly Score"] +
    0.15 * tool_wear +
    0.10 * df["Operating Stress"]
)

# Machine Health Score
df["Health Score"] = (
    100 - df["Maintenance Priority Score"]
)

# Predicted failure
df["Predicted Failure"] = rf_model.predict(X)

# ---------------- RISK CLASSIFICATION ----------------

def classify_risk(score):

    if score >= 80:
        return "Critical"

    elif score >= 60:
        return "High"

    elif score >= 40:
        return "Medium"

    else:
        return "Low"

df["Risk Level"] = (
    df["Maintenance Priority Score"].apply(classify_risk)
)

# ---------------- SIDEBAR FILTER ----------------

st.sidebar.header("Risk Filter")

risk_filter = st.sidebar.multiselect(
    "Select Risk Level",
    ["Critical", "High", "Medium", "Low"],
    default=["Critical", "High", "Medium", "Low"]
)

filtered_df = df[df["Risk Level"].isin(risk_filter)]

# ---------------- KPI DASHBOARD ----------------

st.header("Machine Health Dashboard")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Machines", len(df))

c2.metric("Actual Failures", int(df["Target"].sum()))

c3.metric(
    "Critical Machines",
    int((df["Risk Level"] == "Critical").sum())
)

c4.metric(
    "Average Health Score",
    round(df["Health Score"].mean(), 2)
)

# ---------------- DASHBOARD TABS ----------------

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Dashboard",
    "Failure Analysis",
    "Maintenance Ranking",
    "ML Model Performance",
    "Download Results"
])

# ---------------- TAB 1: DASHBOARD ----------------

with tab1:

    st.subheader("Risk Distribution")

    risk_counts = filtered_df["Risk Level"].value_counts()

    fig = px.pie(
        values=risk_counts.values,
        names=risk_counts.index,
        title="Machine Risk Distribution",
        hole=0.4
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Machine Priority Scores")

    fig = px.histogram(
        filtered_df,
        x="Maintenance Priority Score",
        color="Risk Level",
        title="Maintenance Priority Distribution"
    )

    st.plotly_chart(fig, use_container_width=True)

# ---------------- TAB 2: FAILURE ANALYSIS ----------------

with tab2:

    st.subheader("Actual Failure Distribution")

    failure_counts = df["Target"].map({
        0: "No Failure",
        1: "Failure"
    }).value_counts()

    fig = px.bar(
        x=failure_counts.index,
        y=failure_counts.values,
        labels={"x": "Machine Status", "y": "Count"},
        title="Failure vs No Failure"
    )

    st.plotly_chart(fig, use_container_width=True)

    if "Failure Type" in df.columns:

        failure_types = df[
            df["Failure Type"].notna() &
            (df["Failure Type"] != "No Failure")
        ]["Failure Type"].value_counts()

        fig = px.bar(
            x=failure_types.index,
            y=failure_types.values,
            title="Failure Type Analysis",
            labels={"x": "Failure Type", "y": "Count"}
        )

        st.plotly_chart(fig, use_container_width=True)

# ---------------- TAB 3: MAINTENANCE RANKING ----------------

with tab3:

    st.subheader("Machines Requiring Maintenance")

    ranking = filtered_df.sort_values(
        "Maintenance Priority Score",
        ascending=False
    )

    st.dataframe(ranking, use_container_width=True)

    top20 = ranking.head(20)

    if not top20.empty:

        label = (
            "Product ID"
            if "Product ID" in top20.columns
            else top20.index.astype(str)
        )

        fig = px.bar(
            top20,
            x=label,
            y="Maintenance Priority Score",
            color="Risk Level",
            title="Top 20 Maintenance Priority Machines"
        )

        fig.update_layout(xaxis_tickangle=-45)

        st.plotly_chart(fig, use_container_width=True)

# ---------------- TAB 4: MODEL PERFORMANCE ----------------

with tab4:

    st.subheader("Random Forest Model Evaluation")

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_prob)

    a, b, c, d, e = st.columns(5)

    a.metric("Accuracy", f"{accuracy:.3f}")
    b.metric("Precision", f"{precision:.3f}")
    c.metric("Recall", f"{recall:.3f}")
    d.metric("F1 Score", f"{f1:.3f}")
    e.metric("ROC-AUC", f"{auc:.3f}")

    st.subheader("Confusion Matrix")

    cm = confusion_matrix(y_test, y_pred)

    fig = px.imshow(
        cm,
        text_auto=True,
        title="Confusion Matrix",
        labels=dict(
            x="Predicted",
            y="Actual",
            color="Count"
        )
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Feature Importance")

    importance = pd.Series(
        rf_model.feature_importances_,
        index=X.columns
    ).sort_values(ascending=True)

    fig = px.bar(
        x=importance.values,
        y=importance.index,
        orientation="h",
        title="Important Machine Failure Features"
    )

    st.plotly_chart(fig, use_container_width=True)

# ---------------- TAB 5: DOWNLOAD ----------------

with tab5:

    st.subheader("Download Machine Health Results")

    st.dataframe(df.head(20), use_container_width=True)

    csv = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Results CSV",
        data=csv,
        file_name="machine_health_results.csv",
        mime="text/csv"
    )

st.success("Machine Health Analysis Completed!")

st.caption(
    "Maintenance Priority Score is a project-defined heuristic. "
    "Validate real-world maintenance decisions with qualified experts."
)