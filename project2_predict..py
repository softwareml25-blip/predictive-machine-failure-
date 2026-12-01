import streamlit as st
import pandas as pd
import joblib
from datetime import datetime


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Predictive Maintenance",
    page_icon="🔧",
    layout="wide"
)


# ============================================================
# 2. LOAD SAVED MODEL
# ============================================================

system = joblib.load(
    "predictive_machine_failure.joblit"
)

model = system["model"]
threshold = float(system["threshold"]["threshold"])


# ============================================================
# 3. LOAD FEATURE IMPORTANCE
# ============================================================

try:

    importance_df = pd.read_csv(
        "feature_importance.csv"
    )

except FileNotFoundError:

    importance_df = None


# ============================================================
# 4. CREATE SESSION STATE FOR HISTORY
# ============================================================

if "history" not in st.session_state:

    st.session_state.history = []


# ============================================================
# 5. TITLE
# ============================================================

st.title("🔧 Predictive Maintenance System")

st.write(
    "Enter machine operating conditions to estimate "
    "the probability of machine failure."
)


# ============================================================
# 6. SIDEBAR
# ============================================================

with st.sidebar:

    st.header("System Information")

    st.write(
        "Model: Random Forest"
    )

    st.write(
        f"Decision Threshold: "
        f"{threshold * 100:.2f}%"
    )

    st.write(
        "Target: Machine Failure"
    )

    st.write(
        "0 = No Failure"
    )

    st.write(
        "1 = Failure"
    )


# ============================================================
# 7. MACHINE INPUT FORM
# ============================================================

with st.form("machine_form"):

    st.subheader("Enter Machine Information")

    col1, col2 = st.columns(2)


    # --------------------------------------------------------
    # LEFT COLUMN
    # --------------------------------------------------------

    with col1:

        air_temperature = st.number_input(
            "Air Temperature [K]",
            min_value=250.0,
            max_value=350.0,
            value=298.5,
            step=0.1
        )

        process_temperature = st.number_input(
            "Process Temperature [K]",
            min_value=250.0,
            max_value=400.0,
            value=308.2,
            step=0.1
        )

        rotational_speed = st.number_input(
            "Rotational Speed [rpm]",
            min_value=0.0,
            max_value=5000.0,
            value=1500.0,
            step=10.0
        )

        torque = st.number_input(
            "Torque [Nm]",
            min_value=0.0,
            max_value=200.0,
            value=40.0,
            step=0.1
        )


    # --------------------------------------------------------
    # RIGHT COLUMN
    # --------------------------------------------------------

    with col2:

        tool_wear = st.number_input(
            "Tool Wear [min]",
            min_value=0.0,
            max_value=300.0,
            value=100.0,
            step=1.0
        )

        machine_type = st.selectbox(
            "Machine Type",
            ["L", "M", "H"]
        )


    # --------------------------------------------------------
    # SUBMIT BUTTON
    # --------------------------------------------------------

    submitted = st.form_submit_button(
        "🔍 Predict Machine Failure"
    )


# ============================================================
# 8. PREDICTION
# ============================================================

if submitted:


    # ========================================================
    # 8.1 INPUT VALIDATION
    # ========================================================

    if process_temperature < air_temperature:

        st.error(
            "Process temperature cannot be lower "
            "than air temperature."
        )

        st.stop()


    # ========================================================
    # 8.2 FEATURE ENGINEERING
    # ========================================================

    temperature_difference = (
        process_temperature
        - air_temperature
    )

    torque_rpm = (
        torque
        * rotational_speed
    )


    # ========================================================
    # 8.3 CREATE NEW MACHINE DATAFRAME
    # ========================================================

    new_machine = pd.DataFrame({

        "Air temperature [K]": [
            air_temperature
        ],

        "Process temperature [K]": [
            process_temperature
        ],

        "Rotational speed [rpm]": [
            rotational_speed
        ],

        "Temperature difference": [
            temperature_difference
        ],

        "Tool wear [min]": [
            tool_wear
        ],

        "Torque [Nm]": [
            torque
        ],

        "Torque_RPM": [
            torque_rpm
        ],

        "Type": [
            machine_type
        ]
    })


    # ========================================================
    # 8.4 PREDICT FAILURE PROBABILITY
    # ========================================================

    failure_probability = (
        model.predict_proba(
            new_machine
        )[0][1]
    )


    # ========================================================
    # 8.5 APPLY SAVED THRESHOLD
    # ========================================================

    prediction = int(
        failure_probability >= threshold
    )


    # ========================================================
    # 8.6 CONVERT PROBABILITY TO PERCENTAGE
    # ========================================================

    probability_percent = (
        failure_probability * 100
    )


    # ========================================================
    # 8.7 DETERMINE RISK LEVEL
    # ========================================================

    if failure_probability >= 0.70:

        risk_level = "HIGH RISK"

    elif failure_probability >= 0.40:

        risk_level = "MEDIUM RISK"

    else:

        risk_level = "LOW RISK"


    # ========================================================
    # 8.8 MACHINE STATUS
    # ========================================================

    if prediction == 1:

        machine_status = "FAILURE WARNING"

    else:

        machine_status = "NO FAILURE"


    # ========================================================
    # 8.9 SAVE PREDICTION IN HISTORY
    # ========================================================

    record = {

        "Time": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        ),

        "Air Temperature": air_temperature,

        "Process Temperature": process_temperature,

        "Rotational Speed": rotational_speed,

        "Torque": torque,

        "Tool Wear": tool_wear,

        "Machine Type": machine_type,

        "Failure Probability (%)": round(
            probability_percent,
            2
        ),

        "Risk Level": risk_level,

        "Prediction": machine_status
    }


    st.session_state.history.append(
        record
    )


    # ========================================================
    # 9. DISPLAY MACHINE HEALTH REPORT
    # ========================================================

    st.subheader("Machine Health Report")


    result_col1, result_col2, result_col3 = st.columns(3)


    # --------------------------------------------------------
    # FAILURE PROBABILITY
    # --------------------------------------------------------

    with result_col1:

        st.metric(
            "Failure Probability",
            f"{probability_percent:.2f}%"
        )


    # --------------------------------------------------------
    # THRESHOLD
    # --------------------------------------------------------

    with result_col2:

        st.metric(
            "Decision Threshold",
            f"{threshold * 100:.2f}%"
        )


    # --------------------------------------------------------
    # MACHINE STATUS
    # --------------------------------------------------------

    with result_col3:

        st.metric(
            "Machine Status",
            machine_status
        )


    # ========================================================
    # 10. PROBABILITY BAR
    # ========================================================

    st.write("Failure Probability")

    st.progress(
        float(failure_probability)
    )


    # ========================================================
    # 11. RISK LEVEL
    # ========================================================

    if risk_level == "HIGH RISK":

        st.error(
            "🚨 HIGH RISK: Machine failure warning."
        )

    elif risk_level == "MEDIUM RISK":

        st.warning(
            "⚠️ MEDIUM RISK: Machine should be inspected."
        )

    else:

        st.success(
            "✅ LOW RISK: No machine failure predicted."
        )


    # ========================================================
    # 12. COMPARE PROBABILITY WITH THRESHOLD
    # ========================================================

    st.write(
        f"Model probability: "
        f"{probability_percent:.2f}%"
    )

    st.write(
        f"Decision threshold: "
        f"{threshold * 100:.2f}%"
    )

    if failure_probability >= threshold:

        st.error(
            "Probability is above the decision threshold."
        )

    else:

        st.success(
            "Probability is below the decision threshold."
        )


    # ========================================================
    # 13. CALCULATED FEATURES
    # ========================================================

    with st.expander(
        "View Calculated Features"
    ):

        st.write(
            "Temperature Difference:",
            f"{temperature_difference:.2f} K"
        )

        st.write(
            "Torque × RPM:",
            f"{torque_rpm:.2f}"
        )


    # ========================================================
    # 14. INPUT SUMMARY
    # ========================================================

    with st.expander(
        "View Machine Input"
    ):

        st.dataframe(
            new_machine,
            use_container_width=True
        )


# ============================================================
# 15. PREDICTION HISTORY
# ============================================================

st.subheader("📋 Prediction History")


if len(st.session_state.history) > 0:

    history_df = pd.DataFrame(
        st.session_state.history
    )

    st.dataframe(
        history_df,
        use_container_width=True
    )


    # --------------------------------------------------------
    # HISTORY STATISTICS
    # --------------------------------------------------------

    total_predictions = len(
        st.session_state.history
    )

    failure_predictions = sum(
        record["Prediction"] == "FAILURE WARNING"
        for record in st.session_state.history
    )

    normal_predictions = (
        total_predictions
        - failure_predictions
    )


    history_col1, history_col2, history_col3 = st.columns(3)


    with history_col1:

        st.metric(
            "Total Predictions",
            total_predictions
        )


    with history_col2:

        st.metric(
            "Failure Warnings",
            failure_predictions
        )


    with history_col3:

        st.metric(
            "No Failure",
            normal_predictions
        )


    # --------------------------------------------------------
    # CLEAR HISTORY
    # --------------------------------------------------------

    if st.button(
        "🗑️ Clear Prediction History"
    ):

        st.session_state.history = []

        st.rerun()


else:

    st.info(
        "No predictions have been made yet."
    )


# ============================================================
# 16. FEATURE IMPORTANCE
# ============================================================

st.subheader(
    "📊 Model Feature Importance"
)


if importance_df is not None:

    # --------------------------------------------------------
    # SORT IMPORTANCE
    # --------------------------------------------------------

    importance_df = importance_df.sort_values(
        "Importance",
        ascending=False
    )


    # --------------------------------------------------------
    # DISPLAY TABLE
    # --------------------------------------------------------

    st.dataframe(
        importance_df,
        use_container_width=True
    )


    # --------------------------------------------------------
    # TOP 5 FEATURES
    # --------------------------------------------------------

    st.write(
        "Top 5 Important Features"
    )

    top_features = importance_df.head(5)

    st.dataframe(
        top_features,
        use_container_width=True
    )


    # --------------------------------------------------------
    # FEATURE IMPORTANCE CHART
    # --------------------------------------------------------

    st.write(
        "Feature Importance Chart"
    )

    chart_df = (
        top_features
        .set_index("Feature")[
            ["Importance"]
        ]
    )

    st.bar_chart(
        chart_df
    )

else:

    st.info(
        "feature_importance.csv was not found. "
        "Run the training script first to generate it."
    )


# ============================================================
# 17. FOOTER
# ============================================================

st.write("---")

st.caption(
    "Predictive Maintenance System | "
    "Machine Learning Project"
)