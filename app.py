
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

# =====================================
# 1. PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Predictive Maintenance",
    page_icon="⚙️",
    layout="wide"
)

st.markdown("""
<style>
.main-header {
    font-size: 2rem;
    font-weight: 700;
    color: #1E3A8A;
}
.sub-header {
    color: #6B7280;
    font-size: 1rem;
}
</style>
""", unsafe_allow_html=True)


# =====================================
# 2. LOAD MODELS
# =====================================

@st.cache_resource
def load_models():
    binary = joblib.load("models/binary_pipeline.pkl")
    failure_type = joblib.load("models/failure_type_pipeline.pkl")
    return binary, failure_type

try:
    binary_pipeline, failure_type_pipeline = load_models()
except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()


# =====================================
# 3. SESSION STATE
# =====================================

if "history" not in st.session_state:
    st.session_state.history = []


# =====================================
# 4. HEADER
# =====================================

st.markdown(
    '<p class="main-header">⚙️ Intelligent Machine Health Monitor</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="sub-header">Predictive maintenance using XGBoost & Random Forest</p>',
    unsafe_allow_html=True
)


# =====================================
# 5. SIDEBAR INPUTS
# =====================================

with st.sidebar:

    st.title("Sensor Inputs")

    st.caption("Adjust machine telemetry values.")

    machine_type = st.selectbox(
        "Machine Type",
        ["L (Low)", "M (Medium)", "H (High)"]
    )[0]

    air_temp = st.slider(
        "Air Temperature [K]",
        290.0, 310.0, 298.1, 0.1
    )

    process_temp = st.slider(
        "Process Temperature [K]",
        300.0, 320.0, 308.6, 0.1
    )

    rotational_speed = st.slider(
        "Rotational Speed [rpm]",
        1000.0, 3000.0, 1551.0, 1.0
    )

    torque = st.slider(
        "Torque [Nm]",
        10.0, 100.0, 42.8, 0.1
    )

    tool_wear = st.slider(
        "Tool Wear [min]",
        0.0, 300.0, 0.0, 1.0
    )

    predict_btn = st.button(
        "Run Diagnostic Check 🚀",
        type="primary",
        use_container_width=True
    )


# =====================================
# 6. CURRENT TELEMETRY
# =====================================

st.markdown("### 📊 Current Telemetry")

col1, col2, col3, col4, col5 = st.columns(5)

col1.metric("Machine Type", machine_type)
col2.metric("Air Temp", f"{air_temp:.1f} K")
col3.metric("Process Temp", f"{process_temp:.1f} K")
col4.metric("Speed", f"{rotational_speed:.0f} rpm")
col5.metric("Torque", f"{torque:.1f} Nm")

st.divider()


# =====================================
# 7. FEATURE ENGINEERING
# =====================================

temp_diff = process_temp - air_temp

mechanical_power = rotational_speed * torque

wear_ratio = tool_wear / (rotational_speed + 1e-5)

torque_speed_ratio = torque / (rotational_speed + 1e-5)

normalized_tool_wear = tool_wear / 253.0

features = [
    machine_type,
    air_temp,
    process_temp,
    rotational_speed,
    torque,
    tool_wear,
    temp_diff,
    mechanical_power,
    wear_ratio,
    torque_speed_ratio,
    normalized_tool_wear
]

feature_names = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Temperature Difference",
    "Mechanical Power",
    "Wear Ratio",
    "Torque-Speed Ratio",
    "Normalized Tool Wear"
]

features_df = pd.DataFrame(
    [features],
    columns=feature_names
)


# =====================================
# 9. DIAGNOSTIC PREDICTION
# =====================================

if predict_btn:

    try:

        binary_pred = int(
            binary_pipeline.predict(features_df)[0]
        )

        binary_prob = float(
            binary_pipeline.predict_proba(features_df)[0][1]
        )

        fail_type = "N/A"

        if binary_pred == 1:
            fail_type = failure_type_pipeline.predict(
                features_df
            )[0]

        status = "Failure" if binary_pred == 1 else "Normal"

        # Save history

        st.session_state.history.append({
            "Machine Type": machine_type,
            "Air Temp": air_temp,
            "Process Temp": process_temp,
            "Speed": rotational_speed,
            "Torque": torque,
            "Tool Wear": tool_wear,
            "Failure Risk": f"{binary_prob:.2%}",
            "Status": status,
            "Failure Type": fail_type
        })

        # Diagnostic report

        st.divider()

        st.markdown("### 🩺 Diagnostic Report")

        result_col1, result_col2 = st.columns(2)

        with result_col1:

            if binary_pred == 0:
                st.success("✅ STATUS: OPTIMAL")
            else:
                st.error("⚠️ STATUS: CRITICAL")

        with result_col2:

            st.metric(
                "Failure Risk",
                f"{binary_prob:.2%}"
            )

        # Failure recommendations

        if binary_pred == 1:

            recommendations = {
                "TWF": "Inspect tool wear and schedule tool replacement.",
                "HDF": "Inspect the cooling system and thermal conditions.",
                "PWF": "Check power supply, motor voltage and connections.",
                "OSF": "Inspect machine loading and operating torque.",
                "RNF": "Perform a comprehensive machine inspection."
            }

            st.markdown(
                f"**Predicted Failure Mode:** {fail_type}"
            )

            st.warning(
                recommendations.get(
                    fail_type,
                    "Perform standard maintenance inspection."
                )
            )

        else:
            st.info("No failure detected. Continue routine monitoring.")

        # Advanced diagnostics

        with st.expander("Advanced Diagnostics"):

            st.dataframe(
                pd.DataFrame({
                    "Feature": [
                        "Temperature Difference",
                        "Mechanical Power",
                        "Wear Ratio",
                        "Torque-Speed Ratio",
                        "Normalized Tool Wear"
                    ],
                    "Value": [
                        temp_diff,
                        mechanical_power,
                        wear_ratio,
                        torque_speed_ratio,
                        normalized_tool_wear
                    ]
                }),
                hide_index=True,
                use_container_width=True
            )

    except Exception as e:
        st.error(f"Prediction error: {e}")


# =====================================
# 10. PREDICTION HISTORY
# =====================================

if st.session_state.history:

    st.divider()

    st.markdown("### 📋 Prediction History")

    history_df = pd.DataFrame(st.session_state.history)

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )

    col1, col2 = st.columns(2)

    with col1:
        st.download_button(
            "Download CSV",
            history_df.to_csv(index=False).encode("utf-8"),
            "prediction_history.csv",
            "text/csv",
            use_container_width=True
        )

    with col2:
        if st.button("Clear History", use_container_width=True):
            st.session_state.history = []
            st.rerun()


# =====================================
# 11. FOOTER
# =====================================

st.divider()

st.caption(
    "Intelligent Machine Health Monitor | "
    "Powered by XGBoost, Random Forest & Streamlit"
)
