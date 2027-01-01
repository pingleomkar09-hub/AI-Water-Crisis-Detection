import streamlit as st
import pandas as pd
import plotly.express as px
import joblib

from pathlib import Path

# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="AI Water Crisis Detection",
    page_icon="💧",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "water_model.pkl"

# -----------------------------------
# LOAD MACHINE LEARNING MODEL
# -----------------------------------

@st.cache_resource
def load_ml_model():
    if not MODEL_PATH.exists():
        return None

    saved_data = joblib.load(MODEL_PATH)

    return saved_data["model"], saved_data["features"]


loaded_model = load_ml_model()

# -----------------------------------
# MAIN DASHBOARD
# -----------------------------------

st.title("💧 AI Water Crisis Risk Detection System")

st.write(
    "Monitor water quality, detect water shortages "
    "and identify potential water crisis risks."
)

st.divider()

# -----------------------------------
# SIDEBAR INPUTS
# -----------------------------------

st.sidebar.header("Water Monitoring Inputs")

st.sidebar.subheader("Water Quality Parameters")

ph = st.sidebar.number_input(
    "Water pH",
    min_value=0.0,
    max_value=14.0,
    value=7.0
)

turbidity = st.sidebar.number_input(
    "Turbidity (NTU)",
    min_value=0.0,
    value=1.0
)

hardness = st.sidebar.number_input(
    "Hardness",
    min_value=0.0,
    value=200.0
)

solids = st.sidebar.number_input(
    "Total Dissolved Solids",
    min_value=0.0,
    value=20000.0
)

chloramines = st.sidebar.number_input(
    "Chloramines",
    min_value=0.0,
    value=7.0
)

sulfate = st.sidebar.number_input(
    "Sulfate",
    min_value=0.0,
    value=333.0
)

conductivity = st.sidebar.number_input(
    "Conductivity",
    min_value=0.0,
    value=400.0
)

organic_carbon = st.sidebar.number_input(
    "Organic Carbon",
    min_value=0.0,
    value=14.0
)

trihalomethanes = st.sidebar.number_input(
    "Trihalomethanes",
    min_value=0.0,
    value=66.0
)

oxygen = st.sidebar.number_input(
    "Dissolved Oxygen (mg/L)",
    min_value=0.0,
    max_value=20.0,
    value=7.0
)

st.sidebar.divider()

st.sidebar.subheader("Water Availability")

storage = st.sidebar.number_input(
    "Available Water Storage (litres)",
    min_value=0,
    value=50000
)

daily_usage = st.sidebar.number_input(
    "Daily Water Consumption (litres)",
    min_value=1,
    value=10000
)

rainfall = st.sidebar.number_input(
    "Monthly Rainfall (mm)",
    min_value=0.0,
    value=100.0
)

# -----------------------------------
# ANALYSIS BUTTON
# -----------------------------------

if st.button("🔍 Detect Water Crisis Risk"):

    # --------------------------------
    # WATER QUALITY RULE-BASED SCORE
    # --------------------------------

    quality_score = 0

    if ph < 6.5 or ph > 8.5:
        quality_score += 40

    if turbidity > 5:
        quality_score += 40
    elif turbidity > 1:
        quality_score += 15

    if oxygen < 5:
        quality_score += 20

    quality_score = min(100, quality_score)

    # --------------------------------
    # WATER SHORTAGE SCORE
    # --------------------------------

    shortage_score = 0

    days_remaining = storage / daily_usage

    if days_remaining < 3:
        shortage_score += 70
    elif days_remaining < 7:
        shortage_score += 40
    elif days_remaining < 15:
        shortage_score += 20

    if rainfall < 30:
        shortage_score += 20
    elif rainfall < 60:
        shortage_score += 10

    shortage_score = min(100, shortage_score)

    # --------------------------------
    # OVERALL RISK SCORE
    # --------------------------------

    overall_score = max(
        quality_score,
        shortage_score
    )

    if overall_score >= 60:
        risk = "HIGH RISK"
    elif overall_score >= 30:
        risk = "MEDIUM RISK"
    else:
        risk = "LOW RISK"

    # --------------------------------
    # DISPLAY RISK ANALYSIS
    # --------------------------------

    st.subheader("📊 Water Crisis Analysis")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Water Quality Score",
        f"{quality_score}/100"
    )

    col2.metric(
        "Water Shortage Score",
        f"{shortage_score}/100"
    )

    col3.metric(
        "Overall Risk Score",
        f"{overall_score}/100"
    )

    st.subheader("🚨 Risk Detection Result")

    if risk == "HIGH RISK":
        st.error(f"⚠️ {risk}")
    elif risk == "MEDIUM RISK":
        st.warning(f"⚠️ {risk}")
    else:
        st.success(f"✅ {risk}")

    st.write(
        f"Estimated water availability: "
        f"{days_remaining:.1f} days"
    )

    # --------------------------------
    # MACHINE LEARNING PREDICTION
    # --------------------------------

    st.divider()

    st.subheader("🤖 Machine Learning Water Quality Prediction")

    if loaded_model is None:

        st.error(
            "Trained model not found. "
            "Please run python model.py first."
        )

    else:

        model, model_features = loaded_model

        input_values = {
            "ph": ph,
            "Hardness": hardness,
            "Solids": solids,
            "Chloramines": chloramines,
            "Sulfate": sulfate,
            "Conductivity": conductivity,
            "Organic_carbon": organic_carbon,
            "Trihalomethanes": trihalomethanes,
            "Turbidity": turbidity
        }

        input_data = pd.DataFrame(
            [[input_values[feature] for feature in model_features]],
            columns=model_features
        )

        prediction = int(model.predict(input_data)[0])

        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(input_data)[0]

            classifier = model.named_steps["classifier"]

            class_index = list(classifier.classes_).index(1)

            potable_probability = float(
                probabilities[class_index] * 100
            )

            st.metric(
                "Predicted Potability Class Probability",
                f"{potable_probability:.2f}%"
            )

        if prediction == 1:

            st.success(
                "ML Prediction: Potable class (Class 1)"
            )

        else:

            st.error(
                "ML Prediction: Non-potable class (Class 0)"
            )

        st.info(
            "This is a prediction based on the Kaggle "
            "training dataset. It is not a drinking-water "
            "safety certificate. Laboratory testing is "
            "required to determine actual water safety."
        )

    # --------------------------------
    # RECOMMENDATIONS
    # --------------------------------

    st.divider()

    st.subheader("💡 Recommendations")

    if shortage_score >= 30:

        st.write(
            "- Reduce unnecessary water consumption."
        )

        st.write(
            "- Monitor reservoir and storage levels."
        )

        st.write(
            "- Plan alternative water supply arrangements."
        )

    if quality_score >= 30:

        st.write(
            "- Send water samples for laboratory testing."
        )

        st.write(
            "- Investigate possible contamination sources."
        )

    if quality_score < 30 and shortage_score < 30:

        st.write(
            "- Continue regular water monitoring."
        )

        st.write(
            "- Maintain water conservation practices."
        )

    # --------------------------------
    # RISK COMPARISON CHART
    # --------------------------------

    st.divider()

    st.subheader("📈 Water Risk Comparison")

    chart_data = pd.DataFrame({
        "Risk Type": [
            "Water Quality",
            "Water Shortage",
            "Overall Risk"
        ],

        "Score": [
            quality_score,
            shortage_score,
            overall_score
        ]
    })

    fig = px.bar(
        chart_data,
        x="Risk Type",
        y="Score",
        title="Water Crisis Risk Scores",
        range_y=[0, 100],
        text="Score"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # --------------------------------
    # PROJECT SUMMARY
    # --------------------------------

    st.divider()

    st.subheader("📋 Analysis Summary")

    summary = pd.DataFrame({
        "Parameter": [
            "Water Quality Score",
            "Water Shortage Score",
            "Overall Risk Score",
            "Water Availability",
            "Monthly Rainfall"
        ],

        "Result": [
            f"{quality_score}/100",
            f"{shortage_score}/100",
            f"{overall_score}/100",
            f"{days_remaining:.1f} days",
            f"{rainfall} mm"
        ]
    })

    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True
    )

# -----------------------------------
# PROJECT INFORMATION
# -----------------------------------

st.divider()

st.subheader("📌 Project Information")

st.write("Project: AI Water Crisis Risk Detection System")
st.write("SDG 6: Clean Water and Sanitation")
st.write(
    "Technologies: Python, Streamlit, Pandas, "
    "Plotly, Scikit-learn and Random Forest"
)

st.caption(
    "Educational prototype. Predictions and screening "
    "scores do not replace professional water testing."
)