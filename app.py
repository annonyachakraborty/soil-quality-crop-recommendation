from pathlib import Path
import re
import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Soil & Crop Analytics",
    layout="wide"
)

@st.cache_resource
def load_model():
    return joblib.load(
        BASE_DIR / "models" / "crop_model.pkl"
    )

@st.cache_data
def load_dataset():
    return pd.read_csv(
        BASE_DIR / "dataset" / "Crop_recommendation.csv"
    )

model = load_model()
dataset = load_dataset()

report_path = BASE_DIR / "reports" / "model_evaluation.txt"
report = report_path.read_text(encoding="utf-8")
match = re.search(r"Accuracy:\s*([\d.]+%)", report)
accuracy = match.group(1) if match else "Unavailable"

st.markdown("""
<div style="
    background-color:#183D30;
    padding:30px;
    border-radius:12px;
    color:white;
">
    <p style="font-size:12px;color:#BBDECD;">
        AGRICULTURAL DECISION SUPPORT SYSTEM
    </p>
    <h1 style="color:white;padding:0;">
        Soil & Crop Analytics
    </h1>
    <p style="color:#D6E9DF;">
        Intelligent crop recommendation using machine learning
    </p>
</div>
""", unsafe_allow_html=True)

st.write("")

c1, c2, c3 = st.columns(3)

c1.metric("Dataset Samples", f"{len(dataset):,}")
c2.metric("Crop Varieties", dataset["label"].nunique())
c3.metric("Test Accuracy", accuracy)

st.caption(
    "Accuracy measured on the held-out test dataset."
)

st.divider()

st.subheader("01. Soil & Environmental Parameters")

with st.form("soil_form"):

    col1, col2 = st.columns(2)

    with col1:
        nitrogen = st.number_input(
            "Nitrogen (N)", 0.0, 300.0, 7.0
        )

        phosphorus = st.number_input(
            "Phosphorus (P)", 0.0, 300.0, 6.0
        )

        potassium = st.number_input(
            "Potassium (K)", 0.0, 300.0, 50.0
        )

        temperature = st.number_input(
            "Temperature (C)", -20.0, 70.0, 20.0
        )

    with col2:
        humidity = st.number_input(
            "Humidity (%)", 0.0, 100.0, 50.0
        )

        ph = st.number_input(
            "Soil pH", 0.0, 14.0, 6.0
        )

        rainfall = st.number_input(
            "Rainfall (mm)", 0.0, 1000.0, 120.0
        )

    submitted = st.form_submit_button(
        "Analyze Soil & Recommend Crop",
        type="primary",
        use_container_width=True
    )

if submitted:

    input_data = pd.DataFrame([{
        "N": nitrogen,
        "P": phosphorus,
        "K": potassium,
        "temperature": temperature,
        "humidity": humidity,
        "ph": ph,
        "rainfall": rainfall
    }])

    invalid = []

    for feature in input_data.columns:
        value = input_data.iloc[0][feature]
        minimum = dataset[feature].min()
        maximum = dataset[feature].max()

        if not minimum <= value <= maximum:
            invalid.append(
                f"{feature}: expected "
                f"{minimum:.2f} to {maximum:.2f}"
            )

    st.divider()
    st.subheader("02. Analysis Results")

    if invalid:

        st.error(
            "Prediction unavailable. Some inputs "
            "are outside the dataset range."
        )

        for item in invalid:
            st.write("- " + item)

    else:

        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]
        confidence = float(max(probabilities))

        if ph < 7:
            reaction = "Acidic"
        elif ph > 7:
            reaction = "Alkaline"
        else:
            reaction = "Neutral"

        r1, r2, r3 = st.columns(3)

        r1.metric(
            "Top Predicted Crop",
            prediction.title()
        )

        r2.metric(
            "Model Probability",
            f"{confidence * 100:.1f}%"
        )

        r3.metric("Soil pH", f"{ph:.2f}")

        if confidence < 0.50:
            st.warning(
                "Low model confidence. "
                "This prediction should not be "
                "treated as a reliable recommendation."
            )

        results = pd.DataFrame({
            "Crop": model.classes_,
            "Probability": probabilities
        })

        results = results[
            results["Probability"] > 0
        ]

        results = results.sort_values(
            "Probability",
            ascending=False
        ).head(3)

        st.subheader("Crop Prediction Distribution")

        for _, row in results.iterrows():

            probability = float(row["Probability"])

            st.write(
                f"**{row['Crop'].title()}** "
                f"- {probability * 100:.2f}%"
            )

            st.progress(probability)

        st.subheader("03. Basic Soil Assessment")

        st.info(f"Soil Reaction: {reaction}")

        st.caption(
            "This assessment is based on pH only. "
            "It is not a complete soil quality classification."
        )

        st.caption(
            "Model probabilities are not guarantees "
            "of real-world crop suitability."
        )

with st.expander("About the Machine Learning Model"):

    st.write("Algorithm: Random Forest Classifier")
    st.write("Training samples: 1760")
    st.write("Testing samples: 440")
    st.write("Test accuracy: " + accuracy)

    st.text(report)

st.divider()

st.caption(
    "Academic Project | Python | Random Forest | Streamlit"
)
