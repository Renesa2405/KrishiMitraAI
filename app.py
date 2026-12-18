import os
import pickle
import pandas as pd
import streamlit as st
from google import genai

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="KrishiMitra AI",
    page_icon="🌱",
    layout="wide",
)

# ==========================================
# 2. LOAD MODEL AND DATASET
# ==========================================


@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as file:
        return pickle.load(file)


@st.cache_data
def load_dataset():
    return pd.read_csv("Crop_recommendation.csv")


model = load_model()
training_data = load_dataset()

# ==========================================
# 3. CUSTOM CSS
# ==========================================

st.markdown(
    """
<style>

.stApp {
    background-color: #F5F8F2;
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
}

.hero {
    background: linear-gradient(120deg, #123D2A, #26734B);
    padding: 35px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 42px;
}

.hero p {
    color: #E2F3E6;
    font-size: 17px;
}

.section-title {
    color: #174B32;
    font-size: 25px;
    font-weight: bold;
    margin-top: 25px;
    margin-bottom: 15px;
}

.crop-card {
    background: #E7F4E8;
    border: 1px solid #B8DDBB;
    border-radius: 15px;
    padding: 25px;
    text-align: center;
}

.crop-card h2 {
    color: #176239;
    font-size: 32px;
}

div.stButton > button {
    background-color: #26734B;
    color: white;
    border-radius: 10px;
    height: 48px;
    font-weight: bold;
    width: 100%;
}

div.stButton > button:hover {
    background-color: #174B32;
    color: white;
}

</style>
""",
    unsafe_allow_html=True,
)

# ==========================================
# 4. HEADER
# ==========================================

st.markdown(
    """
<div class="hero">
    <h1>🌱 KrishiMitra AI</h1>
    <p>Smart Crop Recommendation & Soil Analysis Platform</p>
    <p>
    Empowering smarter agricultural decisions
    through Machine Learning.
    </p>
</div>
""",
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="section-title">🌾 Welcome to Smart Farming</div>',
    unsafe_allow_html=True,
)

st.write(
    "Enter your soil and climate information "
    "to discover suitable crop recommendations "
    "using our trained Machine Learning model."
)

# ==========================================
# 5. INPUT SECTION
# ==========================================

st.markdown(
    '<div class="section-title">🧪 Soil & Climate Information</div>',
    unsafe_allow_html=True,
)

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("### 🧬 Soil Nutrients")

    nitrogen = st.number_input("Nitrogen (N)", 0.0, 200.0, 90.0)
    phosphorus = st.number_input("Phosphorus (P)", 0.0, 200.0, 42.0)
    potassium = st.number_input("Potassium (K)", 0.0, 250.0, 43.0)

with col2:
    st.markdown("### 🌡️ Climate Conditions")

    temperature = st.number_input("Temperature (°C)", -10.0, 60.0, 20.87)
    humidity = st.number_input("Humidity (%)", 0.0, 100.0, 82.0)
    rainfall = st.number_input("Rainfall (mm)", 0.0, 5000.0, 202.94)

with col3:
    st.markdown("### ⚗️ Soil Acidity")

    ph = st.number_input("Soil pH", 0.0, 14.0, 6.5)

    st.info(
        "💡 Nitrogen, phosphorus and potassium "
        "are important soil nutrients. Soil pH "
        "and climate conditions also influence "
        "crop suitability."
    )

# ==========================================
# 6. PREDICTION
# ==========================================

st.markdown("---")

if st.button("🌾 ANALYSE SOIL & RECOMMEND CROPS"):
    input_data = pd.DataFrame(
        [
            {
                "N": nitrogen,
                "P": phosphorus,
                "K": potassium,
                "temperature": temperature,
                "humidity": humidity,
                "ph": ph,
                "rainfall": rainfall,
            }
        ]
    )

    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]
    top_indices = probabilities.argsort()[::-1][:3]

    # ======================================
    # 7. MAIN CROP RECOMMENDATION
    # ======================================

    st.markdown("---")

    st.markdown(
        '<div class="section-title">🎯 Crop Recommendation</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
    <div class="crop-card">
        <p>TOP MODEL RECOMMENDATION</p>
        <h2>🌱 {prediction.title()}</h2>
        <p>Based on your supplied soil and climate inputs</p>
    </div>
    """,
        unsafe_allow_html=True,
    )

    # ======================================
    # 8. TOP 3 PREDICTIONS
    # ======================================

    st.markdown(
        '<div class="section-title">🏆 Top 3 Model Predictions</div>',
        unsafe_allow_html=True,
    )

    result_cols = st.columns(3)

    for i, index in enumerate(top_indices):
        crop = model.classes_[index]
        probability = probabilities[index]

        with result_cols[i]:
            st.metric(crop.title(), f"{probability * 100:.2f}%")
            st.progress(float(probability))

    # ======================================
    # 9. INPUT SUMMARY
    # ======================================

    st.markdown(
        '<div class="section-title">📊 Input Summary</div>',
        unsafe_allow_html=True,
    )

    summary = pd.DataFrame(
        {
            "Parameter": [
                "Nitrogen",
                "Phosphorus",
                "Potassium",
                "Temperature",
                "Humidity",
                "Soil pH",
                "Rainfall",
            ],
            "Value": [
                nitrogen,
                phosphorus,
                potassium,
                temperature,
                humidity,
                ph,
                rainfall,
            ],
        }
    )

    st.dataframe(summary, use_container_width=True, hide_index=True)

    # ======================================
    # 10. SMART SOIL INSIGHTS
    # ======================================

    st.markdown("---")

    st.markdown(
        '<div class="section-title">🔍 Smart Soil Insights</div>',
        unsafe_allow_html=True,
    )

    st.write(
        "Our system compares your input values "
        "with the central 90% of values in the "
        "training dataset."
    )

    input_values = {
        "N": nitrogen,
        "P": phosphorus,
        "K": potassium,
        "temperature": temperature,
        "humidity": humidity,
        "ph": ph,
        "rainfall": rainfall,
    }

    insights = []

    for feature, value in input_values.items():
        lower = training_data[feature].quantile(0.05)
        upper = training_data[feature].quantile(0.95)

        if value < lower:
            status = "Below dataset range"
        elif value > upper:
            status = "Above dataset range"
        else:
            status = "Within dataset range"

        insights.append(
            {
                "Feature": feature,
                "Your Value": round(value, 2),
                "Lower Reference": round(lower, 2),
                "Upper Reference": round(upper, 2),
                "Comparison": status,
            }
        )

    insight_df = pd.DataFrame(insights)
    st.dataframe(insight_df, use_container_width=True, hide_index=True)

    st.caption(
        "These comparisons describe the training dataset, "
        "not scientifically established soil-health limits."
    )

    # ======================================
    # 11. EXPLAINABLE AI
    # ======================================

    st.markdown("---")

    st.markdown(
        '<div class="section-title">🧠 Explainable AI</div>',
        unsafe_allow_html=True,
    )

    st.write(
        "This chart shows how much each feature "
        "contributes to the Random Forest model's "
        "overall prediction process."
    )

    importance_df = pd.DataFrame(
        {
            "Feature": model.feature_names_in_,
            "Importance": model.feature_importances_,
        }
    ).sort_values(by="Importance", ascending=False)

    st.bar_chart(importance_df.set_index("Feature"))

    st.caption(
        "Feature importance is a global model-level "
        "measure. It does not establish causation or "
        "explain an individual prediction."
    )

    # ======================================
    # 12. HOW OUR AI WORKS
    # ======================================

    with st.expander("ℹ️ How does KrishiMitra AI work?"):
        st.write(
            """
        KrishiMitra AI uses a Random Forest
        Classification algorithm.

        The model learns patterns from a labelled
        crop recommendation dataset.

        It analyses seven input features:

        1. Nitrogen
        2. Phosphorus
        3. Potassium
        4. Temperature
        5. Humidity
        6. Soil pH
        7. Rainfall

        It then predicts the crop category that
        best matches the learned patterns.
        """
        )

    # ======================================
    # 13. DISCLAIMER
    # ======================================

    st.warning(
        "KrishiMitra AI is an educational prototype. "
        "Its predictions are limited by the training "
        "dataset and are not guaranteed agricultural "
        "recommendations. Consult an agricultural "
        "expert before making planting decisions."
    )

# ==========================================
# 14. AI FARMING ASSISTANT
# ==========================================

st.markdown("---")

st.markdown(
    '<div class="section-title">🌱 AI Farming Assistant</div>',
    unsafe_allow_html=True,
)

st.write(
    "Ask questions about crops, soil, irrigation, "
    "and general farming practices."
)

farmer_question = st.text_area(
    "What would you like to ask?",
    placeholder="Example: How can I improve soil fertility?",
)


def get_gemini_api_key() -> str:
    try:
        key = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        key = ""
    return key or os.environ.get("GEMINI_API_KEY", "")


if st.button("Ask AI Assistant"):
    if not farmer_question.strip():
        st.warning("Please enter a question first.")
    else:
        api_key = get_gemini_api_key().strip()

        if not api_key:
            st.error(
                "Gemini API key not found. Add `GEMINI_API_KEY` to "
                "`.streamlit/secrets.toml` or your environment variables."
            )
        else:
            try:
                client = genai.Client(api_key=api_key)

                prompt = f"""
                You are KrishiMitra AI, a helpful farming assistant.

                Answer the farmer's question in simple language.

                Give practical, clear and responsible advice.
                Do not invent scientific facts.
                Do not prescribe pesticide doses or chemical mixtures.
                For serious crop problems, recommend consulting
                a qualified local agricultural expert.

                Farmer's question:
                {farmer_question}
                """

                with st.spinner("KrishiMitra AI is thinking..."):
                    response = client.models.generate_content(
                        model="gemini-3.5-flash-lite",
                        contents=prompt,
                    )

                st.subheader("🤖 KrishiMitra AI's Answer")
                st.write(response.text)

            except Exception as e:
                st.error(f"AI assistant error: {type(e).__name__}: {e}")

# ==========================================
# 15. FOOTER
# ==========================================

st.markdown("---")

st.markdown(
    """
<div style="text-align:center; padding:20px;">
    <h3 style="color:#26734B;">🌱 KrishiMitra AI</h3>
    <p style="color:#718477;">
    Smart Agriculture | Machine Learning | Innovation
    </p>
    <p style="color:#718477; font-size:12px;">
    Developed for Doomsnight 2026
    </p>
</div>
""",
    unsafe_allow_html=True,
)