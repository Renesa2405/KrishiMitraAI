# KrishiMitra AI

Smart Crop Recommendation, Soil Insights, Explainable AI (XAI), and AI Farming Assistant built for **Doomsnight 2026**.

## Overview
KrishiMitra AI helps farmers and agriculture teams make data-backed planting decisions by combining a trained Random Forest crop-recommendation model with soil-fertility context and a conversational AI Farming Assistant powered by the Google GenAI SDK.

## Key Features
- **Crop Recommendation:** Predicts suitable crops from soil and climate inputs using `model.pkl`.
- **Soil Insights & XAI:** Surfaces interpretable guidance alongside `Crop_recommendation.csv` reference data.
- **AI Farming Assistant:** Answers agronomical and soil-fertility questions using `gemini-3.5-flash-lite` via `google-genai`.
- **Interactive Web UI:** Built with Streamlit (`app.py`).

## Tech Stack
- **Frontend:** Streamlit
- **Data & ML:** Pandas, Scikit-learn (`model.pkl`, trained via `train_model.py`)
- **Dataset:** `Crop_recommendation.csv`
- **LLM SDK:** Google GenAI (`google-genai`, model `gemini-3.5-flash-lite`)

## Repository Structure
```text
KrishiMitraAI/
├── app.py
├── train_model.py
├── model.pkl
├── Crop_recommendation.csv
├── requirements.txt
├── .gitignore
└── README.md
