# Smart Tourism: Booking Cancellation & Revenue Risk Predictor

A **fully functional, self-contained Streamlit machine-learning demonstration**, using **32,000 transparently SIMULATED hotel reservations**.

## What the demo does
- **Executive Overview:** interactive KPIs, seasonality, hotel segments, and risk bands.
- **Try a Booking:** enter details of a made-up reservation; get the **trained** model's cancellation score and *non-causal* what-if scenarios.
- **Action Center:** triage reservations for *human review*, download filtered CSV.
- **Model Evaluation:** confusion matrix and ROC curve; threshold slider.
- **Model Card & Ethics:** intended use, metrics, privacy, limitations and AI disclosure.

## Project structure
```
app.py
train_model.py
requirements.txt
README.md
.streamlit/config.toml
models/cancellation_model.joblib
models/metrics.json
data/demo_bookings.csv
data/powerbi_scored_bookings.csv
powerbi/hotel_risk_powerbi.csv
assets/roc.png
assets/confusion_matrix.png
assets/risk_distribution.png
assets/channel_risks.png
MODEL_CARD.md
```

