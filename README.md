# Renewable Energy Forecasting Using AI (Random Forest)

A clean, end-to-end capstone project:
- Train a Random Forest on renewable energy data
- Make batch predictions from CSV
- Interactive Streamlit app for demos
- Artifacts (plots + model) saved to `artifacts/`

## Folder Structure
```
CapPro/
├─ app.py                  # Streamlit UI (load model, batch & single prediction)
├─ train_model.py          # Train and save model + plots + meta.json
├─ predict.py              # CLI batch prediction
├─ generate_fake_data.py   # Create sample_renewable_data.csv (for testing)
├─ sample_renewable_data.csv
├─ requirements.txt
└─ artifacts/
   ├─ rf_model.joblib
   ├─ feature_importance.png
   ├─ forecast_vs_actual.png
   └─ meta.json
```

## Quickstart
```bash
pip install -r requirements.txt

# (Optional) Generate sample data
python generate_fake_data.py

# Train
python train_model.py --data sample_renewable_data.csv --outdir artifacts

# Predict (CLI)
python predict.py --model artifacts/rf_model.joblib --data sample_renewable_data.csv --out predictions.csv

# Run UI
python -m streamlit run app.py
```

### CSV Columns
Minimum input columns for training/prediction:
- `datetime` (any case), `temperature`, `solar_radiation`, `wind_speed`, `humidity`
- For training, also include `power_generated` as the target

The scripts automatically add time features (`hour`, `month`, cyclical encodings, etc.).

## Notes
- The model file is saved as a **raw RandomForestRegressor** to avoid `.predict` errors.
- Extra metadata is stored in `artifacts/meta.json` for your report.
