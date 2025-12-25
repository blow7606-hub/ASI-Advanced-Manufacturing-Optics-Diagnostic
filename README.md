# Aliona Field Coupling Studio — Optics + Manufacturing

A Streamlit app for clear, practical diagnostics:
- Upload time-series datasets
- Generate an instability score and estimate where failure began
- Compare candidate runs against a known-good baseline and rank relative risk
- Export a zipped report (CSV + JSON)

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy free
Push this repo to GitHub, then deploy via Streamlit Community Cloud by pointing to `app.py`.

## Included samples
`sample_data/` contains synthetic good/bad runs for optics and manufacturing so you can test immediately.

## Contact
alionalabs@gmail.com
