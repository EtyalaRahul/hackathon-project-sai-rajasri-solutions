# Lead Scoring & Prioritization Agent

A Streamlit app that scores uploaded leads with deterministic rules (0–100) and optionally uses Gemini Flash 2.5 to refine/explain lead intent. Export the top 10 leads as CSV.

## Features
- Deterministic scoring with clear reasons.
- Optional Gemini Flash 2.5 refinement for top N by base score (default 50).
- Filtering by industry and minimum score threshold.
- CSV upload/preview and export.

## Setup

1) Create and activate a virtual environment
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

2) Install dependencies
```bash
pip install -r requirements.txt
```

3) Configure environment
- Copy `.env.example` to `.env`
- Add your Gemini key:
```
GEMINI_API_KEY=your_gemini_api_key_here
```
- Do not commit `.env` to source control.

## Run the App
```bash
streamlit run src/app_streamlit.py
```

## Generate Synthetic Data (optional)
```bash
python src/generate_dataset.py --out data/leads.csv --rows 80
```

## Test Scoring Quickly
Ensure you have a CSV at `data/leads.csv` (see sample below), then:
```bash
python -c "from src.scorer import process_leads; import pandas as pd; df=pd.read_csv('data/leads.csv'); print(process_leads(df).head())"
```

## CSV Format
Columns: `Name,Email,Company,Industry,Role,Company_Size,Message,Budget_Hint`

## Notes
- LLM calls use `temperature=0` for deterministic output.
- By default, the LLM is called only for the top N (configurable) leads by base score to control costs.
- No databases or external services besides Gemini are used.
