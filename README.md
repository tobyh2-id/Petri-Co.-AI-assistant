# Petri & Co. prototype (plant tissue culture assistant)

Quick start
1. python -m venv .venv && source .venv/bin/activate   (Windows: .venv\Scripts\activate)
2. pip install -r requirements.txt
3. copy .env.example to .env and add your ANTHROPIC_API_KEY
4. Put paper PDFs in pdfs/papers and government protocol PDFs in pdfs/government
5. python extract.py pdfs/papers pdfs/government --limit 5     (test on 5 first, then run without --limit)
6. python clean.py                                              (then check data/qc_sample.csv by hand)
7. streamlit run app.py

Without steps 5-6 the app runs in DEMO MODE with SYNTHETIC data (not real science).
data/media_reference.csv holds basal medium compositions: verify them against your supplier's datasheet.
