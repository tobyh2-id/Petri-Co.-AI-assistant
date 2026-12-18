"""Streamlit app: Protocol | Media analysis | Timeline.   Run: streamlit run app.py"""
import os

import pandas as pd
import plotly.express as px
import streamlit as st

import analysis
import config
import protocol
import timeline

st.set_page_config(page_title="Petri & Co. prototype", page_icon="🌱", layout="wide")

# API key: .env locally, Streamlit secrets when deployed
try:
    if "CLASSAI_API_KEY" in st.secrets:
        os.environ["CLASSAI_API_KEY"] = st.secrets["CLASSAI_API_KEY"]
except Exception:
    pass


@st.cache_data
def load():
    t, p = config.DATA / "treatments.csv", config.DATA / "papers.csv"
    demo = not (t.exists() and p.exists())
    if demo:
        t, p = config.DATA / "demo_treatments.csv", config.DATA / "demo_papers.csv"
    return analysis.ensure_columns(pd.read_csv(t)), pd.read_csv(p), demo


df, papers, is_demo = load()
st.title("🌱 Petri & Co. Plant tissue culture assistant (prototype)")
if is_demo:
    st.error("DEMO MODE: showing SYNTHETIC data only. Run extract.py and clean.py to load your real literature data.")
st.caption("Decision support built from published studies. Verify every protocol and prediction in the laboratory.")

# ---- sidebar selection
with st.sidebar:
    st.header("Select plant")
    fams = sorted(df["family"].dropna().unique())
    family = st.selectbox("Family", fams)
    species_list = sorted(df.loc[df["family"] == family, "species"].dropna().unique())
    species = st.selectbox("Species", ["(any in family)"] + species_list)
    species = None if species.startswith("(any") else species
    sub = analysis.filter_rows(df, family, species)
    explant = st.selectbox("Explant", ["(any)"] + sorted(sub["explant"].dropna().unique()))
    explant = None if explant == "(any)" else explant
    stage = st.selectbox("Culture stage", config.STAGES, index=1)
    language = st.radio("Protocol language", ["English", "Indonesian"], horizontal=True)
    st.caption(f"Database: {len(df)} treatments from {papers['doc_id'].nunique()} documents.")

tab1, tab2, tab3 = st.tabs(["1. Protocol", "2. Media and hormone analysis", "3. Growth timeline"])

# ---- Feature 1
with tab1:
    st.subheader("Source-cited protocol")
    if st.button("Generate protocol", type="primary"):
        if not os.getenv("CLASSAI_API_KEY"):
            st.error("No CLASSAI_API_KEY found. Add it to .env (local) or Streamlit secrets (deployed).")
        else:
            sources = protocol.select_sources(df, papers, family, species, explant, stage)
            if not sources:
                st.warning("No sources found for this selection. Try 'any in family' or another stage.")
            else:
                level = protocol.overall_level(sources)
                st.info(f"Evidence level: best available source is **{level}-level** "
                        f"({sum(s['level'] == 'species' for s in sources)} species, "
                        f"{sum(s['level'] == 'genus' for s in sources)} genus, "
                        f"{sum(s['level'] == 'family' for s in sources)} family).")
                with st.spinner("Writing protocol from the retrieved sources..."):
                    text = protocol.generate_protocol(sources, family, species, explant, stage, language)
                st.markdown(text)
                bad = protocol.check_numbers(text, sources)
                if bad:
                    st.warning("Numbers not found in any source (check before using): " + ", ".join(f"{b:g}" for b in bad))
                else:
                    st.success("Number check passed: every number in the text appears in the retrieved sources.")
                st.markdown("**Sources**")
                st.dataframe(pd.DataFrame(sources)[["tag", "level", "title", "year", "doi"]], hide_index=True)

# ---- Feature 2
with tab2:
    st.subheader("Evidence-ranked treatments")
    d = analysis.filter_rows(df, family, species, explant, stage)
    metric = st.selectbox("Outcome", [m for m in config.OUTCOMES if d[m].notna().any()] or config.OUTCOMES)
    top = analysis.top_treatments(d, metric)
    if top.empty:
        st.info("No data for this selection.")
    else:
        st.dataframe(top, hide_index=True)
    st.subheader("Dose-response")
    hormone = st.selectbox("Hormone", list(config.HORMONES), index=0)
    dr = analysis.dose_response_data(d, hormone, metric)
    dr = dr[dr[hormone] > 0]
    if len(dr):
        st.plotly_chart(px.scatter(dr, x=hormone, y=metric, color="species", hover_data=["doc_id", "basal_medium", "other_hormones"],
                                   labels={hormone: f"{hormone} (mg/L)"}))
    else:
        st.info(f"No treatments with {hormone} for this selection.")
    st.subheader("Compare basal media (mg/L)")
    st.caption("Reference values: verify against your supplier's datasheet.")
    ref = analysis.load_media_reference()
    a, b = st.columns(2)
    ma = a.selectbox("Medium A", ["MS", "WPM", "B5"], index=0)
    mb = b.selectbox("Medium B", ["MS", "WPM", "B5"], index=1)
    st.dataframe(analysis.compare_media(ma, mb), hide_index=True)

# ---- Feature 3
with tab3:
    st.subheader("Expected time to first response")
    st.caption("Based on the most similar published treatments. Not a laboratory guarantee.")
    cols = st.columns(5)
    hormones = {h: cols[i % 5].number_input(f"{h} (mg/L)", min_value=0.0, step=0.1, value=0.0) for i, h in enumerate(["BAP", "KIN", "TDZ", "NAA", "IBA"])}
    if st.button("Predict timeline", type="primary"):
        res = timeline.predict_timeline(df, family, species, stage, explant, hormones)
        if res is None:
            st.warning("Not enough published treatments for this selection (need at least 3).")
        else:
            c1, c2, c3 = st.columns(3)
            c1.metric("Median (days)", f"{res['median']:.0f}")
            c2.metric("Typical range (days)", f"{res['p25']:.0f} to {res['p75']:.0f}")
            c3.metric("Confidence", res["confidence"])
            st.write(f"Based on **{res['n']}** treatments from **{res['n_studies']}** documents, matched at **{res['level']} level**.")
            st.plotly_chart(px.histogram(x=res["values"], nbins=10, labels={"x": "Days to first response"}))
            ev = res["evidence"][["doc_id", "species", "explant", "basal_medium", "days_to_response"]]
            st.dataframe(ev, hide_index=True)
