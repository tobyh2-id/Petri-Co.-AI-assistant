"""Step 2: raw JSON -> clean tables (treatments.csv, papers.csv) + a QC sample to check by hand.

Usage: python clean.py
"""
import json
import re

import numpy as np
import pandas as pd

import config

MEDIUM_MAP = {
    r"^(full[- ]?strength )?(ms|murashige.*skoog)$": "MS",
    r"^(1/2|½|half)[- ]?(strength )?(ms|murashige.*skoog)$": "1/2 MS",
    r"^(1/4|¼|quarter)[- ]?(strength )?ms$": "1/4 MS",
    r"^(wpm|woody plant medium)$": "WPM",
    r"^(b5|b-5|gamborg.*)$": "B5",
    r"^(1/2|½|half)[- ]?(strength )?(wpm)$": "1/2 WPM",
}


def norm_medium(x):
    if not isinstance(x, str):
        return x
    s = x.strip().lower().replace("medium", "").replace("media", "").strip()
    for pat, name in MEDIUM_MAP.items():
        if re.match(pat, s):
            return name
    return x.strip()


def to_mg_per_l(value, unit, hormone):
    if unit == "mg/L":
        return value
    mw = config.HORMONES[hormone]
    if unit == "uM":
        return value * mw / 1000.0
    if unit == "mM":
        return value * mw
    return np.nan


def main():
    raw = [json.loads(l) for l in (config.DATA / "raw_extractions.jsonl").read_text().splitlines() if l.strip()]
    papers, rows = [], []
    for r in raw:
        doc_id = r.get("doi") or r["source_file"].rsplit(".", 1)[0]
        papers.append({
            "doc_id": doc_id, "doi": r.get("doi"), "title": r.get("title"), "year": r.get("year"),
            "country": r.get("country"), "doc_type": r.get("doc_type"),
            "plants_covered": "; ".join(r.get("plants_covered") or []),
            "sterilization": r.get("sterilization"), "medium_preparation": r.get("medium_preparation"),
            "culture_conditions": r.get("culture_conditions"), "acclimatization": r.get("acclimatization"),
            "source_file": r["source_file"], "truncated": r.get("_truncated", False),
            "source_kind": r.get("folder_hint"),
        })
        for t in r.get("treatments", []):
            row = {k: v for k, v in t.items() if k not in ("pgr",)}
            row["doc_id"] = doc_id
            row.update({h: 0.0 for h in config.HORMONES})
            others = []
            for p in t.get("pgr", []):
                name = p.get("name")
                value = p.get("value")
                unit = p.get("unit")

                # Preserve unknown PGRs, missing values, and unsupported units as text.
                if (
                    name not in config.HORMONES
                    or value is None
                    or unit not in ("mg/L", "uM", "mM")
                ):
                    label = p.get("other_name") or name or "unknown PGR"
                    others.append(f"{label} {value} {unit}")
                    continue

                converted = to_mg_per_l(value, unit, name)
                if pd.isna(converted):
                    label = p.get("other_name") or name
                    others.append(f"{label} {value} {unit}")
                    continue

                row[name] += converted
            row["other_pgr"] = "; ".join(others) or None
            rows.append(row)

    df = pd.DataFrame(rows)
    pp = pd.DataFrame(papers)
    expected = ["family", "genus", "species", "cultivar", "explant", "stage", "basal_medium", "sucrose_g_L",
                "gelling_agent", "ph", "additives", "temperature_c", "photoperiod", "evidence_location"] + config.OUTCOMES
    for c in expected:  # a column the model never filled (all null) may be absent: add it
        if c not in df.columns:
            df[c] = np.nan

    # normalise text
    df["basal_medium"] = df["basal_medium"].map(norm_medium)
    for c in ("family", "genus", "species", "explant", "stage"):
        df[c] = df[c].astype("string").str.strip()
    df["species"] = df["species"].str.replace(r"\s+", " ", regex=True)
    df["genus"] = df["genus"].fillna(df["species"].str.split().str[0])
    df["family"] = df["family"].str.capitalize()
    df["explant"] = df["explant"].str.lower()
    for c in config.OUTCOMES + ["sucrose_g_L", "ph", "temperature_c"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # validation: impossible values become missing and are reported
    issues = []
    for c in ("response_pct", "rooting_pct", "acclimatization_survival_pct"):
        bad = df[c].notna() & ((df[c] < 0) | (df[c] > 100))
        issues.append((c, int(bad.sum())))
        df.loc[bad, c] = np.nan
    for c in ("days_to_response", "shoots_per_explant", "roots_per_shoot", "shoot_length_cm"):
        bad = df[c].notna() & (df[c] < 0)
        issues.append((c, int(bad.sum())))
        df.loc[bad, c] = np.nan
    unknown_family = ~df["family"].isin(config.FAMILIES)
    issues.append(("family not in the 5 prototype families", int(unknown_family.sum())))

    # drop exact duplicates
    key = ["doc_id", "species", "explant", "stage", "basal_medium"] + list(config.HORMONES)
    before = len(df)
    df = df.drop_duplicates(subset=key).reset_index(drop=True)

    df.to_csv(config.DATA / "treatments.csv", index=False)
    pp.to_csv(config.DATA / "papers.csv", index=False)
    qc = df.sample(n=min(len(df), max(10, int(0.15 * len(df)))), random_state=1).sort_values("doc_id")  # ~15%, at least 10
    qc.to_csv(config.DATA / "qc_sample.csv", index=False)

    print(f"{len(pp)} documents, {len(df)} treatment rows ({before - len(df)} duplicates dropped)")
    print("Rows per family:\n", df["family"].value_counts().to_string())
    print("Issues:", issues)
    print("Documents without DOI:", int(pp["doi"].isna().sum()), "| truncated extractions:", int(pp["truncated"].sum()))
    print(f"Now check data/qc_sample.csv ({len(qc)} rows) against the papers.")


if __name__ == "__main__":
    main()
