"""Feature 2: hormone and media analysis (pure pandas, no AI needed)."""
import pandas as pd

import config

H = list(config.HORMONES)


def ensure_columns(df):
    """Add any expected column that is missing (e.g. an outcome no paper reported) so the app never crashes."""
    for c in list(config.HORMONES) + config.OUTCOMES + ["family", "genus", "species", "explant", "stage", "basal_medium", "doc_id"]:
        if c not in df.columns:
            df[c] = 0.0 if c in config.HORMONES else pd.NA
    for c in list(config.HORMONES) + config.OUTCOMES:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for h in config.HORMONES:
        df[h] = df[h].fillna(0.0)
    return df


def filter_rows(df, family=None, species=None, explant=None, stage=None):
    m = pd.Series(True, index=df.index)
    if family:
        m &= df["family"] == family
    if species:
        m &= df["species"] == species
    if explant:
        m &= df["explant"] == explant
    if stage:
        m &= df["stage"] == stage
    return df[m]


def pgr_label(row):
    parts = [f"{h.replace('_', ',')} {row[h]:g}" for h in H if row.get(h, 0) and row[h] > 0]
    return " + ".join(parts) + " mg/L" if parts else "no PGR (control)"


def top_treatments(df, metric="shoots_per_explant", min_studies=1, k=10):
    """Rank medium + PGR combinations by median outcome, with how many studies support each."""
    d = df[df[metric].notna()].copy()
    if d.empty:
        return d
    d["treatment"] = d["basal_medium"].astype(str) + " | " + d.apply(pgr_label, axis=1)
    g = d.groupby("treatment").agg(
        studies=("doc_id", "nunique"), rows=("doc_id", "size"),
        median=(metric, "median"), min=(metric, "min"), max=(metric, "max"),
    ).reset_index()
    g = g[g["studies"] >= min_studies].sort_values(["median", "studies"], ascending=False).head(k)
    return g.rename(columns={"median": f"median {metric}"})


def dose_response_data(df, hormone, metric):
    """Rows with the chosen hormone present, for a dose-response scatter."""
    d = df[df[metric].notna() & df[hormone].notna()].copy()
    d["other_hormones"] = d.apply(lambda r: pgr_label({**r, hormone: 0}), axis=1)
    return d[["doc_id", "species", "basal_medium", hormone, metric, "other_hormones"]]


def auxin_cytokinin_ratio(df):
    aux = df[["NAA", "IBA", "IAA", "2_4_D"]].sum(axis=1)
    cyt = df[["BAP", "KIN", "TDZ", "ZEA", "2IP"]].sum(axis=1)
    return (aux / cyt).where(cyt > 0)


def load_media_reference():
    return pd.read_csv(config.DATA / "media_reference.csv")


def compare_media(a, b):
    ref = load_media_reference()
    out = ref[["component", "group", a, b]].copy()
    out["difference"] = out[b] - out[a]
    return out
