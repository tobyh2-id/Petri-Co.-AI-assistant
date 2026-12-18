"""Feature 3: growth timeline prediction.

Prototype method = evidence-based nearest-neighbour: find published treatments most similar to
the request (same species -> genus -> family) and report the median and the middle 50% range of
'days to first response'. With few rows this is more honest than a trained model; upgrade to a
random forest once you have a few hundred clean rows.
"""
import numpy as np
import pandas as pd

import config

H = list(config.HORMONES)


def predict_timeline(df, family=None, species=None, stage="multiplication", explant=None,
                     hormones=None, target="days_to_response", k=10, min_n=3):
    d = df[(df["stage"] == stage) & df[target].notna()]
    genus = species.split()[0] if species else None
    levels = []
    if species:
        levels.append(("species", d["species"] == species))
    if genus:
        levels.append(("genus", d["genus"] == genus))
    if family:
        levels.append(("family", d["family"] == family))

    sub, level = None, None
    for name, mask in levels:
        s = d[mask]
        if explant and (s["explant"] == explant).sum() >= min_n:
            s = s[s["explant"] == explant]
        if len(s) >= min_n:
            sub, level = s, name
            break
    if sub is None:
        return None

    hormones = {h: v for h, v in (hormones or {}).items() if v and v > 0}
    if hormones:  # rank by closeness in (log) PGR concentration and keep the k nearest
        req = np.log1p(np.array([hormones.get(h, 0.0) for h in H]))
        pts = np.log1p(sub[H].fillna(0).to_numpy())
        sub = sub.assign(_dist=np.linalg.norm(pts - req, axis=1)).sort_values("_dist").head(k)

    days = sub[target].to_numpy(dtype=float)
    n_studies = sub["doc_id"].nunique()
    confidence = "low" if (len(days) < 5 or n_studies < 2 or level == "family") else "medium"
    return {
        "level": level, "n": len(days), "n_studies": n_studies, "confidence": confidence,
        "median": float(np.median(days)), "p25": float(np.percentile(days, 25)),
        "p75": float(np.percentile(days, 75)), "min": float(days.min()), "max": float(days.max()),
        "values": days.tolist(), "evidence": sub,
    }
