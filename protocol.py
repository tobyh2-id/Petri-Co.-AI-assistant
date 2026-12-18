"""Feature 1: source-cited protocol generation (simple retrieval + Claude API + number check)."""
import re

from openai import OpenAI
import pandas as pd

import config
import analysis

LEVEL_RANK = {"species": 0, "genus": 1, "family": 2}


def _level(papers_row, tr_doc, species, genus, family):
    """How directly a document applies: species, genus or family level (None = not relevant)."""
    covered = str(papers_row.get("plants_covered") or "").lower()
    if species and (species.lower() in covered or (tr_doc["species"] == species).any()):
        return "species"
    if genus and (genus.lower() in covered or (tr_doc["genus"] == genus).any()):
        return "genus"
    if family and (family.lower() in covered or (tr_doc["family"] == family).any()):
        return "family"
    return None


def select_sources(treatments, papers, family, species, explant, stage, max_sources=6):
    genus = species.split()[0] if species else None
    cands = []
    for _, p in papers.iterrows():
        tr = treatments[treatments["doc_id"] == p["doc_id"]]
        lvl = _level(p, tr, species, genus, family)
        if lvl is None:
            continue
        stage_rows = tr[tr["stage"] == stage]
        has_text = any(isinstance(p.get(c), str) for c in ("sterilization", "medium_preparation", "acclimatization"))
        score = (LEVEL_RANK[lvl], 0 if len(stage_rows) else 1, 0 if has_text else 1,
                 0 if p.get("doc_type") == "government" else 1)
        cands.append((score, lvl, p, stage_rows))
    cands.sort(key=lambda x: x[0])
    sources = []
    for i, (_, lvl, p, stage_rows) in enumerate(cands[:max_sources], 1):
        if explant and (stage_rows["explant"] == explant).any():
            stage_rows = stage_rows[stage_rows["explant"] == explant]
        stage_rows = stage_rows.sort_values("response_pct", ascending=False).head(4)
        lines = []
        for _, r in stage_rows.iterrows():
            outs = [f"{c}={r[c]:g}" for c in config.OUTCOMES if pd.notna(r[c])]
            lines.append(f"- {r['species']}, explant {r['explant']}, stage {r['stage']}, medium {r['basal_medium']}, "
                         f"PGR {analysis.pgr_label(r)}; " + ", ".join(outs))
        text = "\n".join(filter(None, [
            f"Document type: {p.get('doc_type')}",
            f"Sterilization: {p['sterilization']}" if isinstance(p.get("sterilization"), str) else "",
            f"Medium preparation: {p['medium_preparation']}" if isinstance(p.get("medium_preparation"), str) else "",
            f"Culture conditions: {p['culture_conditions']}" if isinstance(p.get("culture_conditions"), str) else "",
            f"Acclimatization: {p['acclimatization']}" if isinstance(p.get("acclimatization"), str) else "",
            ("Treatments reported:\n" + "\n".join(lines)) if lines else "",
        ]))
        sources.append({"tag": f"S{i}", "doc_id": p["doc_id"], "doi": p.get("doi"), "title": p.get("title"),
                        "year": p.get("year"), "level": lvl, "text": text})
    return sources


def overall_level(sources):
    if not sources:
        return None
    return min((s["level"] for s in sources), key=lambda x: LEVEL_RANK[x])


SYSTEM = """You are a plant tissue culture protocol assistant for researchers.
Rules you must follow:
1. Use ONLY the numbered sources provided. Never use outside knowledge for any number.
2. Put the source tag, e.g. [S2], right after EVERY number (concentration, duration, temperature, percentage, pH, count).
3. If a needed detail is not in the sources, write "not reported in the sources" instead of guessing.
4. If sources disagree, show both values with their tags.
5. Mention when a source is about a related species rather than the requested one.
Write these sections: Evidence summary; Explant preparation; Sterilization; Medium and PGRs for the requested stage; Culture conditions; Acclimatization; Gaps and cautions.
End with a short reminder that the draft must be verified in the laboratory and that hazardous chemicals (for example mercuric chloride) require proper safety handling."""


def generate_protocol(sources, family, species, explant, stage, language="English"):
    if not sources:
        return None
    src = "\n\n".join(f"[{s['tag']}] ({s['level']}-level; {s['title']}, {s['year']}, DOI {s['doi']})\n{s['text']}"
                      for s in sources)
    user = (f"Request: protocol for {species or family} ({family}), explant: {explant or 'not specified'}, "
            f"stage: {stage}.\nWrite in {language}.\n\nSOURCES:\n{src}")
    client = OpenAI(base_url=config.ROUTER_BASE_URL, api_key=config.ROUTER_API_KEY, max_retries=3)
    resp = client.chat.completions.create(
        model=config.PROTOCOL_MODEL,
        max_tokens=4000,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
        ],
    )
    text = resp.choices[0].message.content or ""
    if not text:
        return f"(No protocol returned; finish_reason={resp.choices[0].finish_reason}. Try again.)"
    return text


_NUM = re.compile(r"(?<![\w.])\d+(?:\.\d+)?")


def _numbers(text):
    return {float(x) for x in _NUM.findall(text)}


def check_numbers(generated, sources):
    """Return numbers in the generated text that do not appear in any source text (possible hallucinations)."""
    body = re.sub(r"\[S\d+(?:\s*,\s*S\d+)*\]", " ", generated)          # drop citation tags
    body = re.sub(r"(?m)^\s*#*\s*\d+[.)]\s", "", body)                  # drop list/section numbering
    known = set()
    for s in sources:
        known |= _numbers(s["text"])
    return sorted(n for n in _numbers(body) if n not in known)
