"""Shared settings, schema and prompts for the tissue culture prototype."""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).parent
DATA = ROOT / "data"

# Models — Classai Router IDs (note: claude-haiku-5.5, not claude-haiku-5-5)
EXTRACT_MODEL = os.getenv("EXTRACT_MODEL", "claude-haiku-5.5")
PROTOCOL_MODEL = os.getenv("PROTOCOL_MODEL", "claude-haiku-5.5")

ROUTER_BASE_URL = os.getenv("CLASSAI_BASE_URL", "https://router.classai.id/v1")
ROUTER_API_KEY = os.getenv("CLASSAI_API_KEY")

# Classai Router price for claude-haiku-5.5, in CREDITS per 1M tokens (verify in the model listing)
PRICE_CREDITS_PER_M = {"claude-haiku-5.5": (10_800_000, 33_000_000)}


def estimate_cost_credits(model, input_tokens, output_tokens):
    """Estimated Router credit cost of one request."""
    price = PRICE_CREDITS_PER_M.get(model)
    if price is None:
        return None  # unknown model: don't guess
    return input_tokens * price[0] / 1e6 + output_tokens * price[1] / 1e6


def estimate_cost(model, input_tokens, output_tokens):
    """Rough USD cost of one request, to keep an eye on a small credit balance."""
    price = PRICE_PER_M.get(model, PRICE_PER_M["claude-sonnet-5-5"])  # unknown model: assume the expensive price
    if model == "claude-haiku-5-5" and input_tokens > 100_000:
        price = PRICE_HAIKU_LONG
    return input_tokens * price[0] / 1e6 + output_tokens * price[1] / 1e6


FAMILIES = ["Solanaceae", "Orchidaceae", "Zingiberaceae", "Musaceae", "Asteraceae"]
STAGES = ["initiation", "multiplication", "rooting", "callus", "regeneration", "acclimatization"]

# Plant growth regulators: column name -> molecular weight (g/mol), used to convert uM/mM to mg/L
HORMONES = {
    "BAP": 225.25, "KIN": 215.21, "TDZ": 220.25, "ZEA": 219.24, "2IP": 203.24,
    "NAA": 186.21, "IBA": 203.24, "IAA": 175.19, "2_4_D": 221.04, "GA3": 346.37,
}
OUTCOMES = ["response_pct", "days_to_response", "shoots_per_explant", "shoot_length_cm",
            "rooting_pct", "roots_per_shoot", "acclimatization_survival_pct"]

NUM = {"type": ["number", "null"]}
STR = {"type": ["string", "null"]}

EXTRACT_TOOL = {
    "name": "record_document",
    "description": "Record the structured data extracted from one tissue culture paper or protocol document.",
    "input_schema": {
        "type": "object",
        "properties": {
            "doi": {**STR, "description": "DOI exactly as printed in the document, or null."},
            "title": STR,
            "year": {"type": ["integer", "null"]},
            "country": STR,
            "doc_type": {"type": "string", "enum": ["paper", "government"],
                         "description": "'government' for official/institutional protocols or guidelines."},
            "plants_covered": {"type": "array", "items": {"type": "string"},
                               "description": "Species (or families) the document covers."},
            "sterilization": {**STR, "description": "Concise paraphrase of the explant surface-sterilization steps with exact agents, concentrations and durations. Null if absent."},
            "medium_preparation": {**STR, "description": "Concise paraphrase of medium preparation (basal medium, sucrose, gelling agent, pH, autoclave). Null if absent."},
            "culture_conditions": {**STR, "description": "Temperature, photoperiod, light intensity, vessel, subculture interval. Null if absent."},
            "acclimatization": {**STR, "description": "Concise paraphrase of hardening/acclimatization (substrate, humidity, duration, survival). Null if absent."},
            "treatments": {
                "type": "array",
                "description": "One item per distinct treatment (species x explant x stage x medium x PGR combination).",
                "items": {
                    "type": "object",
                    "properties": {
                        "family": STR, "genus": STR,
                        "species": {"type": "string", "description": "Binomial as given in the paper."},
                        "cultivar": STR, "explant": STR,
                        "stage": {"type": "string", "enum": STAGES},
                        "basal_medium": {"type": "string", "description": "e.g. MS, 1/2 MS, WPM, B5."},
                        "sucrose_g_L": NUM, "gelling_agent": STR, "ph": NUM,
                        "pgr": {
                            "type": "array",
                            "description": "Plant growth regulators in this treatment, in the ORIGINAL unit. Empty array for hormone-free control.",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "name": {"type": "string", "enum": list(HORMONES) + ["other"]},
                                    "other_name": STR,
                                    "value": {"type": "number"},
                                    "unit": {"type": "string", "enum": ["mg/L", "uM", "mM"]},
                                },
                                "required": ["name", "value", "unit"],
                            },
                        },
                        "additives": STR, "temperature_c": NUM, "photoperiod": STR,
                        **{k: NUM for k in OUTCOMES},
                        "evidence_location": {"type": "string", "description": "Where the numbers come from, e.g. 'Table 2' or 'Fig. 3, p. 5'."},
                    },
                    "required": ["species", "stage", "basal_medium", "pgr", "evidence_location"],
                },
            },
        },
        "required": ["doc_type", "plants_covered", "treatments"],
    },
}

EXTRACT_SYSTEM = """You extract structured data from plant tissue culture documents for a research database.
Rules:
- Documents may be in languages other than English. Extract stated facts from the original language; do not infer missing information.
- Keep scientific names, chemical names, treatment values, units, and evidence locations faithful to the source.
- Write structured field descriptions and paraphrased protocol text in English, unless a field is explicitly intended to preserve the source wording.
- If a term or passage is ambiguous, leave the relevant field null rather than guessing.
- Use ONLY information stated in the document. If a value is not reported, use null. Never estimate or fill in from general knowledge, except 'family' and 'genus', which you may fill from standard plant taxonomy.
- One treatment record per distinct combination of species, explant, stage, basal medium and PGR concentrations. Include controls.
- Report PGR concentrations in the ORIGINAL unit and value given in the paper. Do not convert.
- Report outcomes as they appear (percent as 0-100). days_to_response means days to first visible response (shoots, callus or roots); if only a different time point is reported, leave it null.
- Text fields (sterilization, medium_preparation, culture_conditions, acclimatization) are short paraphrases in your own words that keep every number exactly. Do not copy sentences from the paper.
- evidence_location must say which table, figure or section each treatment's numbers come from.
- If the document has no experimental treatments (for example a guideline), return an empty treatments array and fill the text fields.
- If the document is an abstract only, extract what is stated (title, species, any PGR doses or outcomes mentioned) and leave everything else null; do not infer full treatment tables from an abstract.
Always answer by calling the record_document tool."""
