"""Step 1: PDFs + abstract .txt files -> structured JSON via Classai Router (model: claude-haiku-5.5).

Usage:
    python extract.py pdfs/papers pdfs/abstracts pdfs/government --limit 5
    python extract.py pdfs/papers pdfs/abstracts pdfs/government
    python extract.py pdfs/abstracts --limit 5 --json-mode     # fallback if tool calls are rejected

Accepts .pdf (text extracted locally with pypdf) and .txt (one abstract per file, read as-is).
Re-running skips files already in the output (safe to resume), tracked by filename.
NOTE: scanned PDFs without a text layer need OCR first (e.g. `ocrmypdf in.pdf out.pdf`).
"""
import argparse
import json
import re
from pathlib import Path

from openai import OpenAI
from pypdf import PdfReader

import config

client = OpenAI(base_url=config.ROUTER_BASE_URL, api_key=config.ROUTER_API_KEY, max_retries=5)

MAX_PAGES = 60            # keep PDF requests comfortably under the context limit
MAX_TEXT_CHARS = 200_000  # safety net for very dense pages
MIN_TEXT_CHARS = 200      # below this, a file is probably a scan (PDF) or empty (.txt)


def load_document_text(path: Path):
    """Return (text, info) for a .pdf or .txt file. Raises if the text is too short to be usable."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        pages = [(p.extract_text() or "") for p in reader.pages[:MAX_PAGES]]
        text = "\n\n".join(pages)
        info = f"{len(reader.pages)} pages"
        if len(text) < MIN_TEXT_CHARS:
            raise RuntimeError(
                f"only {len(text)} chars extracted ({info}) — likely a scanned PDF; run OCR first"
            )
    elif suffix == ".txt":
        text = path.read_text(encoding="utf-8", errors="replace")
        info = "abstract text file"
        if len(text.strip()) < MIN_TEXT_CHARS:
            raise RuntimeError(f"only {len(text.strip())} chars in file — empty or truncated abstract?")
    else:
        raise RuntimeError(f"unsupported file type: {suffix}")
    return text[:MAX_TEXT_CHARS], info


def _schema_for_openai():
    """Anthropic schema -> OpenAI tool schema (drop 'null'-union types OpenAI rejects)."""
    def fix(node):
        if isinstance(node, dict):
            out = {}
            for k, v in node.items():
                if k == "type" and isinstance(v, list):  # e.g. ["number", "null"]
                    out[k] = next((t for t in v if t != "null"), "string")
                else:
                    out[k] = fix(v)
            return out
        if isinstance(node, list):
            return [fix(x) for x in node]
        return node

    return fix(config.EXTRACT_TOOL["input_schema"])


TOOL = [{
    "type": "function",
    "function": {
        "name": "record_document",
        "description": config.EXTRACT_TOOL["description"],
        "parameters": _schema_for_openai(),
    },
}]


def extract_document(path: Path, json_mode: bool = False):
    text, info = load_document_text(path)

    kwargs = dict(
        model=config.EXTRACT_MODEL,
        max_tokens=12000,
        messages=[
            {"role": "system", "content": config.EXTRACT_SYSTEM},
            {"role": "user", "content":
                f"Extract this document with the record_document tool.\n\nDOCUMENT TEXT:\n{text}"},
        ],
    )
    if json_mode:
        kwargs["messages"][0]["content"] += (
            "\nRespond with ONLY a JSON object matching the record_document schema. No markdown."
        )
    else:
        kwargs["tools"] = TOOL
        kwargs["tool_choice"] = {"type": "function", "function": {"name": "record_document"}}

    resp = client.chat.completions.create(**kwargs)
    msg = resp.choices[0].message
    truncated = resp.choices[0].finish_reason == "length"

    if json_mode:
        raw = (msg.content or "").strip()
        raw = re.sub(r"^```(json)?|```$", "", raw, flags=re.M).strip()  # strip code fences if any
        out = json.loads(raw)
    else:
        call = next((tc for tc in (msg.tool_calls or []) if tc.function.name == "record_document"), None)
        if call is None:
            raise RuntimeError(
                f"no tool call returned (finish_reason={resp.choices[0].finish_reason}). "
                "The Router may not support tool calls for this model — retry with --json-mode."
            )
        out = json.loads(call.function.arguments)

    out["_truncated"] = truncated
    tin, tout = resp.usage.prompt_tokens, resp.usage.completion_tokens
    return out, config.estimate_cost_credits(config.EXTRACT_MODEL, tin, tout), tin, tout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--out", default=str(config.DATA / "raw_extractions.jsonl"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--budget", type=float, default=50_000_000,
                    help="stop when estimated ROUTER CREDIT spend reaches this")
    ap.add_argument("--json-mode", action="store_true",
                    help="fallback: request raw JSON instead of a tool call")
    args = ap.parse_args()

    if not config.ROUTER_API_KEY:
        raise SystemExit("CLASSAI_API_KEY is not set. Put it in .env (see guide).")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(l)["source_file"] for l in out.read_text().splitlines() if l.strip()}

    docs = [p for f in args.folders
            for ext in ("*.pdf", "*.txt")
            for p in sorted(Path(f).glob(ext))]
    todo = [p for p in docs if p.name not in done]
    if args.limit:
        todo = todo[: args.limit]
    n_pdf = sum(p.suffix.lower() == ".pdf" for p in todo)
    n_txt = sum(p.suffix.lower() == ".txt" for p in todo)
    print(f"{len(docs)} files found ({n_pdf} PDF / {n_txt} TXT to process), "
          f"{len(todo)} to process (model: {config.EXTRACT_MODEL})")

    spent = 0
    for i, doc in enumerate(todo, 1):
        if spent >= args.budget:
            print(f"Budget of {args.budget:,.0f} credits reached (estimated spend {spent:,.0f}). "
                  "Stopping; rerun to continue.")
            break
        try:
            rec, credits, tin, tout = extract_document(doc, json_mode=args.json_mode)
            spent += credits or 0
            rec["source_file"] = doc.name
            parent = str(doc.parent)
            rec["folder_hint"] = ("government" if "government" in parent
                                  else "abstract" if "abstract" in parent else "paper")
            with out.open("a") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            flag = "  [TRUNCATED]" if rec["_truncated"] else ""
            kind = "TXT " if doc.suffix.lower() == ".txt" else "PDF "
            print(f"[{i}/{len(todo)}] {kind}{doc.name}: {len(rec.get('treatments', []))} treatments, "
                  f"{tin:,} in / {tout:,} out tokens, ~{credits:,.0f} credits "
                  f"(total ~{spent:,.0f}){flag}")
        except Exception as e:  # keep going; failed files are retried on the next run
            print(f"[{i}/{len(todo)}] {doc.name}: FAILED - {e}")


if __name__ == "__main__":
    main()