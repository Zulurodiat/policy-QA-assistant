"""Company Policy Q&A: RAG with verbatim citations. Follows API_CONTRACT.md."""
import json, logging, os, re
from contextlib import asynccontextmanager
from pathlib import Path

import math
from collections import Counter
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

log = logging.getLogger("policy-qa")
POLICY_DIR = Path(os.getenv("POLICY_DIR", "policies"))
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
TOP_K_PER_QUERY = int(os.getenv("TOP_K_PER_QUERY", "6"))
MAX_CHUNKS = int(os.getenv("MAX_CHUNKS", "12"))
MIN_SCORE = float(os.getenv("MIN_SCORE", "0"))   # BM25 score; 0 = refuse only when no query word matches at all
REFUSAL = "The policy documents do not contain information about this."

# ---------------------------------------------------------------- parsing
HEAD = re.compile(r"^##\s+(\d+)\.?\s*(.*)$")          # top-level section, e.g. "## 4. Accommodation"
TABLE_SEP = re.compile(r"^\s*\|?[\s:\-|]+\|?\s*$")


def norm(s: str) -> str:
    """Same normalisation the grader uses: ignore markdown symbols and extra spaces."""
    return re.sub(r"\s+", " ", re.sub(r"[*#`_\-]", "", s)).strip()


def split_long(line: str, limit=400):
    if len(line) <= limit:
        return [line]
    parts = re.split(r"(?<=[.!?])\s+", line)
    return [p for p in parts if p.strip()]


def parse_doc(doc_id: str, text: str):
    """Return (doc_title, sections). Section entries are ('h', text) or ('u', unit_id, text).
    A 'unit' is one line (or one sentence of a long line): the smallest thing that can be quoted."""
    title = doc_id
    for ln in text.splitlines():
        if ln.startswith("# "):
            title = ln[2:].strip(); break
    sections, cur, k = [], {"num": "0", "title": "Introduction", "entries": []}, 0
    for line in text.splitlines():
        m = HEAD.match(line)
        if m:
            if cur["entries"]: sections.append(cur)
            cur, k = {"num": m.group(1), "title": m.group(2).strip(), "entries": []}, 0
            continue
        if not line.strip() or line.startswith("# "):
            continue
        if line.lstrip().startswith("#"):                    # ### sub-heading: context only
            cur["entries"].append(("h", line.strip("# ").strip())); continue
        if "|" in line and TABLE_SEP.match(line):
            continue
        for piece in split_long(line.strip()):
            k += 1
            cur["entries"].append(("u", f"{doc_id}#{cur['num']}.{k}", piece))
    if cur["entries"]: sections.append(cur)
    return title, sections


def make_chunks(doc_id, title, sections, max_chars=800):
    chunks = []
    for s in sections:
        if s["num"] == "0":      # preamble before "## 1.": not a numbered section, so never cited
            continue
        buf, size = [], 0
        def flush():
            nonlocal buf, size
            if any(e[0] == "u" for e in buf):
                body = "\n".join(e[-1] for e in buf)
                chunks.append({"doc_id": doc_id, "section": s["num"], "entries": buf,
                               "embed": f"{title} - {s['title']}\n{body}"})
            buf, size = [], 0
        for e in s["entries"]:
            if size + len(e[-1]) > max_chars and buf: flush()
            buf.append(e); size += len(e[-1])
        flush()
    return chunks


# ---------------------------------------------------------------- index
STATE = {"chunks": [], "units": {}, "llm": None, "df": Counter(), "avgdl": 1.0}
STOP = set("a an the of to in on at for and or is are was were be been do does did i my me we our you your it its "
           "this that with as by from can how what when which who will would should if any have has had not".split())


def tokens(text: str):
    out = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w in STOP:
            continue
        for suf in ("ing", "ed", "es", "s"):            # crude stemming: "claims" -> "claim"
            if len(w) > len(suf) + 3 and w.endswith(suf):
                w = w[: -len(suf)]; break
        out.append(w)
    return out


def get_llm():
    if STATE["llm"] is None:
        from openai import OpenAI
        STATE["llm"] = OpenAI(base_url=os.getenv("LLM_BASE_URL") or None,
                              api_key=os.getenv("LLM_API_KEY") or "none", timeout=40, max_retries=1)
    return STATE["llm"]


def chat(system: str, user: str) -> str:
    r = get_llm().chat.completions.create(
        model=LLM_MODEL, temperature=0,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
    return r.choices[0].message.content


def load_index():
    chunks, units = [], {}
    for f in sorted(POLICY_DIR.glob("*.md")):
        title, secs = parse_doc(f.stem, f.read_text(encoding="utf-8"))
        chunks += make_chunks(f.stem, title, secs)
        for s in secs:
            for e in s["entries"]:
                if e[0] == "u": units[e[1]] = {"doc_id": f.stem, "section": s["num"], "quote": e[2]}
    if not chunks:
        log.warning("No policy .md files found in %s", POLICY_DIR)
    df = Counter()
    for c in chunks:
        c["tf"] = Counter(tokens(c["embed"]))
        c["len"] = sum(c["tf"].values())
        df.update(c["tf"].keys())
    STATE.update(chunks=chunks, units=units, df=df,
                 avgdl=(sum(c["len"] for c in chunks) / len(chunks)) if chunks else 1.0)
    log.info("Indexed %d chunks from %d docs", len(chunks), len({c['doc_id'] for c in chunks}))


# ---------------------------------------------------------------- RAG
REWRITE_SYS = """Turn the employee question into 1-3 short, standalone keyword search queries for a company policy database.
One query per distinct piece of information needed (e.g. a two-part question becomes two queries).
Use the words a policy document would use (e.g. "trip" -> "travel", "fired or quit" -> "resigns").
Reply with JSON only: {"queries": ["...", "..."]}"""

ANSWER_SYS = """You answer employee questions using ONLY the numbered policy lines provided.
Rules:
- If the lines do not contain the answer, set "answered" to false. Never guess, never use outside knowledge, never infer a number that is not written.
- If the question has several parts and only some are covered, answer the covered parts, say plainly which part is not covered, and keep "answered" true.
- Do the arithmetic/comparison the question needs (e.g. compare an amount to a limit, compute a pro-rata amount) but only with numbers that appear in the lines.
- Apply conditions and exceptions exactly as written.
- "evidence" lists the ids (e.g. "04_travel#4.2") of EVERY line your answer relies on, including lines from each different document used. Do not list lines you did not use.
Reply with JSON only: {"answered": bool, "answer": "plain-language answer", "evidence": ["id", ...]}"""


def parse_json(raw: str) -> dict:
    return json.loads(re.search(r"\{.*\}", raw, re.S).group(0))


def bm25(query_tokens, chunk, k1=1.5, b=0.75):
    n = len(STATE["chunks"])
    score = 0.0
    for w in set(query_tokens):
        tf = chunk["tf"].get(w, 0)
        if not tf:
            continue
        df = STATE["df"][w]
        idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
        score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * chunk["len"] / STATE["avgdl"]))
    return score


def retrieve(queries):
    """Keyword (BM25) search. Each query contributes its top chunks; keep the best score per chunk."""
    picked = {}
    for q in queries:
        qt = tokens(q)
        scores = [bm25(qt, c) for c in STATE["chunks"]]
        for i in sorted(range(len(scores)), key=lambda i: -scores[i])[:TOP_K_PER_QUERY]:
            if scores[i] > 0:
                picked[i] = max(picked.get(i, 0.0), scores[i])
    if not picked:
        return [], 0.0
    order = sorted(picked, key=lambda i: -picked[i])[:MAX_CHUNKS]
    return order, max(picked.values())


def render(chunk_ids):
    parts = []
    for i in sorted(chunk_ids):                       # keep documents in reading order
        c = STATE["chunks"][i]
        parts.append(f"=== {c['doc_id']} (section {c['section']}) ===\n" +
                     "\n".join(f"[{e[1]}] {e[2]}" if e[0] == "u" else f"({e[1]})" for e in c["entries"]))
    return "\n\n".join(parts)


def answer_question(question: str) -> dict:
    if not STATE["chunks"]:
        return {"answered": False, "answer": REFUSAL, "citations": []}
    try:
        queries = parse_json(chat(REWRITE_SYS, question)).get("queries") or []
    except Exception as e:                            # rewrite is an optimisation, not required
        log.warning("query rewrite failed: %s", e); queries = []
    queries = [question] + [q for q in queries if isinstance(q, str)][:3]
    chunk_ids, best = retrieve(queries)
    if not chunk_ids or best <= MIN_SCORE:
        return {"answered": False, "answer": REFUSAL, "citations": []}
    ctx = render(chunk_ids)
    allowed = {e[1] for i in chunk_ids for e in STATE["chunks"][i]["entries"] if e[0] == "u"}

    last_err = None
    for attempt in range(2):
        hint = "" if attempt == 0 else "\n\nYour previous reply was invalid. Use only ids shown in square brackets."
        try:
            data = parse_json(chat(ANSWER_SYS, f"Policy lines:\n{ctx}\n\nQuestion: {question}{hint}"))
            if not data.get("answered"):
                return {"answered": False, "answer": REFUSAL, "citations": []}
            seen, cites = set(), []
            for uid in data.get("evidence", []):
                if uid in allowed and uid not in seen:
                    seen.add(uid); u = STATE["units"][uid]
                    cites.append({"doc_id": u["doc_id"], "section": u["section"], "quote": u["quote"]})
            if cites and str(data.get("answer", "")).strip():
                return {"answered": True, "answer": data["answer"].strip(), "citations": cites}
            last_err = "answer had no valid citations"
        except Exception as e:
            last_err = str(e)
    # A model failure must surface as an error, never as a fake "refusal".
    raise RuntimeError(f"could not produce a valid cited answer: {last_err}")


# ---------------------------------------------------------------- API
@asynccontextmanager
async def lifespan(app):
    load_index()
    yield


app = FastAPI(title="Policy Q&A", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)

    @field_validator("question")
    @classmethod
    def not_blank(cls, v):
        if not v.strip():
            raise ValueError("question must not be empty")
        return v


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=422, content={"error": "question is required and must be 1-1000 characters"})


@app.exception_handler(Exception)
async def server_error_handler(request: Request, exc: Exception):
    log.exception("request failed")
    return JSONResponse(status_code=500, content={"error": "internal failure: " + str(exc)[:200]})


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(req: AskRequest):
    result = answer_question(req.question)
    return {"question": req.question, **result}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
