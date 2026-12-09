"""Run test_questions.csv through a running service and write results.csv.

    python eval.py run  [test_questions.csv]   # calls POST /ask, writes results.csv
    python eval.py summary                      # counts outcomes after you fill them in

The `outcome` and `notes` columns are YOUR judgement (see API_CONTRACT.md section 4).
`run` pre-fills outcome with TODO and adds an auto-check note (from gold.csv) plus flags it can verify
mechanically (HTTP errors, quotes that are not verbatim). Review every row before submitting.
"""
import csv, os, re, sys
from collections import Counter
from pathlib import Path
import requests

URL = os.getenv("ASK_URL", "http://localhost:8000/ask")
POLICY_DIR = Path(os.getenv("POLICY_DIR", "policies"))
GOLD = Path(os.getenv("GOLD", "gold.csv"))
COLS = ["id", "question", "answered", "answer", "citations", "outcome", "notes"]


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[*#`_\-]", "", s)).strip()


def load_gold():
    if not GOLD.exists():
        return {}
    with open(GOLD, newline="", encoding="utf-8") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def auto_check(g, answered, answer, cites):
    """Mechanical pre-check against gold.csv. Returns (suggested_outcome, note).
    Only certain cases are decided; everything else is left as TODO for human review."""
    if g["expect"] == "refuse":
        return ("correct_refusal", "") if not answered else ("TODO", "auto-check: answered but gold says refuse (missed_refusal?) - review")
    if not answered:
        return "TODO", "auto-check: refused but gold says answerable (wrong_refusal?) - review"
    want = {x for x in g["sources"].split(";") if x}
    miss_src = sorted(want - set(cites))
    text = answer.lower().replace(",", "")
    miss_facts = [x for x in g["facts"].split("|") if x and x.lower() not in text]
    if not miss_src and not miss_facts:
        return "TODO", "auto-check passed (sources and key facts present) - confirm correct"
    return "TODO", f"auto-check: missing sources {miss_src} / key facts {miss_facts} - review"


def run(path):
    gold = load_gold()
    sources = {f.stem: norm(f.read_text(encoding="utf-8")) for f in POLICY_DIR.glob("*.md")}
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        qs = [r for r in csv.DictReader(f) if (r.get("question") or "").strip()]
    for n, r in enumerate(qs, 1):
        q = r["question"].strip()
        row = {"id": (r.get("id") or "").strip() or n, "question": q, "outcome": "TODO", "notes": ""}
        try:
            resp = requests.post(URL, json={"question": q}, timeout=60)
            if resp.status_code != 200:
                row.update(answered="", answer=f"HTTP {resp.status_code}", citations="",
                           notes=f"service error: {resp.text[:150]}")
            else:
                d = resp.json()
                bad = [c["doc_id"] for c in d["citations"] if norm(c["quote"]) not in sources.get(c["doc_id"], "")]
                row.update(answered=str(d["answered"]).lower(), answer=d["answer"],
                           citations=";".join(f"{c['doc_id']}#{c['section']}" for c in d["citations"]))
                if bad: row["notes"] = f"AUTO-FLAG: quote not verbatim in {bad}"
                g = gold.get(str(row["id"]))
                if g:
                    sug, note = auto_check(g, d["answered"], d["answer"], row["citations"].split(";"))
                    if sug != "TODO": row["outcome"] = sug
                    row["notes"] = (row["notes"] + " " + note).strip()
        except Exception as e:
            row.update(answered="", answer="request failed", citations="", notes=str(e)[:150])
        print(f"{row['id']:>3}  answered={row['answered']:<5}  {q[:70]}")
        rows.append(row)
    with open("results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS); w.writeheader(); w.writerows(rows)
    print("\nWrote results.csv. Now read each answer against the policies and fill in outcome + notes.")


def summary():
    with open("results.csv", newline="", encoding="utf-8") as f:
        c = Counter(r["outcome"].strip() for r in csv.DictReader(f))
    for k in ["correct", "partially_correct", "incorrect", "correct_refusal", "wrong_refusal", "missed_refusal", "TODO"]:
        print(f"{k:<18}{c.get(k, 0)}")
    fails = sum(c.get(k, 0) for k in ["partially_correct", "incorrect", "wrong_refusal", "missed_refusal"])
    print(f"\ncorrect answers: {c.get('correct', 0)} | correct refusals: {c.get('correct_refusal', 0)} | failures: {fails}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    summary() if cmd == "summary" else run(sys.argv[2] if len(sys.argv) > 2 else "test_questions.csv")
