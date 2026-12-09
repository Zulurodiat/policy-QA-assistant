# Company Policy Q&A Assistant (RAG with citations)

`POST /ask` answers employee questions **only** from the policy documents in `policies/`, with word-for-word
citations. If the documents don't cover the question it refuses. Follows `API_CONTRACT.md`.

## Setup and run

    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    cp .env.example .env            # then set LLM_API_KEY (and LLM_MODEL / LLM_BASE_URL if not OpenAI)
    # put the policy .md files in ./policies
    python app.py                   # listens on $PORT (default 8000)

    curl localhost:8000/health
    curl -s localhost:8000/ask -H 'content-type: application/json' \
         -d '{"question":"How much paternity leave do I get?"}'

Free local model: install Ollama, `ollama pull llama3.1`, then in `.env` set
`LLM_BASE_URL=http://localhost:11434/v1`, `LLM_API_KEY=ollama`, `LLM_MODEL=llama3.1`.

## Evaluate

    python eval.py run test_questions.csv    # writes results.csv
    # review results.csv: fill in `outcome` and `notes` for every row
    # (gold.csv holds my reading of which policy sections answer each question; eval.py uses it
    #  only to pre-fill refusals and to write an auto-check note. Always verify by hand.)
    python eval.py summary

## Models
- LLM: **openai/gpt-oss-120b** (served by Groq's free tier) via any OpenAI-compatible API (temperature 0).
- Retrieval: BM25 keyword search written in plain Python (no embedding model, no big downloads). The whole corpus is
  only ~44 short chunks, so keyword search plus an LLM query rewrite is accurate enough and fully explainable.

## Design choices
- **Splitting.** Each policy is split at its `## N.` headings (the contract cites top-level section numbers), then
  into chunks of at most ~800 characters, never crossing a section boundary. Every line is a numbered "unit" with an id
  like `04_business_travel_policy#4.2`. Small, section-aware chunks keep each chunk about one topic, and the section
  number is known for every unit.
- **Verbatim citations by construction.** The LLM does not write quotes. It returns the *ids* of the lines it used; the
  service builds each quote from the source text of those lines. A quote therefore can never be paraphrased or
  invented, and ids the model makes up are discarded.
- **Retrieval.** The question is first rewritten into 1-3 standalone search queries (so two-part questions such as
  "hotel limit and who approves" or "certification repayment and leave pay-out" pull from several documents). Each
  query (plus the original question) retrieves its top 6 chunks by BM25 score in an in-memory index; the union is
  capped at 12 chunks. Reason: a single top-k often misses the second document in multi-part questions.
- **Refusal.** Three layers: (1) if no chunk shares any keyword with the question the LLM is not called; (2) the
  prompt requires `answered=false` unless the lines state the answer, with no outside knowledge or guessed numbers;
  (3) an answer with no valid citation is never returned. If the model fails or returns unusable output twice, the
  service returns HTTP 500, not a refusal, as the contract requires.
- **Secrets.** Keys come from environment variables; `.env` is git-ignored; `.env.example` is provided.

## Results
Run on the 15 provided questions with `python eval.py run test_questions.csv` (full details in `results.csv`):
- Correct answers: 12 / 12
- Correct refusals: 3 / 3 (pension percentage, dog in the office, stock option vesting)
- Failures: 0

Notes on honesty: this is a single run on a small test set, so it does not prove the assistant is always right.
The automatic check flagged Q2 as missing "31 March", but the answer did state it (false alarm, noted in results.csv).
Q6 (expense deadline) and Q10 (gift) were the questions most likely to go wrong: the policies also mention the 20th
payroll cut-off and a "can I keep it" framing, and the assistant handled both correctly. Answers can vary slightly
between runs.

## Known limitations
- Only `.md` policies are read; other formats are ignored.
- Chunk and quote granularity is one line or sentence, so a fact split across several lines needs several citations.
- Table rows are quoted as raw Markdown rows.
- Answers depend on the LLM; small local models are more likely to over-answer (missed refusals) on near-topic questions.
