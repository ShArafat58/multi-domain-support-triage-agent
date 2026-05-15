# Support Triage Agent

Terminal-based support triage agent for HackerRank, Claude, and Visa support tickets.

## Setup

```powershell
cd code
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
# edit .env and add your ANTHROPIC_API_KEY
```

## Run

```powershell
# Test with first 3 tickets
python main.py --limit 3

# Run on all tickets
python main.py
```

Output is written to `../support_tickets/output.csv`.

## Architecture

- `corpus.py` — loads all `.md` files under `data/`, builds a TF-IDF index over titles + categories + body text.
- `safety.py` — rule-based escalation patterns for fraud, account loss, disputes, legal threats, test integrity.
- `agent.py` — per-ticket pipeline: invalid check → safety check → retrieve top-5 docs → Claude LLM call → validated structured JSON.
- `main.py` — CLI entry point; reads input CSV, runs agent on each row, writes output CSV.
