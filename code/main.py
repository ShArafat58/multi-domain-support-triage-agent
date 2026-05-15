"""
Terminal entry point.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

from corpus import Corpus
from agent import TriageAgent

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
DEFAULT_INPUT = ROOT / "support_tickets" / "support_tickets.csv"
DEFAULT_OUTPUT = ROOT / "support_tickets" / "output.csv"


def main():
    load_dotenv(CODE_DIR / ".env")

    parser = argparse.ArgumentParser(description="Multi-Domain Support Triage Agent")
    parser.add_argument("--input", type=str, default=str(DEFAULT_INPUT))
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT))
    parser.add_argument("--model", type=str, default="llama-3.3-70b-versatile")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--sleep", type=float, default=2.5)
    args = parser.parse_args()

    if not os.environ.get("GROQ_API_KEY"):
        print("ERROR: GROQ_API_KEY not set. Add it to code/.env", file=sys.stderr)
        sys.exit(1)

    print("[main] Loading corpus...")
    corpus = Corpus()
    corpus.load()

    print(f"[main] Reading tickets from: {args.input}")
    df = pd.read_csv(args.input)
    if args.limit > 0:
        df = df.head(args.limit)
    print(f"[main] Total tickets: {len(df)}")

    agent = TriageAgent(corpus, model=args.model)

    results = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Triaging"):
        issue = str(row.get("Issue", "") or "")
        subject = str(row.get("Subject", "") or "")
        company = str(row.get("Company", "") or "None")

        out = agent.triage(issue=issue, subject=subject, company=company)

        results.append({
            "Issue": issue,
            "Subject": subject,
            "Company": company,
            "Response": out["response"],
            "Product Area": out["product_area"],
            "Status": out["status"],
            "Request Type": out["request_type"],
            "Justification": out["justification"],
        })

        if args.sleep > 0:
            time.sleep(args.sleep)

    out_df = pd.DataFrame(results)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.output, index=False)
    print(f"[main] Wrote {len(out_df)} rows to: {args.output}")
    print("[main] Status counts:")
    print(out_df["Status"].value_counts().to_string())


if __name__ == "__main__":
    main()
