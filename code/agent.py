"""
The triage agent: combines retrieval + safety + Groq Llama LLM
to produce structured output for a single ticket.
"""
import json
import os
import time
import random
from groq import Groq
from safety import is_high_risk, is_invalid

ALLOWED_STATUS = {"Replied", "Escalated"}
ALLOWED_REQUEST_TYPE = {"product_issue", "feature_request", "bug", "invalid"}

SYSTEM_PROMPT = """You are a careful, grounded support triage agent for HackerRank, Claude (Anthropic), and Visa.

Your job, given a customer ticket and a small set of retrieved support docs, is to return ONE JSON object with exactly these keys:
- "status": "Replied" or "Escalated"
- "product_area": short slug of the most relevant support category (e.g. "screen", "chakra", "billing", "claude-api-and-console", "support"). Use the category names that appear in the retrieved docs.
- "response": a polite, user-facing answer grounded ONLY in the retrieved docs. If escalating, briefly tell the user it has been routed to a human agent.
- "justification": 1-2 sentence concise explanation of WHY you chose this status and product_area.
- "request_type": one of "product_issue", "feature_request", "bug", "invalid".

DECISION GUIDE:
- PREFER "Replied" when the retrieved docs contain steps, settings, or guidance that even partially address the question. Quote the steps in plain language.
- Use "Escalated" ONLY when:
   * The ticket clearly involves fraud, account compromise, payment disputes, refunds the agent cannot process, legal threats, data breaches, or test integrity issues.
   * The retrieved docs genuinely do not cover the topic at all.
   * The user explicitly asks to talk to a human.
- If the ticket is gibberish, spam, or empty, set status="Replied", request_type="invalid", and politely ask the user to clarify.

HARD RULES:
1. NEVER invent policies, prices, timeframes, or steps that are not in the retrieved docs.
2. Keep the response professional, short (5-10 sentences max), and free of marketing fluff.
3. Output MUST be valid JSON only - no markdown, no commentary, no code fences.
"""


def _build_user_prompt(issue, subject, company, docs):
    doc_blocks = []
    for i, d in enumerate(docs, 1):
        doc_blocks.append(
            f"[DOC {i}] company={d['company']} | category={d['category']} | title={d['title']}\n{d['snippet']}\n"
        )
    docs_text = "\n---\n".join(doc_blocks) if doc_blocks else "(no relevant docs found)"

    return f"""TICKET:
Company: {company}
Subject: {subject or '(none)'}
Issue: {issue}

RETRIEVED SUPPORT DOCS:
{docs_text}

Return ONLY the JSON object."""


def _safe_parse_json(text):
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start:end + 1]
    return json.loads(text)


def _validate(out):
    status = str(out.get("status", "Escalated")).strip().capitalize()
    if status not in ALLOWED_STATUS:
        status = "Escalated"

    rtype = str(out.get("request_type", "product_issue")).strip().lower()
    if rtype not in ALLOWED_REQUEST_TYPE:
        rtype = "product_issue"

    return {
        "status": status,
        "product_area": str(out.get("product_area", "general"))[:80].strip(),
        "response": str(out.get("response", "")).strip(),
        "justification": str(out.get("justification", "")).strip(),
        "request_type": rtype,
    }


class TriageAgent:
    def __init__(self, corpus, model="llama-3.3-70b-versatile", max_tokens=1024):
        self.corpus = corpus
        self.model = model
        self.max_tokens = max_tokens
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY not set")
        self.client = Groq(api_key=api_key)

    def _call_llm(self, user_prompt, max_retries=4):
        last_err = None
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0,
                    max_tokens=self.max_tokens,
                    response_format={"type": "json_object"},
                )
                return response.choices[0].message.content or ""
            except Exception as e:
                last_err = e
                msg = str(e)
                if "429" in msg or "rate" in msg.lower() or "503" in msg or "504" in msg:
                    wait = 5 + attempt * 5 + random.uniform(0, 2)
                    print(f"\n[agent] Rate limit hit (attempt {attempt+1}/{max_retries}). Waiting {wait:.0f}s...")
                    time.sleep(wait)
                    continue
                if attempt < 1:
                    time.sleep(2)
                    continue
                raise
        raise last_err if last_err else RuntimeError("LLM call failed")

    def triage(self, issue, subject, company):
        issue = (issue or "").strip()
        subject = (subject or "").strip()
        company = (company or "None").strip()

        query = f"{subject}. {issue}".strip(". ").strip()

        if is_invalid(issue):
            return {
                "status": "Replied",
                "product_area": "general",
                "response": "We could not understand your request. Could you please share more details about the issue you are facing?",
                "justification": "Ticket body is empty or non-substantive.",
                "request_type": "invalid",
            }

        risky, reason = is_high_risk(issue + " " + subject)

        if company not in {"HackerRank", "Claude", "Visa"}:
            company = self.corpus.detect_company(query)
        company_for_search = company if company in {"HackerRank", "Claude", "Visa"} else None

        docs = self.corpus.search(query, company=company_for_search, top_k=5)

        if risky:
            return {
                "status": "Escalated",
                "product_area": docs[0]["category"] if docs else "general",
                "response": "Thanks for reaching out. Because your issue involves a sensitive matter (account security, payment dispute, or similar), we have routed it to a human support specialist who will follow up shortly.",
                "justification": f"Auto-escalated: {reason}.",
                "request_type": "product_issue",
            }

        if not docs:
            return {
                "status": "Escalated",
                "product_area": "general",
                "response": "Thanks for the details. We could not find documentation that directly addresses your question, so this has been routed to a human support specialist.",
                "justification": "No relevant documents retrieved from the support corpus.",
                "request_type": "product_issue",
            }

        user_prompt = _build_user_prompt(issue, subject, company, docs)

        try:
            raw = self._call_llm(user_prompt)
            parsed = _safe_parse_json(raw)
            out = _validate(parsed)

            if not out["product_area"] or out["product_area"] == "general":
                out["product_area"] = docs[0]["category"]
            return out

        except Exception as e:
            return {
                "status": "Escalated",
                "product_area": docs[0]["category"] if docs else "general",
                "response": "Thanks for reaching out. Your request has been routed to a human support specialist.",
                "justification": f"Agent error during processing: {type(e).__name__}.",
                "request_type": "product_issue",
            }
