"""
Loads all markdown files from data/ and builds a TF-IDF index for retrieval.
"""
import os
import re
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

COMPANY_FOLDERS = {
    "HackerRank": "hackerrank",
    "Claude": "claude",
    "Visa": "visa",
}


def _read_md(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return ""


def _clean(text: str) -> str:
    text = re.sub(r"!\[.*?\]\(.*?\)", " ", text)
    text = re.sub(r"\[(.*?)\]\(.*?\)", r"\1", text)
    text = re.sub(r"`{1,3}[^`]*`{1,3}", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _category_from_path(rel_path: str) -> str:
    parts = rel_path.replace("\\", "/").split("/")
    if len(parts) >= 2:
        return parts[1]
    return parts[0] if parts else "general"


class Corpus:
    def __init__(self):
        self.docs = []
        self.vectorizer = None
        self.matrix = None

    def load(self):
        for company, folder in COMPANY_FOLDERS.items():
            base = DATA_DIR / folder
            if not base.exists():
                continue
            for md in base.rglob("*.md"):
                raw = _read_md(md)
                if not raw.strip():
                    continue
                text = _clean(raw)
                if len(text) < 30:
                    continue
                rel = md.relative_to(DATA_DIR)
                title = md.stem.replace("-", " ").replace("_", " ")
                category = _category_from_path(str(rel))
                self.docs.append({
                    "company": company,
                    "category": category,
                    "path": str(rel),
                    "title": title,
                    "text": text,
                })
        print(f"[corpus] Loaded {len(self.docs)} documents")
        self._build_index()

    def _build_index(self):
        corpus_texts = [
            f"{d['title']} {d['category']} {d['text']}" for d in self.docs
        ]
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=50000,
            sublinear_tf=True,
        )
        self.matrix = self.vectorizer.fit_transform(corpus_texts)

    def search(self, query: str, company: str = None, top_k: int = 5):
        if not query.strip():
            return []
        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.matrix).flatten()

        candidates = list(range(len(self.docs)))
        if company and company in COMPANY_FOLDERS:
            candidates = [i for i in candidates if self.docs[i]["company"] == company]

        ranked = sorted(candidates, key=lambda i: -sims[i])[:top_k]
        results = []
        for i in ranked:
            if sims[i] <= 0:
                continue
            d = self.docs[i].copy()
            d["score"] = float(sims[i])
            d["snippet"] = d["text"][:1500]
            results.append(d)
        return results

    def detect_company(self, query: str) -> str:
        results = self.search(query, top_k=10)
        if not results:
            return "None"
        votes = {}
        for r in results:
            votes[r["company"]] = votes.get(r["company"], 0) + r["score"]
        return max(votes, key=votes.get) if votes else "None"
