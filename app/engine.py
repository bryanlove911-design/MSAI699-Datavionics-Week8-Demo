"""Pickle-free inference engine for the Datavionics SDR -> ATA chapter classifier.

Reproduces the Week 4 scikit-learn pipeline (Week 3 text normalization -> TF-IDF (sublinear tf, l2)
-> LinearSVC decision scores) with NumPy only. Loading uses JSON + NPZ (allow_pickle=False), so a
tampered model file cannot execute code, and the service does not need scikit-learn installed.
"""
from __future__ import annotations
import csv, html, json, re
from pathlib import Path
import numpy as np

# --- Week 3 normalization (identical to b747_week3_baseline.normalize_text) -----------------
REFERENCE = re.compile(
    r"\b\d{2}[- ]\d{2}(?:[- ]\d{2,3})?\b"
    r"|\b(?:ATA|JASC|CHAPTER|CH)\s*(?:CODE|NO\.?|NUMBER)?\s*[:#-]?\s*\d{2,4}\b"
    r"|\b(?:AMM|SRM|IPC|CMM|FIM|TSM|MPD)\s*\d{2,4}\b",
    flags=re.I,
)
TOKEN = re.compile(r"(?u)\b\w\w+\b")          # scikit-learn TfidfVectorizer default token_pattern


def load_abbreviations(path: Path) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    return {r["abbr"].strip().lower(): r["expansion"].strip().lower() for r in rows if r.get("abbr") and r.get("expansion")}


def normalize_text(text: str, abbreviations: dict[str, str]) -> str:
    text = html.unescape(re.sub(r"<[^>]+>", " ", text))
    text = REFERENCE.sub(" refnum ", text)        # mask manual references (label-leakage control)
    text = text.lower()
    text = re.sub(r"[^a-z0-9/\- ]+", " ", text)
    return " ".join(abbreviations.get(w, w) for w in text.split())


class Engine:
    def __init__(self, vocab: dict[str, int], classes, idf, coef, intercept, abbreviations, config=None):
        self.vocab, self.classes = vocab, np.array(classes)
        self.idf, self.coef, self.intercept = idf, coef, intercept
        self.abbr, self.config = abbreviations, config or {}
        self.inv_vocab = {i: t for t, i in vocab.items()}

    @classmethod
    def load(cls, model_dir: Path):
        model_dir = Path(model_dir)
        v = json.loads((model_dir / "vocab.json").read_text())
        w = np.load(model_dir / "weights.npz", allow_pickle=False)
        cfg_path = model_dir / "config.json"
        cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
        return cls(v["vocabulary"], v["classes"], w["idf"], w["coef"], w["intercept"],
                   load_abbreviations(model_dir / "abbreviations.csv"), cfg)

    # ---- features
    def _vector(self, normalized: str):
        counts: dict[int, int] = {}
        for tok in TOKEN.findall(normalized.lower()):
            j = self.vocab.get(tok)
            if j is not None: counts[j] = counts.get(j, 0) + 1
        if not counts: return np.array([], dtype=int), np.array([])
        idx = np.fromiter(counts.keys(), dtype=int); tf = np.fromiter(counts.values(), dtype=float)
        val = (1.0 + np.log(tf)) * self.idf[idx]
        val /= np.linalg.norm(val)
        return idx, val

    def scores_normalized(self, normalized_texts):
        out = np.empty((len(normalized_texts), len(self.classes)))
        for i, t in enumerate(normalized_texts):
            idx, val = self._vector(t)
            out[i] = self.coef[:, idx] @ val + self.intercept
        return out

    def scores(self, raw_texts):
        return self.scores_normalized([normalize_text(t, self.abbr) for t in raw_texts])

    def oov_rate(self, normalized: str) -> float:
        toks = TOKEN.findall(normalized.lower())
        return 0.0 if not toks else sum(t not in self.vocab for t in toks) / len(toks)

    # ---- one prediction with explanation and referral decision
    def predict(self, raw_text: str, top_k: int = 3, n_terms: int = 6, explain: bool = True):
        norm = normalize_text(raw_text, self.abbr)
        idx, val = self._vector(norm)
        s = (self.coef[:, idx] @ val + self.intercept) if len(idx) else self.intercept.copy()
        order = np.argsort(-s); top, second = order[0], order[1]
        margin = float(s[top] - s[second])
        thr = float(self.config.get("refer_threshold_margin", 0.0))
        oov = self.oov_rate(norm)
        reasons = []
        if len(idx) == 0: reasons.append("no known maintenance vocabulary in narrative")
        if margin < thr: reasons.append(f"low decision margin ({margin:.3f} < {thr:.3f})")
        # Week 6 rule R3: airframe-related chapters (structure, doors, flight-control surfaces) are the most common
        # confusion; refer when they are the top two and the margin is below a second, development-chosen threshold
        bset = set(self.config.get("boundary_classes", []))
        bthr = self.config.get("boundary_margin")
        c1, c2 = str(self.classes[top]), str(self.classes[second])
        if bthr is not None and c1 in bset and c2 in bset and thr <= margin < float(bthr):
            reasons.append(f"airframe chapter ambiguity ({c1} vs {c2}, margin {margin:.3f} < {float(bthr):.3f})")
        oov_max = self.config.get("max_oov_rate")
        if oov_max is not None and len(idx) and oov >= float(oov_max):
            reasons.append(f"high share of unknown words ({oov:.2f} >= {float(oov_max):.2f})")
        # exact per-term contribution to the predicted class's linear decision score (tf-idf value x weight)
        terms = []
        if explain:
            contrib = self.coef[top, idx] * val
            terms = [{"term": self.inv_vocab[int(j)], "contribution": round(float(c), 4)}
                     for j, c in sorted(zip(idx, contrib), key=lambda z: -z[1])[:n_terms] if c > 0]
        return {
            "decision": "REFER_TO_TECHNICIAN" if reasons else "SUGGEST",
            "review_required": True,  # every output requires authorized human review; decision marks escalation
            "suggested_ata_chapter": str(self.classes[top]),
            "top_k": [{"ata_chapter": str(self.classes[k]), "score": round(float(s[k]), 4)} for k in order[:top_k]],
            "margin": round(margin, 4), "refer_reasons": reasons,
            "supporting_terms": terms, "oov_rate": round(oov, 3),
        }
