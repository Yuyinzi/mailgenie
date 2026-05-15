"""Rule matching engine -- keyword, regex, and embedding-based matching."""

import re

from organize_gmail.config import RULES


# ============ RULE MATCHING ============


def _keyword_matches(keyword, subject):
    """Check if a keyword matches in subject using word boundaries.

    "code" matches "verification code" but NOT "leetcode".
    Multi-word keywords are matched as a phrase with word boundaries.
    """
    if not keyword:
        return False
    pattern = r"\b" + re.escape(keyword) + r"\b"
    return bool(re.search(pattern, subject))


def match_message(sender_domain, subject, rules):
    """Match a message against rules. Returns the matching label name or None."""
    sender_domain = sender_domain.lower()
    subject = subject.lower()

    for rule in rules:
        domains = [d.lower() for d in rule["domains"]]
        keywords = [k.lower() for k in rule["subject_keywords"]]

        domain_match = sender_domain in domains
        keyword_match = any(_keyword_matches(kw, subject) for kw in keywords)

        if rule["match_mode"] == "all":
            if domain_match and keyword_match:
                return rule["label"]
        else:  # "any"
            if domain_match or keyword_match:
                return rule["label"]

    return None


class RegexMatcher:
    """Matcher using regex-based keyword and domain matching."""

    def __init__(self, rules):
        self.rules = rules

    def match(self, sender_domain, subject):
        return match_message(sender_domain, subject, self.rules)


class EmbeddingMatcher:
    """Matcher using local sentence embeddings and cosine similarity.

    Requires sentence-transformers: pip install sentence-transformers
    Default model: all-MiniLM-L6-v2 (~80MB, fast, good quality)
    Alternative: BAAI/bge-small-en (~130MB, slightly better for semantic search)
    """

    def __init__(self, rules, model_name="all-MiniLM-L6-v2", threshold=0.4):
        try:
            from sentence_transformers import SentenceTransformer
            import numpy as np
        except ImportError as e:
            raise ImportError(
                "sentence-transformers is required for embedding matching. "
                "Install it: pip install sentence-transformers"
            ) from e

        self.rules = rules
        self.threshold = threshold
        self._np = np

        print(f"Loading embedding model: {model_name}...")
        self.model = SentenceTransformer(model_name)

        # Build reference texts for each category
        self.reference_texts = []
        self.labels = []
        for rule in rules:
            self.labels.append(rule["label"])
            parts = [f"Category: {rule['label']}"]
            if rule.get("domains"):
                parts.append(f"from {', '.join(rule['domains'])}")
            if rule.get("subject_keywords"):
                parts.append(f"about {', '.join(rule['subject_keywords'])}")
            self.reference_texts.append(". ".join(parts))

        # Pre-compute and normalize category embeddings
        self.category_embeddings = self.model.encode(
            self.reference_texts, convert_to_numpy=True, show_progress_bar=False
        )
        norms = np.linalg.norm(self.category_embeddings, axis=1, keepdims=True)
        self.category_embeddings = self.category_embeddings / norms

    def match(self, sender_domain, subject):
        """Embed email and return closest category above threshold, or None."""
        email_text = f"From {sender_domain}: {subject}"
        email_embedding = self.model.encode(
            [email_text], convert_to_numpy=True, show_progress_bar=False
        )
        email_embedding = email_embedding / self._np.linalg.norm(
            email_embedding, axis=1, keepdims=True
        )

        # Cosine similarity via dot product of normalized vectors
        similarities = self._np.dot(self.category_embeddings, email_embedding.T).flatten()

        best_idx = int(self._np.argmax(similarities))
        best_score = float(similarities[best_idx])

        if best_score < self.threshold:
            return None

        return self.labels[best_idx]
