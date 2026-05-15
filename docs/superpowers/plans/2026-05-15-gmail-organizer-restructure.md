# Gmail Organizer Restructure — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Split `organize_gmail.py` (954 lines) into a package of 6 focused modules, replace the original with a shim, and move `parse_pdf.py` out of the repo.

**Architecture:** Python package `organize_gmail/` with modules: `config`, `matching`, `gmail`, `analysis`, `operations`, `cli`. Each module has one responsibility. No logic changes — pure code movement. Tests updated with new import paths only.

**Tech Stack:** Python 3, google-api-python-client, openai, sentence-transformers (optional), pytest

---

### Task 1: Create package directory and config.py

**Files:**
- Create: `organize_gmail/__init__.py`
- Create: `organize_gmail/config.py`
- Modify: `organize_gmail.py` (delete lines 1-48 — imports, load_dotenv, RULES, DEFAULT_LABEL)

**Goal:** Bootstrap the package with the leaf module (no internal deps).

- [ ] **Step 1: Create the package directory**

```bash
mkdir -p organize_gmail
```

- [ ] **Step 2: Create `organize_gmail/__init__.py`** (empty)

```bash
touch organize_gmail/__init__.py
```

- [ ] **Step 3: Write `organize_gmail/config.py`**

Move the imports, `load_dotenv`, `RULES`, `DEFAULT_LABEL`, and `SCOPES` into config.py:

```python
"""Constants and environment configuration for the Gmail organizer."""

import os

from dotenv import load_dotenv

# Load environment variables from .env file (overrides existing vars)
load_dotenv(override=True)

RULES = [
    {
        "label": "Receipts",
        "domains": ["amazon.com", "stripe.com", "paypal.com"],
        "subject_keywords": ["invoice", "receipt", "order confirmed", "payment"],
        "match_mode": "any",
    },
    {
        "label": "Newsletters",
        "domains": ["substack.com", "mailchimp.com"],
        "subject_keywords": ["newsletter", "weekly", "digest"],
        "match_mode": "any",
    },
    {
        "label": "Social",
        "domains": ["twitter.com", "facebook.com", "linkedin.com"],
        "subject_keywords": ["notification", "alert", "update"],
        "match_mode": "any",
    },
    {
        "label": "Promotions",
        "domains": [],
        "subject_keywords": ["sale", "discount", "offer", "deal", "promo"],
        "match_mode": "any",
    },
]

DEFAULT_LABEL = "General"

SCOPES = [
    "https://www.googleapis.com/auth/gmail.modify",
    "https://www.googleapis.com/auth/gmail.settings.basic",
]
```

- [ ] **Step 4: Remove moved code from `organize_gmail.py`**

Delete lines 1-48 (everything from `#!/usr/bin/env python3` through `DEFAULT_LABEL = "General"`) and lines 194-197 (the `SCOPES` block).

Add this import at the top of `organize_gmail.py`:

```python
from organize_gmail.config import RULES, DEFAULT_LABEL, SCOPES
```

- [ ] **Step 5: Run tests to verify nothing is broken**

```bash
python -m pytest tests/test_organize_gmail.py -x -q
```

Expected: all tests pass (they still import from `organize_gmail` which re-exports everything via the added import).

- [ ] **Step 6: Commit**

```bash
git add organize_gmail/__init__.py organize_gmail/config.py organize_gmail.py
git commit -m "$(cat <<'EOF'
refactor: extract config module from organize_gmail

Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>
EOF
)"
```

---

### Task 2: Create matching.py

**Files:**
- Create: `organize_gmail/matching.py`
- Modify: `organize_gmail.py` (delete matching section, add import)

**Goal:** Move all rule matching logic (keyword, regex, embedding) into its own module.

- [ ] **Step 1: Write `organize_gmail/matching.py`**

Copy lines 51-161 from `organize_gmail.py` (everything from `# ============ RULE MATCHING ============` through the end of `EmbeddingMatcher`). Add the necessary imports at the top:

```python
"""Rule matching engine — keyword, regex, and embedding-based matching."""

import re

from organize_gmail.config import RULES
```

The rest of the file is the verbatim code from lines 51-161 of `organize_gmail.py`:

```python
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
```

- [ ] **Step 2: Update `organize_gmail.py`**

Delete lines 51-161 (the matching section) and add this import near the top:

```python
from organize_gmail.matching import _keyword_matches, match_message, RegexMatcher, EmbeddingMatcher
```

- [ ] **Step 3: Run tests**

```bash
python -m pytest tests/test_organize_gmail.py -x -q
```

Expected: all tests pass.

- [ ] **Step 4: Commit**

```bash
git add organize_gmail/matching.py organize_gmail.py
git commit -m "$(cat <<'EOF'
refactor: extract matching module from organize_gmail

Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>
EOF
)"
```

---

### Task 3: Create gmail.py

**Files:**
- Create: `organize_gmail/gmail.py`
- Modify: `organize_gmail.py` (delete gmail-related sections, add imports)

**Goal:** Move all low-level Gmail API operations into one module.

- [ ] **Step 1: Write `organize_gmail/gmail.py`**

The file contains sections copied verbatim from `organize_gmail.py`: message parsing (lines 164-189), authentication (lines 200-231), label management (lines 234-252), message operations (lines 255-287), state management (lines 290-306), and filter creation (lines 480-521). Also include `_get_label_map` (lines 312-316).

```python
"""Low-level Gmail API operations: auth, labels, messages, state, filters."""

import json
import os
import time

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

from organize_gmail.config import SCOPES, DEFAULT_LABEL


def extract_sender_domain(headers):
    """Extract sender domain from email headers."""
    for header in headers:
        if header["name"] == "From":
            from_value = header["value"]
            if "@" in from_value:
                if "<" in from_value and ">" in from_value:
                    email = from_value[
                        from_value.index("<") + 1 : from_value.index(">")
                    ]
                else:
                    email = from_value
                return email.split("@")[-1].lower()
    return ""


def extract_subject(headers):
    """Extract subject from email headers."""
    for header in headers:
        if header["name"] == "Subject":
            return header["value"].lower()
    return ""


def authenticate(credentials_path, token_path):
    """Authenticate with Gmail API. Returns the Gmail service object."""
    if not os.path.exists(credentials_path):
        raise FileNotFoundError(
            f"Gmail credentials not found: {credentials_path}\n"
            "Follow the setup instructions in README.md to create credentials.json"
        )

    creds = None
    if os.path.exists(token_path):
        try:
            creds = Credentials.from_authorized_user_file(token_path, SCOPES)
        except ValueError:
            os.remove(token_path)
            creds = None

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(
                credentials_path, SCOPES
            )
            creds = flow.run_local_server(port=0)

        with open(token_path, "w") as token:
            token.write(creds.to_json())
        os.chmod(token_path, 0o600)

    return build("gmail", "v1", credentials=creds)


def get_or_create_label(service, label_name):
    """Get a label ID, creating the label if it doesn't exist."""
    results = service.users().labels().list(userId="me").execute()
    labels = results.get("labels", [])

    for label in labels:
        if label["name"] == label_name:
            return label["id"]

    label_body = {
        "name": label_name,
        "labelListVisibility": "labelShow",
        "messageListVisibility": "show",
    }
    result = service.users().labels().create(userId="me", body=label_body).execute()
    return result["id"]


def fetch_unlabeled_messages(service, processed_ids=None, page_token=None):
    """Fetch inbox messages, optionally filtering out processed ones."""
    if processed_ids is None:
        processed_ids = set()

    results = (
        service.users()
        .messages()
        .list(
            userId="me",
            q="in:inbox",
            pageToken=page_token,
            maxResults=100,
        )
        .execute()
    )

    messages = results.get("messages", [])
    next_page_token = results.get("nextPageToken")

    new_messages = [m for m in messages if m["id"] not in processed_ids]

    return new_messages, next_page_token


def apply_label(service, msg_id, label_id):
    """Add a label to a specific message."""
    service.users().messages().modify(
        userId="me", id=msg_id, body={"addLabelIds": [label_id]}
    ).execute()


def load_processed_ids(state_path):
    """Load the set of processed message IDs from state file."""
    if not os.path.exists(state_path):
        return set()
    with open(state_path, "r") as f:
        return set(json.load(f))


def save_processed_ids(state_path, processed_ids):
    """Save processed message IDs atomically (temp file + rename)."""
    temp_path = state_path + ".tmp"
    with open(temp_path, "w") as f:
        json.dump(list(processed_ids), f)
    os.replace(temp_path, state_path)


def _get_label_map(service):
    """Build name->id and id->name mappings for all Gmail labels."""
    results = service.users().labels().list(userId="me").execute()
    labels = results.get("labels", [])
    return {l["name"]: l["id"] for l in labels}, {l["id"]: l["name"] for l in labels}


def build_filter_query(rule):
    """Build a Gmail filter query string from a rule."""
    parts = []

    if rule["domains"]:
        domain_query = " OR ".join(f"from:{d}" for d in rule["domains"])
        parts.append(f"({domain_query})")

    if rule["subject_keywords"]:
        keyword_query = " OR ".join(
            f"subject:{k}" for k in rule["subject_keywords"]
        )
        parts.append(f"({keyword_query})")

    if rule["match_mode"] == "all" and len(parts) > 1:
        return " AND ".join(parts)
    else:
        return " OR ".join(parts) if parts else ""


def create_gmail_filter(service, rule, label_id):
    """Create a native Gmail filter that auto-labels matching future emails."""
    query = build_filter_query(rule)
    if not query:
        return None

    filter_body = {
        "criteria": {"query": query},
        "action": {"addLabelIds": [label_id]},
    }

    result = (
        service.users()
        .settings()
        .filters()
        .create(userId="me", body=filter_body)
        .execute()
    )
    return result
```

- [ ] **Step 2: Update `organize_gmail.py`**

Delete the message parsing, authentication, label management, message operations, state management, `_get_label_map`, and filter creation sections. Remove the now-unnecessary import lines (`from google.auth.transport.requests import Request`, `from google.oauth2.credentials import Credentials`, `from google_auth_oauthlib.flow import InstalledAppFlow`, `from googleapiclient.discovery import build`).

Add this import:

```python
from organize_gmail.gmail import (
    extract_sender_domain, extract_subject, authenticate,
    get_or_create_label, fetch_unlabeled_messages, apply_label,
    load_processed_ids, save_processed_ids,
    build_filter_query, create_gmail_filter,
)
```

- [ ] **Step 3: Run tests**

```bash
python -m pytest tests/test_organize_gmail.py -x -q
```

Expected: all tests pass.

- [ ] **Step 4: Commit**

```bash
git add organize_gmail/gmail.py organize_gmail.py
git commit -m "$(cat <<'EOF'
refactor: extract gmail module from organize_gmail

Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>
EOF
)"
```

---

### Task 4: Create analysis.py

**Files:**
- Create: `organize_gmail/analysis.py`
- Modify: `organize_gmail.py` (delete analysis section, add import)

**Goal:** Move all LLM-powered email analysis into its own module.

- [ ] **Step 1: Write `organize_gmail/analysis.py`**

Copy lines 543-833 from `organize_gmail.py` (everything from `# ============ EMAIL ANALYSIS ============` through the end of `analyze_emails`). Add necessary imports:

```python
"""LLM-powered email analysis: domain aggregation, categorization, rule generation."""

import json
import os
import sys
import time

from openai import OpenAI

from organize_gmail.gmail import extract_sender_domain, extract_subject


# Create LLM client from environment variables
_llm_client = None


def get_llm_client():
    """Get or create the OpenAI-compatible LLM client."""
    global _llm_client
    if _llm_client is not None:
        return _llm_client

    api_key = os.environ.get("OPENAI_API_KEY")
    base_url = os.environ.get("OPENAI_BASE_URL")

    if not api_key:
        raise RuntimeError(
            "Set OPENAI_API_KEY in your .env file or environment"
        )

    kwargs = {"api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url

    _llm_client = OpenAI(**kwargs)
    return _llm_client


def call_llm(messages, model=None):
    """Call LLM API using OpenAI SDK."""
    client = get_llm_client()
    model = model or os.environ.get("OPENAI_MODEL", "gpt-4o")

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        response_format={"type": "json_object"},
    )

    return response.choices[0].message.content


def fetch_all_messages(service, max_results=100, page_token=None):
    """Fetch messages from all mail (not limited to inbox)."""
    results = (
        service.users()
        .messages()
        .list(
            userId="me",
            q="",
            pageToken=page_token,
            maxResults=max_results,
        )
        .execute()
    )

    messages = results.get("messages", [])
    next_page_token = results.get("nextPageToken")

    return messages, next_page_token


def aggregate_domains(email_data, max_subjects=5):
    """Aggregate email data by sender domain.

    Returns: {domain: {"count": N, "subjects": [sample subjects]}}
    """
    domains = {}
    for item in email_data:
        domain = item["domain"]
        subject = item["subject"]

        if domain not in domains:
            domains[domain] = {"count": 0, "subjects": []}

        domains[domain]["count"] += 1
        if len(domains[domain]["subjects"]) < max_subjects:
            domains[domain]["subjects"].append(subject)

    return domains


def chunk_domains(domain_data, chunk_size=50):
    """Split domain data into chunks of specified size."""
    items = list(domain_data.items())
    return [
        dict(items[i : i + chunk_size])
        for i in range(0, len(items), chunk_size)
    ]


def build_categorization_prompt(domains_chunk):
    """Build a prompt for the LLM to categorize sender domains."""
    if not domains_chunk:
        return ""

    lines = [
        "You are organizing a Gmail inbox. Categorize these sender domains into logical groups.",
        "",
        "For each group, provide:",
        "- name: a concise category name (1-2 words, suitable for a Gmail label)",
        "- domains: list of domains in this category",
        "- keywords: common subject line keywords that identify this category",
        "",
        "Domains to categorize:",
        "",
    ]

    for domain, data in domains_chunk.items():
        count = data["count"]
        subjects = data["subjects"]
        lines.append(f"Domain: {domain} ({count} emails)")
        if subjects:
            lines.append(f"  Sample subjects: {', '.join(subjects)}")
        lines.append("")

    lines.extend([
        "Output as JSON with this exact structure:",
        '{"categories": [{"name": "...", "domains": ["..."], "keywords": ["..."]}]}',
        "",
        "Guidelines:",
        "- Use broad categories like Receipts, Newsletters, Social, Promotions, Work, Support, etc.",
        "- A domain can only belong to ONE category",
        "- Include ALL domains in your output",
        "- Keep category names short and clear",
        "",
        "Important — keyword guidance:",
        "- Prefer DOMAIN matching over keyword matching. Most categorization should be by domain.",
        "- Only include keywords if they unambiguously identify the category.",
        "- AVOID short common words like 'code', 'alert', 'update', 'order' — they cause false matches",
        "  (e.g., 'code' would wrongly match emails from 'leetcode.com' or 'discount code').",
        "- Prefer SPECIFIC multi-word phrases like 'verification code', 'order shipped',",
        "  'payment receipt', 'newsletter digest'.",
        "- If unsure, leave keywords empty — domain matching alone is usually enough.",
    ])

    return "\n".join(lines)


def categorize_domains(domain_data, chunk_size=50):
    """Categorize domains using LLM in batched prompts."""
    chunks = chunk_domains(domain_data, chunk_size)
    all_categories = []

    for i, chunk in enumerate(chunks):
        prompt = build_categorization_prompt(chunk)
        messages = [{"role": "user", "content": prompt}]

        print(f"  Analyzing batch {i + 1}/{len(chunks)} ({len(chunk)} domains)...")
        try:
            response = call_llm(messages)
            result = json.loads(response)
            categories = result.get("categories", [])
            all_categories.extend(categories)
        except (json.JSONDecodeError, KeyError, RuntimeError) as e:
            print(f"  Warning: failed to process batch {i + 1}: {e}")
            continue

        if i < len(chunks) - 1:
            time.sleep(1)

    return all_categories


def consolidate_categories(results):
    """Merge categories with similar names and deduplicate domains."""
    normalized = {}

    for cat in results:
        name = cat.get("name", "General").strip()
        key = name.lower().rstrip("s")

        if key not in normalized:
            normalized[key] = {
                "name": name,
                "domains": set(),
                "keywords": set(),
            }
        else:
            if name[0].isupper() and normalized[key]["name"][0].islower():
                normalized[key]["name"] = name

        normalized[key]["domains"].update(cat.get("domains", []))
        normalized[key]["keywords"].update(cat.get("keywords", []))

    consolidated = []
    for key, data in normalized.items():
        consolidated.append({
            "name": data["name"],
            "domains": sorted(list(data["domains"])),
            "keywords": sorted(list(data["keywords"])),
        })

    return consolidated


def generate_rules(categories):
    """Convert categorized domains into RULES format."""
    rules = []
    for cat in categories:
        rules.append({
            "label": cat["name"],
            "domains": cat.get("domains", []),
            "subject_keywords": cat.get("keywords", []),
            "match_mode": "any",
        })
    return rules


def analyze_emails(service, max_emails=1000):
    """Analyze emails and discover categories using LLM."""
    # Verify LLM credentials are configured
    try:
        get_llm_client()
    except RuntimeError as e:
        print(f"Error: {e}")
        print("Create a .env file with OPENAI_API_KEY and optionally OPENAI_BASE_URL")
        sys.exit(1)

    print(f"Fetching up to {max_emails} emails for analysis...")

    all_messages = []
    page_token = None
    while len(all_messages) < max_emails:
        messages, page_token = fetch_all_messages(
            service, max_results=min(100, max_emails - len(all_messages)), page_token=page_token
        )
        if not messages:
            break
        all_messages.extend(messages)
        if not page_token:
            break

    print(f"Fetched {len(all_messages)} emails. Extracting sender data...")

    email_data = []
    for msg_ref in all_messages:
        msg = (
            service.users()
            .messages()
            .get(
                userId="me",
                id=msg_ref["id"],
                format="metadata",
                metadataHeaders=["From", "Subject"],
            )
            .execute()
        )
        headers = msg.get("payload", {}).get("headers", [])
        domain = extract_sender_domain(headers)
        subject = extract_subject(headers)
        if domain:
            email_data.append({"domain": domain, "subject": subject})

    domain_data = aggregate_domains(email_data)
    print(f"Found {len(domain_data)} unique sender domains.")

    domain_data = dict(
        sorted(domain_data.items(), key=lambda x: x[1]["count"], reverse=True)
    )

    print(f"Categorizing domains with LLM (batch size: 50)...")
    categories = categorize_domains(domain_data, chunk_size=50)
    categories = consolidate_categories(categories)

    print(f"\nDiscovered {len(categories)} categories:")
    for cat in categories:
        domain_count = len(cat["domains"])
        print(f"  {cat['name']}: {domain_count} domains")

    rules = generate_rules(categories)

    rules_path = "generated_rules.json"
    with open(rules_path, "w") as f:
        json.dump(rules, f, indent=2)
    print(f"\nGenerated rules saved to {rules_path}")

    return rules
```

- [ ] **Step 2: Update `organize_gmail.py`**

Delete the entire email analysis section (lines 543-833). Remove the `from openai import OpenAI` import.

Add this import:

```python
from organize_gmail.analysis import (
    fetch_all_messages, aggregate_domains, chunk_domains,
    build_categorization_prompt, get_llm_client, call_llm,
    categorize_domains, consolidate_categories, generate_rules,
    analyze_emails,
)
```

- [ ] **Step 3: Run tests**

```bash
python -m pytest tests/test_organize_gmail.py -x -q
```

Expected: all tests pass.

- [ ] **Step 4: Commit**

```bash
git add organize_gmail/analysis.py organize_gmail.py
git commit -m "$(cat <<'EOF'
refactor: extract analysis module from organize_gmail

Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>
EOF
)"
```

---

### Task 5: Create operations.py

**Files:**
- Create: `organize_gmail/operations.py`
- Modify: `organize_gmail.py` (delete `_get_label_map`, `run_relabel`, `run_bulk_cleanup`, `run_filter_setup`, add import)

**Goal:** Move the three orchestration functions into their own module.

- [ ] **Step 1: Write `organize_gmail/operations.py`**

Copy the `_get_label_map` function (lines 312-316), `run_relabel` (lines 319-398), `run_bulk_cleanup` (lines 401-477), and `run_filter_setup` (lines 524-540) from `organize_gmail.py`.

Note: `_get_label_map` was already moved to `gmail.py` in Task 3. Keep it there as a private utility. `operations.py` imports it from `gmail.py`.

```python
"""High-level orchestration: bulk cleanup, relabel, and filter setup."""

import time

from organize_gmail.config import DEFAULT_LABEL
from organize_gmail.matching import RegexMatcher
from organize_gmail.gmail import (
    extract_sender_domain, extract_subject, get_or_create_label,
    fetch_unlabeled_messages, apply_label, load_processed_ids,
    save_processed_ids, _get_label_map, create_gmail_filter,
)


def run_relabel(service, rules, dry_run=False, matcher=None):
    """Re-evaluate already-labeled emails and fix mismatched labels."""
    if matcher is None:
        matcher = RegexMatcher(rules)

    name_to_id, id_to_name = _get_label_map(service)

    managed = {rule["label"] for rule in rules}
    managed.add(DEFAULT_LABEL)
    managed_ids = {name_to_id[n] for n in managed if n in name_to_id}

    label_ids = {}
    for name in managed:
        label_ids[name] = get_or_create_label(service, name)

    fixed = 0
    checked = 0
    page_token = None

    while True:
        results = (
            service.users()
            .messages()
            .list(userId="me", maxResults=100, pageToken=page_token)
            .execute()
        )
        messages = results.get("messages", [])
        page_token = results.get("nextPageToken")

        if not messages:
            break

        for msg_ref in messages:
            msg_id = msg_ref["id"]
            msg = (
                service.users()
                .messages()
                .get(
                    userId="me",
                    id=msg_id,
                    format="metadata",
                    metadataHeaders=["From", "Subject"],
                )
                .execute()
            )

            current_ids = msg.get("labelIds", [])
            current_managed = [id_to_name[lid] for lid in current_ids if lid in managed_ids]

            if not current_managed:
                continue

            checked += 1
            headers = msg.get("payload", {}).get("headers", [])
            sender_domain = extract_sender_domain(headers)
            subject = extract_subject(headers)

            new_label = matcher.match(sender_domain, subject)
            if new_label is None:
                new_label = DEFAULT_LABEL

            if new_label != current_managed[0]:
                remove_ids = [name_to_id[n] for n in current_managed if n in name_to_id]
                if not dry_run:
                    service.users().messages().modify(
                        userId="me",
                        id=msg_id,
                        body={
                            "removeLabelIds": remove_ids,
                            "addLabelIds": [label_ids[new_label]],
                        },
                    ).execute()
                    time.sleep(0.1)
                print(f"  {current_managed[0]} → {new_label}")
                fixed += 1

        if not page_token:
            break

    print(f"\nDone! Checked {checked} labeled emails, fixed {fixed}.")


def run_bulk_cleanup(service, rules, state_path, dry_run=False, matcher=None):
    """Orchestrate bulk labeling of unlabeled emails."""
    if matcher is None:
        matcher = RegexMatcher(rules)

    processed_ids = load_processed_ids(state_path)
    label_ids = {}

    for rule in rules:
        label_name = rule["label"]
        label_ids[label_name] = get_or_create_label(service, label_name)

    label_ids[DEFAULT_LABEL] = get_or_create_label(service, DEFAULT_LABEL)

    total_labeled = 0
    label_counts = {name: 0 for name in label_ids}

    page_token = None
    while True:
        messages, page_token = fetch_unlabeled_messages(
            service, processed_ids, page_token
        )

        if not messages:
            if not page_token:
                break
            continue

        for msg_ref in messages:
            msg_id = msg_ref["id"]

            msg = (
                service.users()
                .messages()
                .get(
                    userId="me",
                    id=msg_id,
                    format="metadata",
                    metadataHeaders=["From", "Subject"],
                )
                .execute()
            )

            headers = msg.get("payload", {}).get("headers", [])
            sender_domain = extract_sender_domain(headers)
            subject = extract_subject(headers)

            label_name = matcher.match(sender_domain, subject)
            if label_name is None:
                label_name = DEFAULT_LABEL

            if not dry_run:
                apply_label(service, msg_id, label_ids[label_name])
                processed_ids.add(msg_id)
                time.sleep(0.1)

            label_counts[label_name] += 1
            total_labeled += 1

            if total_labeled % 50 == 0:
                print(f"Processed {total_labeled} emails...")

        if not dry_run:
            save_processed_ids(state_path, processed_ids)

        if not page_token:
            break

    print(f"\nDone! Labeled {total_labeled} emails:")
    for name, count in label_counts.items():
        if count > 0:
            print(f"  {name}: {count}")

    return total_labeled


def run_filter_setup(service, rules):
    """Create Gmail filters for all rules."""
    created = 0
    failed = 0
    for rule in rules:
        label_name = rule["label"]
        try:
            label_id = get_or_create_label(service, label_name)
            create_gmail_filter(service, rule, label_id)
            print(f"  Created filter for: {label_name}")
            created += 1
        except Exception as e:
            print(f"  Failed to create filter for {label_name}: {e}")
            failed += 1
        time.sleep(0.5)

    print(f"\nFilter setup complete: {created} created, {failed} failed")
```

- [ ] **Step 2: Update `organize_gmail.py`**

Delete `run_relabel`, `run_bulk_cleanup`, and `run_filter_setup`. Remove the now-unnecessary imports that were only used by these functions.

Add this import:

```python
from organize_gmail.operations import run_relabel, run_bulk_cleanup, run_filter_setup
```

- [ ] **Step 3: Run tests**

```bash
python -m pytest tests/test_organize_gmail.py -x -q
```

Expected: all tests pass.

- [ ] **Step 4: Commit**

```bash
git add organize_gmail/operations.py organize_gmail.py
git commit -m "$(cat <<'EOF'
refactor: extract operations module from organize_gmail

Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>
EOF
)"
```

---

### Task 6: Create cli.py and __main__.py

**Files:**
- Create: `organize_gmail/cli.py`
- Create: `organize_gmail/__main__.py`
- Modify: `organize_gmail.py` (replace with shim)

**Goal:** Extract the CLI entry point, create `__main__.py` for `python -m` support, and replace `organize_gmail.py` with a 2-line shim.

- [ ] **Step 1: Write `organize_gmail/cli.py`**

Copy the `main()` function (lines 839-954) from `organize_gmail.py`:

```python
"""CLI entry point for the Gmail organizer."""

import argparse
import json
import sys

from organize_gmail.config import RULES
from organize_gmail.matching import EmbeddingMatcher
from organize_gmail.gmail import authenticate
from organize_gmail.analysis import analyze_emails
from organize_gmail.operations import run_bulk_cleanup, run_relabel, run_filter_setup


def main():
    """CLI entry point for the Gmail organizer."""
    parser = argparse.ArgumentParser(description="Organize Gmail inbox")
    parser.add_argument(
        "--cleanup", action="store_true", help="Run bulk cleanup"
    )
    parser.add_argument(
        "--setup-filters", action="store_true", help="Create Gmail filters"
    )
    parser.add_argument(
        "--relabel",
        action="store_true",
        help="Re-evaluate already-labeled emails and fix mismatched labels",
    )
    parser.add_argument(
        "--analyze",
        action="store_true",
        help="Analyze emails and discover categories using LLM",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=1000,
        help="Max emails to analyze (default: 1000)",
    )
    parser.add_argument(
        "--rules-file",
        default=None,
        help="Load rules from JSON file instead of using hardcoded RULES (e.g., generated_rules.json)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview without making changes",
    )
    parser.add_argument(
        "--credentials",
        default="credentials.json",
        help="Path to credentials.json",
    )
    parser.add_argument(
        "--token", default="token.json", help="Path to token.json"
    )
    parser.add_argument(
        "--state",
        default="processed_state.json",
        help="Path to state file",
    )
    parser.add_argument(
        "--method",
        choices=["regex", "embedding"],
        default="regex",
        help="Matching method: regex (default, fast, keyword-based) or embedding (semantic similarity using local models)",
    )
    parser.add_argument(
        "--embedding-model",
        default="all-MiniLM-L6-v2",
        help="Sentence-transformers model for embedding method (default: all-MiniLM-L6-v2). Try BAAI/bge-small-en for better accuracy.",
    )
    parser.add_argument(
        "--embedding-threshold",
        type=float,
        default=0.4,
        help="Minimum cosine similarity for embedding matching (default: 0.4). Lower = more lenient, higher = stricter.",
    )

    args = parser.parse_args()

    if not args.cleanup and not args.setup_filters and not args.analyze and not args.relabel:
        parser.print_help()
        sys.exit(1)

    service = authenticate(args.credentials, args.token)

    if args.rules_file:
        with open(args.rules_file, "r") as f:
            rules = json.load(f)
        print(f"Loaded {len(rules)} rules from {args.rules_file}")
    else:
        rules = RULES

    matcher = None
    if args.method == "embedding":
        matcher = EmbeddingMatcher(rules, model_name=args.embedding_model, threshold=args.embedding_threshold)
        print(f"Using embedding matcher (model={args.embedding_model}, threshold={args.embedding_threshold})")

    if args.analyze:
        rules = analyze_emails(service, args.sample)
        print("\nApply these rules? (y/n): ", end="")
        response = input().strip().lower()
        if response == "y":
            run_bulk_cleanup(service, rules, args.state, dry_run=args.dry_run, matcher=matcher)
            run_filter_setup(service, rules)
        else:
            print("Rules saved but not applied. Review generated_rules.json")
        return

    if args.relabel:
        run_relabel(service, rules, dry_run=args.dry_run, matcher=matcher)

    if args.cleanup:
        run_bulk_cleanup(
            service, rules, args.state, dry_run=args.dry_run, matcher=matcher
        )

    if args.setup_filters:
        run_filter_setup(service, rules)
```

- [ ] **Step 2: Create `organize_gmail/__main__.py`**

```python
from organize_gmail.cli import main

main()
```

- [ ] **Step 3: Replace `organize_gmail.py` with a shim**

At this point, `organize_gmail.py` should contain only re-export imports. Replace the entire file with:

```python
#!/usr/bin/env python3
"""Backward-compatible entry point for the Gmail organizer."""
from organize_gmail.cli import main

main()
```

- [ ] **Step 4: Update the shim to re-export everything the tests need**

The tests still import specific names from `organize_gmail` (e.g., `from organize_gmail import authenticate`). The shim must re-export them:

```python
#!/usr/bin/env python3
"""Backward-compatible entry point for the Gmail organizer."""

# Re-exports for backward compatibility (used by tests and direct imports)
from organize_gmail.config import RULES, DEFAULT_LABEL, SCOPES
from organize_gmail.matching import (
    _keyword_matches, match_message, RegexMatcher, EmbeddingMatcher,
)
from organize_gmail.gmail import (
    extract_sender_domain, extract_subject, authenticate,
    get_or_create_label, fetch_unlabeled_messages, apply_label,
    load_processed_ids, save_processed_ids,
    build_filter_query, create_gmail_filter,
)
from organize_gmail.analysis import (
    fetch_all_messages, aggregate_domains, chunk_domains,
    build_categorization_prompt, get_llm_client, call_llm,
    categorize_domains, consolidate_categories, generate_rules,
    analyze_emails,
)
from organize_gmail.operations import (
    run_relabel, run_bulk_cleanup, run_filter_setup,
)
from organize_gmail.cli import main

if __name__ == "__main__":
    main()
```

This preserves backward compatibility — `from organize_gmail import authenticate` still works.

- [ ] **Step 5: Run tests**

```bash
python -m pytest tests/test_organize_gmail.py -x -q
```

Expected: all tests pass.

- [ ] **Step 6: Verify `python -m organize_gmail` works**

```bash
python -m organize_gmail --help
```

Expected: shows the argparse help text.

- [ ] **Step 7: Verify `python organize_gmail.py --help` works**

```bash
python organize_gmail.py --help
```

Expected: shows the argparse help text.

- [ ] **Step 8: Commit**

```bash
git add organize_gmail/cli.py organize_gmail/__main__.py organize_gmail.py
git commit -m "$(cat <<'EOF'
refactor: extract CLI module, add __main__.py, shim-ify root script

Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>
EOF
)"
```

---

### Task 7: Move parse_pdf.py out of the repo

**Files:**
- Remove: `parse_pdf.py`
- Create: `../pdf-parser/parse_pdf.py`
- Create: `../pdf-parser/requirements.txt`

**Goal:** Remove the unrelated PDF parser from this repo and give it its own home.

- [ ] **Step 1: Create the pdf-parser directory and requirements**

```bash
mkdir -p ../pdf-parser
```

Write `../pdf-parser/requirements.txt`:

```txt
pdfplumber>=0.9.0
openpyxl>=3.1.0
```

- [ ] **Step 2: Move parse_pdf.py**

```bash
git mv parse_pdf.py ../pdf-parser/parse_pdf.py
```

Actually, `git mv` only works within the repo. Do it in two steps:

```bash
cp parse_pdf.py ../pdf-parser/parse_pdf.py
git rm parse_pdf.py
```

- [ ] **Step 3: Verify the moved file is intact**

```bash
wc -l ../pdf-parser/parse_pdf.py
```

Expected: 287 (same line count as before).

- [ ] **Step 4: Commit**

```bash
git add -u parse_pdf.py
git commit -m "$(cat <<'EOF'
refactor: remove unrelated parse_pdf.py from repo

Moved to ../pdf-parser/ as its own independent project.

Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>
EOF
)"
```

---

### Task 8: Update test imports to new module paths

**Files:**
- Modify: `tests/test_organize_gmail.py`

**Goal:** Update all imports and mock paths from `organize_gmail.X` to `organize_gmail.module.X`.

- [ ] **Step 1: Update the import block (lines 7-37)**

Replace:

```python
from organize_gmail import (
    SCOPES,
    RULES,
    DEFAULT_LABEL,
    match_message,
    RegexMatcher,
    EmbeddingMatcher,
    extract_sender_domain,
    extract_subject,
    authenticate,
    get_or_create_label,
    fetch_unlabeled_messages,
    apply_label,
    load_processed_ids,
    save_processed_ids,
    run_bulk_cleanup,
    build_filter_query,
    create_gmail_filter,
    run_filter_setup,
    main,
    fetch_all_messages,
    aggregate_domains,
    chunk_domains,
    build_categorization_prompt,
    call_llm,
    get_llm_client,
    categorize_domains,
    consolidate_categories,
    generate_rules,
    run_relabel,
)
```

With:

```python
from organize_gmail.config import SCOPES, RULES, DEFAULT_LABEL
from organize_gmail.matching import (
    match_message, RegexMatcher, EmbeddingMatcher,
)
from organize_gmail.gmail import (
    extract_sender_domain, extract_subject, authenticate,
    get_or_create_label, fetch_unlabeled_messages, apply_label,
    load_processed_ids, save_processed_ids,
    build_filter_query, create_gmail_filter,
)
from organize_gmail.analysis import (
    fetch_all_messages, aggregate_domains, chunk_domains,
    build_categorization_prompt, call_llm, get_llm_client,
    categorize_domains, consolidate_categories, generate_rules,
)
from organize_gmail.operations import (
    run_bulk_cleanup, run_filter_setup, run_relabel,
)
from organize_gmail.cli import main
```

- [ ] **Step 2: Update mock patch paths**

Replace all `@patch("organize_gmail.X")` decorators with their new module paths. The complete mapping:

| Old path | New path |
|---|---|
| `organize_gmail.build` | `organize_gmail.gmail.build` |
| `organize_gmail.os.path.exists` | `organize_gmail.gmail.os.path.exists` |
| `organize_gmail.Credentials.from_authorized_user_file` | `organize_gmail.gmail.Credentials.from_authorized_user_file` |
| `organize_gmail.InstalledAppFlow.from_client_secrets_file` | `organize_gmail.gmail.InstalledAppFlow.from_client_secrets_file` |
| `organize_gmail.os.chmod` | `organize_gmail.gmail.os.chmod` |
| `organize_gmail.os.remove` | `organize_gmail.gmail.os.remove` |
| `organize_gmail.Request` | `organize_gmail.gmail.Request` |
| `organize_gmail.authenticate` | `organize_gmail.cli.authenticate` |
| `organize_gmail.run_bulk_cleanup` | `organize_gmail.cli.run_bulk_cleanup` |
| `organize_gmail.run_filter_setup` | `organize_gmail.cli.run_filter_setup` |
| `organize_gmail._llm_client` | `organize_gmail.analysis._llm_client` |
| `organize_gmail.OpenAI` | `organize_gmail.analysis.OpenAI` |
| `organize_gmail.call_llm` | `organize_gmail.analysis.call_llm` |
| `organize_gmail.time.sleep` (in TestRunBulkCleanup, TestRunRelabel, TestRunFilterSetup) | `organize_gmail.operations.time.sleep` |
| `organize_gmail.time.sleep` (in TestCategorizeDomains) | `organize_gmail.analysis.time.sleep` |

Use sed for the bulk replacements:

```bash
# gmail.py patches
sed -i '' 's/@patch("organize_gmail\.build"/@patch("organize_gmail.gmail.build"/g' tests/test_organize_gmail.py
sed -i '' 's/@patch("organize_gmail\.os\.path\.exists"/@patch("organize_gmail.gmail.os.path.exists"/g' tests/test_organize_gmail.py
sed -i '' 's/@patch("organize_gmail\.Credentials\.from_authorized_user_file"/@patch("organize_gmail.gmail.Credentials.from_authorized_user_file"/g' tests/test_organize_gmail.py
sed -i '' 's/@patch("organize_gmail\.InstalledAppFlow\.from_client_secrets_file"/@patch("organize_gmail.gmail.InstalledAppFlow.from_client_secrets_file"/g' tests/test_organize_gmail.py
sed -i '' 's/@patch("organize_gmail\.os\.chmod"/@patch("organize_gmail.gmail.os.chmod"/g' tests/test_organize_gmail.py
sed -i '' 's/@patch("organize_gmail\.os\.remove"/@patch("organize_gmail.gmail.os.remove"/g' tests/test_organize_gmail.py
sed -i '' 's/@patch("organize_gmail\.Request"/@patch("organize_gmail.gmail.Request"/g' tests/test_organize_gmail.py

# cli.py patches
sed -i '' 's/@patch("organize_gmail\.authenticate"/@patch("organize_gmail.cli.authenticate"/g' tests/test_organize_gmail.py
sed -i '' 's/@patch("organize_gmail\.run_bulk_cleanup"/@patch("organize_gmail.cli.run_bulk_cleanup"/g' tests/test_organize_gmail.py
sed -i '' 's/@patch("organize_gmail\.run_filter_setup"/@patch("organize_gmail.cli.run_filter_setup"/g' tests/test_organize_gmail.py

# analysis.py patches
sed -i '' 's/@patch("organize_gmail\._llm_client"/@patch("organize_gmail.analysis._llm_client"/g' tests/test_organize_gmail.py
sed -i '' 's/@patch("organize_gmail\.OpenAI"/@patch("organize_gmail.analysis.OpenAI"/g' tests/test_organize_gmail.py
sed -i '' 's/@patch("organize_gmail\.call_llm"/@patch("organize_gmail.analysis.call_llm"/g' tests/test_organize_gmail.py

# time.sleep: bulk-replace all to operations.time.sleep (covers 8 of 9 occurrences
# across TestRunBulkCleanup, TestRunRelabel, TestRunFilterSetup)
sed -i '' 's/@patch("organize_gmail\.time\.sleep"/@patch("organize_gmail.operations.time.sleep"/g' tests/test_organize_gmail.py

# Then manually fix the ONE occurrence in TestCategorizeDomains (~line 1349):
# Change @patch("organize_gmail.operations.time.sleep") to
#         @patch("organize_gmail.analysis.time.sleep")
# on the line directly above `def test_processes_all_chunks`

- [ ] **Step 3: Run tests**

```bash
python -m pytest tests/test_organize_gmail.py -x -q
```

Expected: all tests pass.

- [ ] **Step 4: Commit**

```bash
git add tests/test_organize_gmail.py
git commit -m "$(cat <<'EOF'
refactor: update test imports to new module paths

Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>
EOF
)"
```

---

### Task 9: Final verification and cleanup

**Files:**
- Verify: all files present and correct
- Modify: `organize_gmail/__init__.py` (optional public API)

**Goal:** Run full test suite, verify the package is importable, and clean up any remaining loose ends.

- [ ] **Step 1: Run full test suite**

```bash
python -m pytest tests/ -v
```

Expected: all 60+ tests pass.

- [ ] **Step 2: Verify the package is importable from Python**

```bash
python -c "
from organize_gmail.config import RULES, SCOPES
from organize_gmail.matching import RegexMatcher
from organize_gmail.gmail import authenticate
from organize_gmail.analysis import analyze_emails
from organize_gmail.operations import run_bulk_cleanup
from organize_gmail.cli import main
print('All imports successful')
"
```

Expected: `All imports successful`

- [ ] **Step 3: Verify both CLI invocation methods work**

```bash
python -m organize_gmail --help
python organize_gmail.py --help
```

Expected: both show the argparse help text.

- [ ] **Step 4: Verify final file structure**

```bash
find organize_gmail -type f | sort
```

Expected:
```
organize_gmail/__init__.py
organize_gmail/__main__.py
organize_gmail/analysis.py
organize_gmail/cli.py
organize_gmail/config.py
organize_gmail/gmail.py
organize_gmail/matching.py
organize_gmail/operations.py
```

- [ ] **Step 5: Verify no remaining references to old paths**

```bash
grep -r "from organize_gmail import" tests/ organize_gmail.py 2>/dev/null || echo "No old-style imports found"
```

The root `organize_gmail.py` shim will still have these, which is expected. Tests should all use the new `from organize_gmail.module import` style.

- [ ] **Step 6: Commit**

```bash
git add -A
git commit -m "$(cat <<'EOF'
chore: final verification, clean up loose ends

Co-Authored-By: Claude Opus 4.7 <noreply@anthropic.com>
EOF
)"
```

---

## Summary

After all 9 tasks, the repo will be:

```
scripts/
  organize_gmail/
    __init__.py
    __main__.py
    config.py          (~50 lines)
    matching.py        (~160 lines)
    gmail.py           (~215 lines)
    analysis.py        (~290 lines)
    operations.py      (~175 lines)
    cli.py             (~115 lines)
  organize_gmail.py    (shim — ~25 lines of re-exports)
  tests/
    test_organize_gmail.py  (imports updated)
  docs/
    ...
  requirements.txt
  ...
```

And `parse_pdf.py` lives at `../pdf-parser/parse_pdf.py` as its own project.
