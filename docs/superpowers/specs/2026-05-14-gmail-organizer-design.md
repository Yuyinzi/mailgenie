# Gmail Organizer — Design Document

**Date:** 2026-05-14
**Approach:** B — Bulk Labeling + Native Gmail Filter Creation

---

## 1. Goal

Build a reusable Python script that organizes a Gmail inbox by:

1. Performing a one-time bulk cleanup — labeling existing unlabeled emails based on hardcoded rules
2. Creating native Gmail filters so future incoming emails are auto-labeled without re-running the script

---

## 2. Architecture Overview

The script (`organize_gmail.py`) operates in two modes:

### 2.1 Bulk Cleanup Mode

- Fetches all unlabeled emails from the inbox
- Applies matching rules (sender domain + subject keywords)
- Creates Gmail labels if they don't exist
- Labels each email with its matched category
- Unmatched emails receive the "General" label
- Tracks processed message IDs in `processed_state.json` for fast re-runs

### 2.2 Filter Creation Mode

- Creates native Gmail filters for each category
- Filters auto-label all future incoming emails
- After this, new emails are organized by Gmail's servers automatically

### 2.3 Authentication

- OAuth 2.0 via `google-auth-oauthlib`
- First run opens a browser for consent
- `token.json` is saved locally for subsequent runs
- Requested scope: `gmail.modify` (read, label, delete — not full account access)
- `token.json` is protected with `0o600` file permissions and added to `.gitignore`
- `credentials.json` is obtained by creating a Google Cloud project, enabling the Gmail API, and downloading OAuth 2.0 client credentials

#### Reusing Existing Google Cloud Credentials

If you already have a Google Cloud project (e.g., from gcloud CLI), you can reuse it:

1. **Reusing the project:** Yes — enable the Gmail API in your existing project and create an OAuth client ID
2. **Reusing gcloud tokens:** No — gcloud stores credentials in `~/.config/gcloud/` but those tokens are scoped to GCP APIs only, not Gmail. OAuth tokens are API-scoped and cannot be reused across services
3. **Service accounts / ADC:** No — these only work with Google Workspace (business) accounts, not personal Gmail accounts. Personal Gmail requires OAuth 2.0 with user consent
4. **Token location:** The script stores its token at `./token.json` (beside the script). You cannot reuse tokens from other Google tools because each tool requests different OAuth scopes

---

## 3. Rule System

Rules are hardcoded as a Python list of dictionaries. Each rule defines:

| Field | Type | Description |
|-------|------|-------------|
| `label` | str | Gmail label name (e.g., "Receipts", "Newsletters") |
| `domains` | list[str] | Sender domains to match (e.g., `["amazon.com", "stripe.com"]`) |
| `subject_keywords` | list[str] | Keywords to match in subject line |
| `match_mode` | str | `"any"` (domain OR keyword) or `"all"` (both must match) |

Matching priority is top-to-bottom — the first matching rule wins.

A final catch-all assigns "General" to anything unmatched.

### Example Rules

```python
RULES = [
    {
        "label": "Receipts",
        "domains": ["amazon.com", "stripe.com", "paypal.com"],
        "subject_keywords": ["invoice", "receipt", "order confirmed", "payment"],
        "match_mode": "any"
    },
    {
        "label": "Newsletters",
        "domains": ["substack.com", "mailchimp.com"],
        "subject_keywords": ["newsletter", "weekly", "digest"],
        "match_mode": "any"
    },
    {
        "label": "Social",
        "domains": ["twitter.com", "facebook.com", "linkedin.com"],
        "subject_keywords": ["notification", "alert", "update"],
        "match_mode": "any"
    },
    {
        "label": "Promotions",
        "domains": [],
        "subject_keywords": ["sale", "discount", "offer", "deal", "promo"],
        "match_mode": "any"
    },
]
```

---

## 4. Components

| Function | Purpose |
|----------|---------|
| `authenticate()` | Handles OAuth flow, loads/saves `token.json` |
| `get_or_create_label(label_name)` | Creates a Gmail label if it doesn't exist, returns its ID |
| `fetch_unlabeled_messages()` | Fetches inbox messages that have no user labels yet |
| `match_message(msg)` | Applies `RULES` to a message, returns matching label name |
| `apply_label(msg_id, label_id)` | Adds a label to a specific message |
| `create_gmail_filter(rule, label_id)` | Creates a native Gmail filter for ongoing auto-labeling |
| `run_bulk_cleanup()` | Orchestrates the one-time bulk labeling pass |
| `run_filter_setup()` | Creates native filters for future emails |
| `main()` | CLI entry point — picks mode based on arguments |

---

## 5. Data Flow

### 5.1 Bulk Cleanup Mode

1. Script authenticates with Gmail API
2. Fetches batch of inbox messages with no user-created labels (paginated, 100 at a time)
3. For each message, extracts sender domain and subject
4. Runs through `RULES` top-to-bottom — first match wins
5. If no match → assigns "General"
6. Gets (or creates) the label ID
7. Applies the label to the message
8. Records the message ID in `processed_state.json`
9. Repeats until all unlabeled messages are handled

### 5.2 Filter Creation Mode

1. For each rule in `RULES`:
2. Builds a Gmail filter query from domains and keywords  
   (e.g., `from:(amazon.com OR stripe.com) OR subject:(invoice OR receipt)`)
3. Gets (or creates) the target label
4. Calls Gmail filters API to create a filter that auto-labels matching future emails
5. Filters are configured to only apply the label — they do NOT archive, delete, or mark as read
6. Skips if a matching filter already exists (idempotent)

### 5.3 Re-run Behavior

Re-running bulk cleanup checks `processed_state.json` first, skipping already-handled IDs. Only new unlabeled messages are processed.

---

## 6. Safety Guarantees

The script is designed to be **read-only and non-destructive**:

- **Never deletes emails** — only adds labels, never removes or deletes messages
- **Never modifies email content** — only changes labels
- **Never archives emails** — labeled emails remain in the inbox unless the user explicitly moves them
- **Scope-limited** — uses `gmail.modify` which allows read/label/delete, but the code only performs label operations
- **Dry-run support** — a `--dry-run` flag will be available to preview what would happen without making any changes

---

## 7. Error Handling & Rate Limiting

### Rate Limiting

- Gmail API allows ~250 quota units per user per second. Labeling a message costs 5 units.
- A small delay (`time.sleep(0.1)`) is added between API calls.
- On `429 Too Many Requests`, the script backs off exponentially and retries up to 3 times.

### Error Recovery

- **Network errors / timeouts:** Retry with exponential backoff
- **Authentication expired:** Prompt re-authentication if `token.json` is invalid
- **Partial failures:** Log failed message IDs to `errors.log` without stopping the batch
- **API errors:** Skip the offending message, continue with the rest

### State Safety

- `processed_state.json` is written atomically (temp file + rename) to avoid corruption on crash.
- If `processed_state.json` is corrupted, the script falls back to re-processing all emails.

### Output

- Console progress: `Processed 1,247 / 3,891 emails...`
- Summary at the end: total processed, per-label counts, errors

---

## 8. File Structure

```
.
├── venv/                       # Python virtual environment (gitignored)
├── organize_gmail.py           # Main script
├── credentials.json            # OAuth client credentials (user-provided, gitignored)
├── token.json                  # OAuth token (auto-generated, gitignored, 0o600)
├── processed_state.json        # Tracks processed message IDs (gitignored)
├── errors.log                  # Failed message IDs (gitignored)
├── requirements.txt            # Runtime dependencies
├── requirements-dev.txt        # Dev dependencies (includes requirements.txt)
├── .gitignore                  # Excludes credentials, tokens, state, venv
├── tests/
│   ├── __init__.py
│   └── test_organize_gmail.py  # All tests
└── docs/superpowers/specs/
    └── 2026-05-14-gmail-organizer-design.md   # This document
```

---

## 9. Dependencies

- `google-api-python-client`
- `google-auth-httplib2`
- `google-auth-oauthlib`
- `pytest` (dev)

All dependencies must be installed inside a Python virtual environment (`venv/`).

---

## 10. Usage

```bash
# First-time setup: authenticate
python organize_gmail.py --auth

# Run bulk cleanup
python organize_gmail.py --cleanup

# Create Gmail filters for future emails
python organize_gmail.py --setup-filters

# Full setup (cleanup + filters)
python organize_gmail.py --cleanup --setup-filters

# Re-run cleanup to catch new emails
python organize_gmail.py --cleanup
```
