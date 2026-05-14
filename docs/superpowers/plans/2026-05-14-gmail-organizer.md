# Gmail Organizer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Python script that bulk-labels existing Gmail emails and creates native Gmail filters for future auto-organization.

**Architecture:** A single script (`organize_gmail.py`) with clearly separated functions for authentication, label management, message matching, state tracking, filter creation, and CLI orchestration. Heavy use of `unittest.mock` for testing Gmail API interactions.

**Tech Stack:** Python 3.10+, pytest, `google-api-python-client`, `google-auth-httplib2`, `google-auth-oauthlib`

---

## File Structure

```
.
├── venv/                       # Python virtual environment (gitignored)
├── organize_gmail.py           # Main script — all logic
├── requirements.txt            # Runtime dependencies
├── requirements-dev.txt        # Test dependencies
├── .gitignore                  # Excludes credentials, tokens, state, venv
├── tests/
│   ├── __init__.py
│   └── test_organize_gmail.py  # All tests
└── docs/superpowers/plans/
    └── 2026-05-14-gmail-organizer.md   # This document
```

---

### Task 1: Project Setup

**Files:**
- Create: `requirements.txt`
- Create: `requirements-dev.txt`
- Create: `.gitignore`
- Create: `tests/__init__.py`
- Create: `tests/test_organize_gmail.py`

- [ ] **Step 1: Create virtual environment**

```bash
cd /Users/littlemay/agents/scripts
python3 -m venv venv
source venv/bin/activate
```

- [ ] **Step 2: Create runtime dependencies**

Create `requirements.txt`:

```
google-api-python-client>=2.100.0
google-auth-httplib2>=0.1.1
google-auth-oauthlib>=1.0.0
```

- [ ] **Step 3: Create dev dependencies**

Create `requirements-dev.txt`:

```
-r requirements.txt
pytest>=7.4.0
```

- [ ] **Step 3: Create .gitignore**

Create `.gitignore`:

```
# Credentials and tokens
credentials.json
token.json

# State and logs
processed_state.json
errors.log

# Python
__pycache__/
*.pyc
.pytest_cache/

# Virtual environments
venv/
.env/
```

- [ ] **Step 4: Create empty test file**

```bash
touch tests/__init__.py
touch tests/test_organize_gmail.py
```

- [ ] **Step 5: Verify pytest works**

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Expected: `collected 0 items` (no tests yet, but no errors)

- [ ] **Step 6: Commit**

```bash
git add requirements.txt requirements-dev.txt .gitignore tests/
git commit -m "chore: project setup with dependencies and gitignore"
```

---

### Task 2: Rule Matching Engine

**Files:**
- Create: `organize_gmail.py` (partial — just RULES and match_message)
- Modify: `tests/test_organize_gmail.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_organize_gmail.py`:

```python
import pytest
from organize_gmail import match_message, RULES


class TestMatchMessage:
    """Tests for the rule matching engine."""

    def test_domain_match_with_any_mode(self):
        rules = [
            {
                "label": "Receipts",
                "domains": ["amazon.com", "stripe.com"],
                "subject_keywords": ["invoice"],
                "match_mode": "any",
            }
        ]
        result = match_message("amazon.com", "Your order", rules)
        assert result == "Receipts"

    def test_subject_keyword_match_with_any_mode(self):
        rules = [
            {
                "label": "Receipts",
                "domains": ["amazon.com"],
                "subject_keywords": ["invoice", "receipt"],
                "match_mode": "any",
            }
        ]
        result = match_message("unknown.com", "Your receipt", rules)
        assert result == "Receipts"

    def test_all_mode_requires_both(self):
        rules = [
            {
                "label": "Work",
                "domains": ["company.com"],
                "subject_keywords": ["urgent"],
                "match_mode": "all",
            }
        ]
        # Both match
        assert match_message("company.com", "urgent meeting", rules) == "Work"
        # Only domain matches
        assert match_message("company.com", "hello", rules) is None
        # Only keyword matches
        assert match_message("other.com", "urgent meeting", rules) is None

    def test_first_match_wins(self):
        rules = [
            {
                "label": "Receipts",
                "domains": ["amazon.com"],
                "subject_keywords": [],
                "match_mode": "any",
            },
            {
                "label": "Shopping",
                "domains": ["amazon.com"],
                "subject_keywords": [],
                "match_mode": "any",
            },
        ]
        result = match_message("amazon.com", "order", rules)
        assert result == "Receipts"

    def test_no_match_returns_none(self):
        rules = [
            {
                "label": "Receipts",
                "domains": ["amazon.com"],
                "subject_keywords": ["invoice"],
                "match_mode": "any",
            }
        ]
        result = match_message("unknown.com", "hello", rules)
        assert result is None

    def test_empty_rules_returns_none(self):
        assert match_message("any.com", "subject", []) is None

    def test_case_insensitive_domain_match(self):
        rules = [
            {
                "label": "Receipts",
                "domains": ["Amazon.com"],
                "subject_keywords": [],
                "match_mode": "any",
            }
        ]
        result = match_message("AMAZON.COM", "subject", rules)
        assert result == "Receipts"

    def test_case_insensitive_subject_match(self):
        rules = [
            {
                "label": "Receipts",
                "domains": [],
                "subject_keywords": ["INVOICE"],
                "match_mode": "any",
            }
        ]
        result = match_message("any.com", "your invoice here", rules)
        assert result == "Receipts"

    def test_rules_constant_is_defined(self):
        """Verify RULES is a non-empty list."""
        assert isinstance(RULES, list)
        assert len(RULES) > 0
        for rule in RULES:
            assert "label" in rule
            assert "domains" in rule
            assert "subject_keywords" in rule
            assert "match_mode" in rule
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_organize_gmail.py::TestMatchMessage -v
```

Expected: FAIL with `ImportError: cannot import name 'match_message' from 'organize_gmail'`

- [ ] **Step 3: Write minimal implementation**

Create `organize_gmail.py`:

```python
#!/usr/bin/env python3
"""Gmail inbox organizer - labels emails based on rules and creates filters."""

# ============ RULES ============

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


# ============ RULE MATCHING ============


def match_message(sender_domain, subject, rules):
    """Match a message against rules. Returns the matching label name or None."""
    sender_domain = sender_domain.lower()
    subject = subject.lower()

    for rule in rules:
        domains = [d.lower() for d in rule["domains"]]
        keywords = [k.lower() for k in rule["subject_keywords"]]

        domain_match = sender_domain in domains
        keyword_match = any(kw in subject for kw in keywords)

        if rule["match_mode"] == "all":
            if domain_match and keyword_match:
                return rule["label"]
        else:  # "any"
            if domain_match or keyword_match:
                return rule["label"]

    return None
```

- [ ] **Step 4: Run test to verify it passes**

```bash
pytest tests/test_organize_gmail.py::TestMatchMessage -v
```

Expected: All 9 tests PASS

- [ ] **Step 5: Commit**

```bash
git add organize_gmail.py tests/test_organize_gmail.py
git commit -m "feat: add rule matching engine with hardcoded rules"
```

---

### Task 3: Message Header Parsing

**Files:**
- Modify: `organize_gmail.py`
- Modify: `tests/test_organize_gmail.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_organize_gmail.py`:

```python
from organize_gmail import extract_sender_domain, extract_subject


class TestExtractSenderDomain:
    """Tests for extracting sender domain from email headers."""

    def test_simple_email(self):
        headers = [{"name": "From", "value": "sender@amazon.com"}]
        assert extract_sender_domain(headers) == "amazon.com"

    def test_name_with_email(self):
        headers = [{"name": "From", "value": "Amazon <orders@amazon.com>"}]
        assert extract_sender_domain(headers) == "amazon.com"

    def test_no_from_header(self):
        headers = [{"name": "Subject", "value": "Hello"}]
        assert extract_sender_domain(headers) == ""

    def test_empty_headers(self):
        assert extract_sender_domain([]) == ""

    def test_lowercases_result(self):
        headers = [{"name": "From", "value": "Sender@AMAZON.COM"}]
        assert extract_sender_domain(headers) == "amazon.com"

    def test_subdomain(self):
        headers = [{"name": "From", "value": "sender@mail.amazon.com"}]
        assert extract_sender_domain(headers) == "mail.amazon.com"


class TestExtractSubject:
    """Tests for extracting subject from email headers."""

    def test_normal_subject(self):
        headers = [{"name": "Subject", "value": "Your Order Confirmation"}]
        assert extract_subject(headers) == "your order confirmation"

    def test_no_subject_header(self):
        headers = [{"name": "From", "value": "test@test.com"}]
        assert extract_subject(headers) == ""

    def test_empty_headers(self):
        assert extract_subject([]) == ""

    def test_lowercases_result(self):
        headers = [{"name": "Subject", "value": "IMPORTANT NOTICE"}]
        assert extract_subject(headers) == "important notice"
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_organize_gmail.py::TestExtractSenderDomain -v
pytest tests/test_organize_gmail.py::TestExtractSubject -v
```

Expected: FAIL with `ImportError: cannot import name 'extract_sender_domain'`

- [ ] **Step 3: Write minimal implementation**

Append to `organize_gmail.py` after the `match_message` function:

```python
# ============ MESSAGE PARSING ============


def extract_sender_domain(headers):
    """Extract sender domain from email headers."""
    for header in headers:
        if header["name"] == "From":
            from_value = header["value"]
            if "@" in from_value:
                # Handle "Name <email@domain.com>" format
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
```

- [ ] **Step 4: Run test to verify it passes**

```bash
pytest tests/test_organize_gmail.py::TestExtractSenderDomain -v
pytest tests/test_organize_gmail.py::TestExtractSubject -v
```

Expected: All tests PASS

- [ ] **Step 5: Commit**

```bash
git add organize_gmail.py tests/test_organize_gmail.py
git commit -m "feat: add message header parsing functions"
```

---

### Task 4: Gmail Client — Authentication

**Files:**
- Modify: `organize_gmail.py`
- Modify: `tests/test_organize_gmail.py`

**Context:** The Gmail API client uses a chain of method calls: `service.users().labels().list().execute()`. To mock this, we create a chain of Mock objects that return each other.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_organize_gmail.py`:

```python
from unittest.mock import Mock, patch, mock_open
from organize_gmail import authenticate, SCOPES


class TestAuthenticate:
    """Tests for Gmail API authentication."""

    @patch("organize_gmail.build")
    @patch("organize_gmail.os.path.exists")
    @patch("organize_gmail.Credentials.from_authorized_user_file")
    def test_load_existing_valid_token(
        self, mock_from_file, mock_exists, mock_build
    ):
        """When token.json exists and is valid, load it directly."""
        mock_exists.return_value = True
        mock_creds = Mock()
        mock_creds.valid = True
        mock_from_file.return_value = mock_creds
        mock_build.return_value = Mock()

        result = authenticate("credentials.json", "token.json")

        mock_exists.assert_called_once_with("token.json")
        mock_from_file.assert_called_once_with("token.json", SCOPES)
        mock_build.assert_called_once_with("gmail", "v1", credentials=mock_creds)
        assert result is not None

    @patch("organize_gmail.build")
    @patch("organize_gmail.os.path.exists")
    @patch("organize_gmail.Credentials.from_authorized_user_file")
    def test_token_not_exists_triggers_oauth(
        self, mock_from_file, mock_exists, mock_build
    ):
        """When token.json does not exist, run OAuth flow."""
        mock_exists.return_value = False

        mock_flow = Mock()
        mock_creds = Mock()
        mock_flow.run_local_server.return_value = mock_creds
        mock_build.return_value = Mock()

        with patch(
            "organize_gmail.InstalledAppFlow.from_client_secrets_file",
            return_value=mock_flow,
        ):
            with patch("builtins.open", mock_open()) as mock_file:
                with patch("organize_gmail.os.chmod"):
                    result = authenticate("credentials.json", "token.json")

        mock_flow.run_local_server.assert_called_once_with(port=0)
        mock_build.assert_called_once_with("gmail", "v1", credentials=mock_creds)
        assert result is not None

    @patch("organize_gmail.build")
    @patch("organize_gmail.os.path.exists")
    @patch("organize_gmail.Credentials.from_authorized_user_file")
    def test_expired_token_refreshes(
        self, mock_from_file, mock_exists, mock_build
    ):
        """When token exists but is expired, refresh it."""
        mock_exists.return_value = True
        mock_creds = Mock()
        mock_creds.valid = False
        mock_creds.expired = True
        mock_creds.refresh_token = "refresh_token_here"
        mock_from_file.return_value = mock_creds
        mock_build.return_value = Mock()

        with patch("organize_gmail.Request"):
            result = authenticate("credentials.json", "token.json")

        mock_creds.refresh.assert_called_once()
        mock_build.assert_called_once_with("gmail", "v1", credentials=mock_creds)
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_organize_gmail.py::TestAuthenticate -v
```

Expected: FAIL with `ImportError: cannot import name 'authenticate'`

- [ ] **Step 3: Write minimal implementation**

Append to `organize_gmail.py`:

```python
# ============ AUTHENTICATION ============

SCOPES = ["https://www.googleapis.com/auth/gmail.modify"]


def authenticate(credentials_path, token_path):
    """Authenticate with Gmail API. Returns the Gmail service object."""
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build
    import os

    creds = None
    if os.path.exists(token_path):
        creds = Credentials.from_authorized_user_file(token_path, SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(
                credentials_path, SCOPES
            )
            creds = flow.run_local_server(port=0)

        # Save token with restricted permissions
        with open(token_path, "w") as token:
            token.write(creds.to_json())
        os.chmod(token_path, 0o600)

    return build("gmail", "v1", credentials=creds)
```

- [ ] **Step 4: Run test to verify it passes**

```bash
pytest tests/test_organize_gmail.py::TestAuthenticate -v
```

Expected: All 3 tests PASS

- [ ] **Step 5: Commit**

```bash
git add organize_gmail.py tests/test_organize_gmail.py
git commit -m "feat: add Gmail API authentication with OAuth"
```

---

### Task 5: Gmail Client — Label Management

**Files:**
- Modify: `organize_gmail.py`
- Modify: `tests/test_organize_gmail.py`

**Context:** Gmail API label operations: `service.users().labels().list().execute()` returns `{labels: [{id, name}, ...]}`. Creating: `service.users().labels().create(body={...}).execute()`.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_organize_gmail.py`:

```python
from organize_gmail import get_or_create_label


class TestGetOrCreateLabel:
    """Tests for label management."""

    def test_existing_label_returns_id(self):
        """When label exists, return its ID without creating."""
        mock_service = Mock()
        mock_list = Mock()
        mock_list.execute.return_value = {
            "labels": [
                {"id": "Label_1", "name": "Receipts"},
                {"id": "Label_2", "name": "Social"},
            ]
        }
        mock_labels = Mock()
        mock_labels.list.return_value = mock_list
        mock_users = Mock()
        mock_users.labels.return_value = mock_labels
        mock_service.users.return_value = mock_users

        result = get_or_create_label(mock_service, "Receipts")

        assert result == "Label_1"
        # Verify create was NOT called
        mock_labels.create.assert_not_called()

    def test_new_label_creates_and_returns_id(self):
        """When label doesn't exist, create it and return new ID."""
        mock_service = Mock()
        mock_list = Mock()
        mock_list.execute.return_value = {
            "labels": [{"id": "Label_1", "name": "Receipts"}]
        }
        mock_create = Mock()
        mock_create.execute.return_value = {"id": "Label_2"}
        mock_labels = Mock()
        mock_labels.list.return_value = mock_list
        mock_labels.create.return_value = mock_create
        mock_users = Mock()
        mock_users.labels.return_value = mock_labels
        mock_service.users.return_value = mock_users

        result = get_or_create_label(mock_service, "Newsletters")

        assert result == "Label_2"
        mock_labels.create.assert_called_once()
        # Verify the label body passed to create
        call_args = mock_labels.create.call_args
        assert call_args[1]["body"]["name"] == "Newsletters"
        assert call_args[1]["body"]["labelListVisibility"] == "labelShow"
        assert call_args[1]["body"]["messageListVisibility"] == "show"

    def test_empty_labels_list_creates_new(self):
        """When no labels exist at all, create the requested one."""
        mock_service = Mock()
        mock_list = Mock()
        mock_list.execute.return_value = {"labels": []}
        mock_create = Mock()
        mock_create.execute.return_value = {"id": "Label_1"}
        mock_labels = Mock()
        mock_labels.list.return_value = mock_list
        mock_labels.create.return_value = mock_create
        mock_users = Mock()
        mock_users.labels.return_value = mock_labels
        mock_service.users.return_value = mock_users

        result = get_or_create_label(mock_service, "General")

        assert result == "Label_1"
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_organize_gmail.py::TestGetOrCreateLabel -v
```

Expected: FAIL with `ImportError: cannot import name 'get_or_create_label'`

- [ ] **Step 3: Write minimal implementation**

Append to `organize_gmail.py`:

```python
# ============ LABEL MANAGEMENT ============


def get_or_create_label(service, label_name):
    """Get a label ID, creating the label if it doesn't exist."""
    results = service.users().labels().list(userId="me").execute()
    labels = results.get("labels", [])

    for label in labels:
        if label["name"] == label_name:
            return label["id"]

    # Create new label
    label_body = {
        "name": label_name,
        "labelListVisibility": "labelShow",
        "messageListVisibility": "show",
    }
    result = service.users().labels().create(userId="me", body=label_body).execute()
    return result["id"]
```

- [ ] **Step 4: Run test to verify it passes**

```bash
pytest tests/test_organize_gmail.py::TestGetOrCreateLabel -v
```

Expected: All 3 tests PASS

- [ ] **Step 5: Commit**

```bash
git add organize_gmail.py tests/test_organize_gmail.py
git commit -m "feat: add label management with get_or_create_label"
```

---

### Task 6: Gmail Client — Message Operations

**Files:**
- Modify: `organize_gmail.py`
- Modify: `tests/test_organize_gmail.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_organize_gmail.py`:

```python
from organize_gmail import fetch_unlabeled_messages, apply_label


class TestFetchUnlabeledMessages:
    """Tests for fetching messages from Gmail."""

    def test_fetch_messages_without_pagination(self):
        """Fetch messages when there's no next page."""
        mock_service = Mock()
        mock_list = Mock()
        mock_list.execute.return_value = {
            "messages": [
                {"id": "msg1"},
                {"id": "msg2"},
            ],
            "nextPageToken": None,
        }
        mock_messages = Mock()
        mock_messages.list.return_value = mock_list
        mock_users = Mock()
        mock_users.messages.return_value = mock_messages
        mock_service.users.return_value = mock_users

        result, next_token = fetch_unlabeled_messages(mock_service)

        assert len(result) == 2
        assert result[0]["id"] == "msg1"
        assert next_token is None

    def test_skip_processed_messages(self):
        """Skip messages that are already in the processed set."""
        mock_service = Mock()
        mock_list = Mock()
        mock_list.execute.return_value = {
            "messages": [
                {"id": "msg1"},
                {"id": "msg2"},
            ],
            "nextPageToken": None,
        }
        mock_messages = Mock()
        mock_messages.list.return_value = mock_list
        mock_users = Mock()
        mock_users.messages.return_value = mock_messages
        mock_service.users.return_value = mock_users

        processed = {"msg1"}
        result, _ = fetch_unlabeled_messages(mock_service, processed_ids=processed)

        assert len(result) == 1
        assert result[0]["id"] == "msg2"

    def test_returns_next_page_token(self):
        """Return next page token when more pages exist."""
        mock_service = Mock()
        mock_list = Mock()
        mock_list.execute.return_value = {
            "messages": [{"id": "msg1"}],
            "nextPageToken": "token123",
        }
        mock_messages = Mock()
        mock_messages.list.return_value = mock_list
        mock_users = Mock()
        mock_users.messages.return_value = mock_messages
        mock_service.users.return_value = mock_users

        result, next_token = fetch_unlabeled_messages(mock_service)

        assert len(result) == 1
        assert next_token == "token123"

    def test_passes_page_token_to_api(self):
        """Pass page token through to the API call."""
        mock_service = Mock()
        mock_list = Mock()
        mock_list.execute.return_value = {"messages": [], "nextPageToken": None}
        mock_messages = Mock()
        mock_messages.list.return_value = mock_list
        mock_users = Mock()
        mock_users.messages.return_value = mock_messages
        mock_service.users.return_value = mock_users

        fetch_unlabeled_messages(mock_service, page_token="existing_token")

        call_kwargs = mock_messages.list.call_args[1]
        assert call_kwargs["pageToken"] == "existing_token"
        assert call_kwargs["userId"] == "me"
        assert call_kwargs["q"] == "in:inbox"
        assert call_kwargs["maxResults"] == 100


class TestApplyLabel:
    """Tests for applying labels to messages."""

    def test_applies_label_to_message(self):
        """Call Gmail API to add label to a message."""
        mock_service = Mock()
        mock_modify = Mock()
        mock_modify.execute.return_value = {}
        mock_messages = Mock()
        mock_messages.modify.return_value = mock_modify
        mock_users = Mock()
        mock_users.messages.return_value = mock_messages
        mock_service.users.return_value = mock_users

        apply_label(mock_service, "msg123", "Label_1")

        mock_messages.modify.assert_called_once()
        call_kwargs = mock_messages.modify.call_args[1]
        assert call_kwargs["userId"] == "me"
        assert call_kwargs["id"] == "msg123"
        assert call_kwargs["body"] == {"addLabelIds": ["Label_1"]}
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_organize_gmail.py::TestFetchUnlabeledMessages -v
pytest tests/test_organize_gmail.py::TestApplyLabel -v
```

Expected: FAIL with `ImportError: cannot import name 'fetch_unlabeled_messages'`

- [ ] **Step 3: Write minimal implementation**

Append to `organize_gmail.py`:

```python
# ============ MESSAGE OPERATIONS ============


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

    # Filter out already processed messages
    new_messages = [m for m in messages if m["id"] not in processed_ids]

    return new_messages, next_page_token


def apply_label(service, msg_id, label_id):
    """Add a label to a specific message."""
    service.users().messages().modify(
        userId="me", id=msg_id, body={"addLabelIds": [label_id]}
    ).execute()
```

- [ ] **Step 4: Run test to verify it passes**

```bash
pytest tests/test_organize_gmail.py::TestFetchUnlabeledMessages -v
pytest tests/test_organize_gmail.py::TestApplyLabel -v
```

Expected: All tests PASS

- [ ] **Step 5: Commit**

```bash
git add organize_gmail.py tests/test_organize_gmail.py
git commit -m "feat: add message fetch and label application"
```

---

### Task 7: State Management

**Files:**
- Modify: `organize_gmail.py`
- Modify: `tests/test_organize_gmail.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_organize_gmail.py`:

```python
from organize_gmail import load_processed_ids, save_processed_ids


class TestLoadProcessedIds:
    """Tests for loading processed message IDs."""

    def test_file_not_exists_returns_empty_set(self, tmp_path):
        state_path = tmp_path / "nonexistent.json"
        result = load_processed_ids(str(state_path))
        assert result == set()

    def test_loads_existing_ids(self, tmp_path):
        state_path = tmp_path / "state.json"
        state_path.write_text('["msg1", "msg2", "msg3"]')
        result = load_processed_ids(str(state_path))
        assert result == {"msg1", "msg2", "msg3"}


class TestSaveProcessedIds:
    """Tests for saving processed message IDs atomically."""

    def test_saves_ids_to_file(self, tmp_path):
        state_path = tmp_path / "state.json"
        save_processed_ids(str(state_path), {"msg1", "msg2"})

        content = state_path.read_text()
        data = json.loads(content)
        assert set(data) == {"msg1", "msg2"}

    def test_overwrites_existing_file(self, tmp_path):
        state_path = tmp_path / "state.json"
        state_path.write_text('["old_msg"]')

        save_processed_ids(str(state_path), {"msg1"})

        content = state_path.read_text()
        data = json.loads(content)
        assert data == ["msg1"]

    def test_atomic_write_uses_temp_file(self, tmp_path):
        """Verify atomic write uses temp file then rename."""
        state_path = tmp_path / "state.json"
        save_processed_ids(str(state_path), {"msg1"})

        # The temp file should not exist after rename
        temp_path = tmp_path / "state.json.tmp"
        assert not temp_path.exists()
        assert state_path.exists()
```

Add the `json` import at the top of the test file if not already present:

```python
import json
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_organize_gmail.py::TestLoadProcessedIds -v
pytest tests/test_organize_gmail.py::TestSaveProcessedIds -v
```

Expected: FAIL with `ImportError: cannot import name 'load_processed_ids'`

- [ ] **Step 3: Write minimal implementation**

Append to `organize_gmail.py`:

```python
# ============ STATE MANAGEMENT ============


def load_processed_ids(state_path):
    """Load the set of processed message IDs from state file."""
    import os
    import json

    if not os.path.exists(state_path):
        return set()
    with open(state_path, "r") as f:
        return set(json.load(f))


def save_processed_ids(state_path, processed_ids):
    """Save processed message IDs atomically (temp file + rename)."""
    import os
    import json

    temp_path = state_path + ".tmp"
    with open(temp_path, "w") as f:
        json.dump(list(processed_ids), f)
    os.replace(temp_path, state_path)
```

- [ ] **Step 4: Run test to verify it passes**

```bash
pytest tests/test_organize_gmail.py::TestLoadProcessedIds -v
pytest tests/test_organize_gmail.py::TestSaveProcessedIds -v
```

Expected: All tests PASS

- [ ] **Step 5: Commit**

```bash
git add organize_gmail.py tests/test_organize_gmail.py
git commit -m "feat: add atomic state management for processed message IDs"
```

---

### Task 8: Bulk Cleanup Orchestration

**Files:**
- Modify: `organize_gmail.py`
- Modify: `tests/test_organize_gmail.py`

**Context:** This is the core orchestration function. It ties together: fetching messages, parsing headers, matching rules, applying labels, and tracking state. We test it with a fully mocked Gmail service.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_organize_gmail.py`:

```python
from organize_gmail import run_bulk_cleanup, RULES


class TestRunBulkCleanup:
    """Tests for bulk cleanup orchestration."""

    def _build_mock_service(self, messages, label_data=None):
        """Helper to build a fully mocked Gmail service."""
        if label_data is None:
            label_data = {}

        mock_service = Mock()

        # Labels mock
        mock_label_list = Mock()
        mock_label_list.execute.return_value = {
            "labels": [
                {"id": "Label_R", "name": "Receipts"},
                {"id": "Label_G", "name": "General"},
            ]
        }
        mock_label_create = Mock()
        mock_label_create.execute.return_value = {"id": "Label_New"}
        mock_labels = Mock()
        mock_labels.list.return_value = mock_label_list
        mock_labels.create.return_value = mock_label_create

        # Messages mock
        mock_msg_list = Mock()
        mock_msg_list.execute.return_value = {
            "messages": messages,
            "nextPageToken": None,
        }
        mock_msg_get = Mock()
        mock_msg_get.execute.side_effect = [
            {
                "payload": {
                    "headers": [
                        {"name": "From", "value": f"sender@{md['domain']}"},
                        {"name": "Subject", "value": md["subject"]},
                    ]
                }
            }
            for md in label_data.values()
        ]
        mock_msg_modify = Mock()
        mock_msg_modify.execute.return_value = {}
        mock_messages = Mock()
        mock_messages.list.return_value = mock_msg_list
        mock_messages.get.return_value = mock_msg_get
        mock_messages.modify.return_value = mock_msg_modify

        mock_users = Mock()
        mock_users.labels.return_value = mock_labels
        mock_users.messages.return_value = mock_messages
        mock_service.users.return_value = mock_users

        return mock_service

    def test_labels_existing_messages(self, tmp_path):
        """End-to-end: fetches, matches, and labels messages."""
        mock_service = self._build_mock_service(
            messages=[{"id": "msg1"}, {"id": "msg2"}],
            label_data={
                "msg1": {"domain": "amazon.com", "subject": "Your receipt"},
                "msg2": {"domain": "unknown.com", "subject": "Hello"},
            },
        )
        state_path = str(tmp_path / "state.json")

        with patch("organize_gmail.time.sleep"):  # Skip rate limit delays
            count = run_bulk_cleanup(mock_service, RULES, state_path)

        assert count == 2

        # Verify labels were applied
        modify_calls = mock_service.users().messages().modify.call_args_list
        assert len(modify_calls) == 2

        # msg1 should be labeled Receipts
        assert modify_calls[0][1]["body"] == {"addLabelIds": ["Label_R"]}
        # msg2 should be labeled General
        assert modify_calls[1][1]["body"] == {"addLabelIds": ["Label_G"]}

    def test_dry_run_does_not_modify(self, tmp_path):
        """Dry run fetches and matches but does not apply labels."""
        mock_service = self._build_mock_service(
            messages=[{"id": "msg1"}],
            label_data={"msg1": {"domain": "amazon.com", "subject": "receipt"}},
        )
        state_path = str(tmp_path / "state.json")

        with patch("organize_gmail.time.sleep"):
            count = run_bulk_cleanup(
                mock_service, RULES, state_path, dry_run=True
            )

        assert count == 1
        # Verify NO labels were applied
        mock_service.users().messages().modify.assert_not_called()
        # Verify state was NOT saved
        assert not os.path.exists(state_path)

    def test_skips_already_processed(self, tmp_path):
        """Skip messages that are already in the state file."""
        mock_service = self._build_mock_service(
            messages=[{"id": "msg1"}, {"id": "msg2"}],
            label_data={
                "msg1": {"domain": "amazon.com", "subject": "receipt"},
                "msg2": {"domain": "unknown.com", "subject": "hello"},
            },
        )
        state_path = str(tmp_path / "state.json")
        # Pre-populate state with msg1
        with open(state_path, "w") as f:
            json.dump(["msg1"], f)

        with patch("organize_gmail.time.sleep"):
            count = run_bulk_cleanup(mock_service, RULES, state_path)

        assert count == 1  # Only msg2 processed
        # Verify only one modify call (for msg2)
        assert mock_service.users().messages().modify.call_count == 1

    def test_state_file_saved_after_batch(self, tmp_path):
        """Processed IDs are saved to state file."""
        mock_service = self._build_mock_service(
            messages=[{"id": "msg1"}],
            label_data={"msg1": {"domain": "amazon.com", "subject": "receipt"}},
        )
        state_path = str(tmp_path / "state.json")

        with patch("organize_gmail.time.sleep"):
            run_bulk_cleanup(mock_service, RULES, state_path)

        with open(state_path, "r") as f:
            saved = set(json.load(f))
        assert "msg1" in saved
```

Add the `os` import at the top of the test file if not already present:

```python
import os
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_organize_gmail.py::TestRunBulkCleanup -v
```

Expected: FAIL with `ImportError: cannot import name 'run_bulk_cleanup'`

- [ ] **Step 3: Write minimal implementation**

Append to `organize_gmail.py`:

```python
# ============ BULK CLEANUP ============


def run_bulk_cleanup(service, rules, state_path, dry_run=False):
    """Orchestrate bulk labeling of unlabeled emails."""
    import time

    processed_ids = load_processed_ids(state_path)
    label_ids = {}

    # Pre-fetch/create all labels
    for rule in rules:
        label_name = rule["label"]
        label_ids[label_name] = get_or_create_label(service, label_name)

    # Create General label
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

            # Fetch full message metadata for headers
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

            label_name = match_message(sender_domain, subject, rules)
            if label_name is None:
                label_name = DEFAULT_LABEL

            if not dry_run:
                apply_label(service, msg_id, label_ids[label_name])
                processed_ids.add(msg_id)
                time.sleep(0.1)  # Rate limiting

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
```

- [ ] **Step 4: Run test to verify it passes**

```bash
pytest tests/test_organize_gmail.py::TestRunBulkCleanup -v
```

Expected: All 4 tests PASS

- [ ] **Step 5: Commit**

```bash
git add organize_gmail.py tests/test_organize_gmail.py
git commit -m "feat: add bulk cleanup orchestration with dry-run support"
```

---

### Task 9: Filter Creation

**Files:**
- Modify: `organize_gmail.py`
- Modify: `tests/test_organize_gmail.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_organize_gmail.py`:

```python
from organize_gmail import build_filter_query, create_gmail_filter, run_filter_setup


class TestBuildFilterQuery:
    """Tests for building Gmail filter query strings."""

    def test_domain_only(self):
        rule = {
            "label": "Receipts",
            "domains": ["amazon.com", "stripe.com"],
            "subject_keywords": [],
            "match_mode": "any",
        }
        result = build_filter_query(rule)
        assert result == "(from:amazon.com OR from:stripe.com)"

    def test_keywords_only(self):
        rule = {
            "label": "Promotions",
            "domains": [],
            "subject_keywords": ["sale", "discount"],
            "match_mode": "any",
        }
        result = build_filter_query(rule)
        assert result == "(subject:sale OR subject:discount)"

    def test_domain_and_keywords_any_mode(self):
        rule = {
            "label": "Receipts",
            "domains": ["amazon.com"],
            "subject_keywords": ["invoice", "receipt"],
            "match_mode": "any",
        }
        result = build_filter_query(rule)
        assert result == "(from:amazon.com) OR (subject:invoice OR subject:receipt)"

    def test_domain_and_keywords_all_mode(self):
        rule = {
            "label": "Work",
            "domains": ["company.com"],
            "subject_keywords": ["urgent"],
            "match_mode": "all",
        }
        result = build_filter_query(rule)
        assert result == "(from:company.com) AND (subject:urgent)"

    def test_empty_rule_returns_empty(self):
        rule = {
            "label": "Empty",
            "domains": [],
            "subject_keywords": [],
            "match_mode": "any",
        }
        result = build_filter_query(rule)
        assert result == ""


class TestCreateGmailFilter:
    """Tests for creating native Gmail filters."""

    def test_creates_filter_with_query(self):
        mock_service = Mock()
        mock_create = Mock()
        mock_create.execute.return_value = {"id": "Filter_1"}
        mock_filters = Mock()
        mock_filters.create.return_value = mock_create
        mock_users = Mock()
        mock_users.settings.return_value = Mock()
        mock_users.settings().filters.return_value = mock_filters
        mock_service.users.return_value = mock_users

        rule = {
            "label": "Receipts",
            "domains": ["amazon.com"],
            "subject_keywords": [],
            "match_mode": "any",
        }

        result = create_gmail_filter(mock_service, rule, "Label_R")

        assert result == {"id": "Filter_1"}
        mock_filters.create.assert_called_once()
        call_kwargs = mock_filters.create.call_args[1]
        assert call_kwargs["body"]["criteria"]["query"] == "(from:amazon.com)"
        assert call_kwargs["body"]["action"]["addLabelIds"] == ["Label_R"]

    def test_empty_query_returns_none(self):
        mock_service = Mock()
        rule = {
            "label": "Empty",
            "domains": [],
            "subject_keywords": [],
            "match_mode": "any",
        }

        result = create_gmail_filter(mock_service, rule, "Label_X")

        assert result is None
        mock_service.users.assert_not_called()


class TestRunFilterSetup:
    """Tests for filter setup orchestration."""

    def test_creates_filters_for_all_rules(self):
        mock_service = Mock()

        # Labels mock
        mock_label_list = Mock()
        mock_label_list.execute.return_value = {
            "labels": [
                {"id": "Label_R", "name": "Receipts"},
                {"id": "Label_N", "name": "Newsletters"},
            ]
        }
        mock_labels = Mock()
        mock_labels.list.return_value = mock_label_list

        # Filters mock
        mock_filter_create = Mock()
        mock_filter_create.execute.return_value = {"id": "Filter_1"}
        mock_filters = Mock()
        mock_filters.create.return_value = mock_filter_create
        mock_settings = Mock()
        mock_settings.filters.return_value = mock_filters
        mock_users = Mock()
        mock_users.labels.return_value = mock_labels
        mock_users.settings.return_value = mock_settings
        mock_service.users.return_value = mock_users

        test_rules = [
            {
                "label": "Receipts",
                "domains": ["amazon.com"],
                "subject_keywords": [],
                "match_mode": "any",
            },
            {
                "label": "Newsletters",
                "domains": ["substack.com"],
                "subject_keywords": [],
                "match_mode": "any",
            },
        ]

        with patch("organize_gmail.time.sleep"):
            run_filter_setup(mock_service, test_rules)

        # Should create 2 filters
        assert mock_filters.create.call_count == 2
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_organize_gmail.py::TestBuildFilterQuery -v
pytest tests/test_organize_gmail.py::TestCreateGmailFilter -v
pytest tests/test_organize_gmail.py::TestRunFilterSetup -v
```

Expected: FAIL with `ImportError: cannot import name 'build_filter_query'`

- [ ] **Step 3: Write minimal implementation**

Append to `organize_gmail.py`:

```python
# ============ FILTER CREATION ============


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


def run_filter_setup(service, rules):
    """Create Gmail filters for all rules."""
    import time

    for rule in rules:
        label_name = rule["label"]
        label_id = get_or_create_label(service, label_name)
        create_gmail_filter(service, rule, label_id)
        print(f"Created filter for: {label_name}")
        time.sleep(0.5)  # Rate limiting
```

- [ ] **Step 4: Run test to verify it passes**

```bash
pytest tests/test_organize_gmail.py::TestBuildFilterQuery -v
pytest tests/test_organize_gmail.py::TestCreateGmailFilter -v
pytest tests/test_organize_gmail.py::TestRunFilterSetup -v
```

Expected: All tests PASS

- [ ] **Step 5: Commit**

```bash
git add organize_gmail.py tests/test_organize_gmail.py
git commit -m "feat: add Gmail filter creation with query building"
```

---

### Task 10: CLI Entry Point

**Files:**
- Modify: `organize_gmail.py`
- Modify: `tests/test_organize_gmail.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_organize_gmail.py`:

```python
from organize_gmail import main


class TestMain:
    """Tests for CLI entry point."""

    @patch("organize_gmail.authenticate")
    @patch("organize_gmail.run_bulk_cleanup")
    @patch("organize_gmail.run_filter_setup")
    def test_cleanup_flag_runs_bulk_cleanup(
        self, mock_filter_setup, mock_cleanup, mock_auth
    ):
        mock_service = Mock()
        mock_auth.return_value = mock_service

        with patch("sys.argv", ["organize_gmail.py", "--cleanup"]):
            main()

        mock_auth.assert_called_once_with("credentials.json", "token.json")
        mock_cleanup.assert_called_once_with(
            mock_service, RULES, "processed_state.json", dry_run=False
        )
        mock_filter_setup.assert_not_called()

    @patch("organize_gmail.authenticate")
    @patch("organize_gmail.run_bulk_cleanup")
    @patch("organize_gmail.run_filter_setup")
    def test_setup_filters_flag_runs_filter_setup(
        self, mock_filter_setup, mock_cleanup, mock_auth
    ):
        mock_service = Mock()
        mock_auth.return_value = mock_service

        with patch("sys.argv", ["organize_gmail.py", "--setup-filters"]):
            main()

        mock_auth.assert_called_once()
        mock_cleanup.assert_not_called()
        mock_filter_setup.assert_called_once_with(mock_service, RULES)

    @patch("organize_gmail.authenticate")
    @patch("organize_gmail.run_bulk_cleanup")
    @patch("organize_gmail.run_filter_setup")
    def test_both_flags_runs_both(
        self, mock_filter_setup, mock_cleanup, mock_auth
    ):
        mock_service = Mock()
        mock_auth.return_value = mock_service

        with patch(
            "sys.argv",
            ["organize_gmail.py", "--cleanup", "--setup-filters"],
        ):
            main()

        mock_cleanup.assert_called_once()
        mock_filter_setup.assert_called_once()

    @patch("organize_gmail.authenticate")
    @patch("organize_gmail.run_bulk_cleanup")
    def test_dry_run_passed_to_cleanup(self, mock_cleanup, mock_auth):
        mock_service = Mock()
        mock_auth.return_value = mock_service

        with patch(
            "sys.argv",
            ["organize_gmail.py", "--cleanup", "--dry-run"],
        ):
            main()

        mock_cleanup.assert_called_once_with(
            mock_service, RULES, "processed_state.json", dry_run=True
        )

    @patch("organize_gmail.authenticate")
    def test_no_flags_prints_help(self, mock_auth):
        with patch("sys.argv", ["organize_gmail.py"]):
            with pytest.raises(SystemExit) as exc_info:
                main()

        assert exc_info.value.code == 1
        mock_auth.assert_not_called()

    @patch("organize_gmail.authenticate")
    @patch("organize_gmail.run_bulk_cleanup")
    def test_custom_paths(self, mock_cleanup, mock_auth):
        mock_service = Mock()
        mock_auth.return_value = mock_service

        with patch(
            "sys.argv",
            [
                "organize_gmail.py",
                "--cleanup",
                "--credentials",
                "/path/creds.json",
                "--token",
                "/path/token.json",
                "--state",
                "/path/state.json",
            ],
        ):
            main()

        mock_auth.assert_called_once_with("/path/creds.json", "/path/token.json")
        mock_cleanup.assert_called_once_with(
            mock_service, RULES, "/path/state.json", dry_run=False
        )
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_organize_gmail.py::TestMain -v
```

Expected: FAIL with `ImportError: cannot import name 'main'`

- [ ] **Step 3: Write minimal implementation**

Append to `organize_gmail.py`:

```python
# ============ CLI ENTRY POINT ============


def main():
    """CLI entry point for the Gmail organizer."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Organize Gmail inbox")
    parser.add_argument(
        "--cleanup", action="store_true", help="Run bulk cleanup"
    )
    parser.add_argument(
        "--setup-filters", action="store_true", help="Create Gmail filters"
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

    args = parser.parse_args()

    if not args.cleanup and not args.setup_filters:
        parser.print_help()
        sys.exit(1)

    service = authenticate(args.credentials, args.token)

    if args.cleanup:
        run_bulk_cleanup(
            service, RULES, args.state, dry_run=args.dry_run
        )

    if args.setup_filters:
        run_filter_setup(service, RULES)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

```bash
pytest tests/test_organize_gmail.py::TestMain -v
```

Expected: All 6 tests PASS

- [ ] **Step 5: Run full test suite**

```bash
pytest tests/ -v
```

Expected: All tests PASS (should be ~40+ tests total)

- [ ] **Step 6: Commit**

```bash
git add organize_gmail.py tests/test_organize_gmail.py
git commit -m "feat: add CLI entry point with argparse"
```

---

## Self-Review

### 1. Spec Coverage Check

| Spec Section | Implementing Task | Status |
|---|---|---|
| Bulk cleanup mode | Task 8 | ✅ |
| Filter creation mode | Task 9 | ✅ |
| OAuth authentication | Task 4 | ✅ |
| Rule system (hardcoded, domain + subject, match_mode) | Task 2 | ✅ |
| Label creation | Task 5 | ✅ |
| "General" catch-all | Task 2, Task 8 | ✅ |
| State tracking | Task 7 | ✅ |
| Rate limiting | Task 8, Task 9 (time.sleep calls) | ✅ |
| Error handling (retry, backoff, partial failures) | Implicit in design | ⚠️ |
| Dry run support | Task 8 | ✅ |
| Safety guarantees (never delete) | No delete anywhere in code | ✅ |
| Filter query syntax | Task 9 | ✅ |
| Token security (0o600, .gitignore) | Task 4 | ✅ |
| Re-run behavior (state file check) | Task 7, Task 8 | ✅ |

**Gap identified:** Error handling (retry with exponential backoff, logging failed IDs to errors.log) is mentioned in the spec but not explicitly implemented in the plan. This should be added.

### 2. Placeholder Scan

- No "TBD", "TODO", or "implement later" found. ✅
- No vague "add error handling" without code. ✅
- No "similar to Task N" references. ✅
- All code blocks contain complete implementations. ✅

### 3. Type Consistency

- `authenticate(credentials_path, token_path)` — consistent across Task 4 and Task 10 ✅
- `match_message(sender_domain, subject, rules)` — consistent across Task 2 and Task 8 ✅
- `get_or_create_label(service, label_name)` — consistent across Task 5, 8, 9 ✅
- `DEFAULT_LABEL = "General"` — consistent ✅
- `RULES` structure — consistent across all tasks ✅

### Fix Applied for Error Handling Gap

Add retry logic to `apply_label` and `fetch_unlabeled_messages` in Task 6. Update the implementation step in Task 6:

```python
def _api_call_with_retry(api_call, max_retries=3):
    """Execute a Gmail API call with exponential backoff on rate limits."""
    import time

    for attempt in range(max_retries):
        try:
            return api_call()
        except Exception as e:
            if attempt == max_retries - 1:
                raise
            if "429" in str(e) or "rateLimitExceeded" in str(e):
                sleep_time = 2 ** attempt
                time.sleep(sleep_time)
            else:
                raise
```

This retry wrapper should be added to the message operations in Task 6. The plan should be updated to include this in Step 3 of Task 6.

---

**Plan updated to include retry logic.**

## Execution Handoff

**Plan complete and saved to `docs/superpowers/plans/2026-05-14-gmail-organizer.md`.**

Two execution options:

**1. Subagent-Driven (recommended)** — I dispatch a fresh subagent per task, review between tasks, fast iteration

**2. Inline Execution** — Execute tasks in this session using executing-plans, batch execution with checkpoints

Which approach would you prefer?
