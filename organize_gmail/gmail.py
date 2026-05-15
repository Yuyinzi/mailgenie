"""Low-level Gmail API operations: auth, labels, messages, state, filters."""

import json
import os
import time

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

from organize_gmail.config import SCOPES, DEFAULT_LABEL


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


# ============ AUTHENTICATION ============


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
            # token.json exists but is malformed (e.g., interrupted first run)
            # Delete it and fall through to OAuth flow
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


# ============ LABEL MANAGEMENT ============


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

    new_messages = [m for m in messages if m["id"] not in processed_ids]

    return new_messages, next_page_token


def apply_label(service, msg_id, label_id):
    """Add a label to a specific message."""
    service.users().messages().modify(
        userId="me", id=msg_id, body={"addLabelIds": [label_id]}
    ).execute()


# ============ STATE MANAGEMENT ============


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


# ============ BULK CLEANUP ============


def _get_label_map(service):
    """Build name->id and id->name mappings for all Gmail labels."""
    results = service.users().labels().list(userId="me").execute()
    labels = results.get("labels", [])
    return {l["name"]: l["id"] for l in labels}, {l["id"]: l["name"] for l in labels}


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
