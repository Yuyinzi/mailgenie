#!/usr/bin/env python3
"""Gmail inbox organizer - labels emails based on rules and creates filters."""

import json
import os
import time

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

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

SCOPES = ["https://www.googleapis.com/auth/gmail.modify"]


def authenticate(credentials_path, token_path):
    """Authenticate with Gmail API. Returns the Gmail service object."""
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


def run_bulk_cleanup(service, rules, state_path, dry_run=False):
    """Orchestrate bulk labeling of unlabeled emails."""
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
    for rule in rules:
        label_name = rule["label"]
        label_id = get_or_create_label(service, label_name)
        create_gmail_filter(service, rule, label_id)
        print(f"Created filter for: {label_name}")
        time.sleep(0.5)  # Rate limiting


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
