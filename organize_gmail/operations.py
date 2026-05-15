"""High-level orchestration: bulk cleanup, relabel, and filter setup."""

import time

from organize_gmail.config import DEFAULT_LABEL
from organize_gmail.matching import RegexMatcher
from organize_gmail.gmail import (
    extract_sender_domain,
    extract_subject,
    get_or_create_label,
    fetch_unlabeled_messages,
    apply_label,
    load_processed_ids,
    save_processed_ids,
    _get_label_map,
    create_gmail_filter,
)


# ============ BULK CLEANUP ============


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

            label_name = matcher.match(sender_domain, subject)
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
        time.sleep(0.5)  # Rate limiting

    print(f"\nFilter setup complete: {created} created, {failed} failed")
