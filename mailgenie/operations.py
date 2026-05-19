"""High-level orchestration: bulk cleanup, relabel, and filter setup."""

import time

from mailgenie.config import DEFAULT_LABEL
from mailgenie.matching import RegexMatcher
from collections import Counter

from mailgenie.gmail import (
    extract_sender_domain,
    extract_subject,
    get_or_create_label,
    fetch_unlabeled_messages,
    apply_label,
    load_processed_ids,
    save_processed_ids,
    _get_label_map,
    create_gmail_filter,
    trash_message,
    fetch_messages_by_sender,
)
from mailgenie.analysis import fetch_all_messages


# ============ BULK CLEANUP ============


def run_relabel(service, rules, dry_run=False, matcher=None, label_filter=None):
    """Re-evaluate already-labeled emails and fix mismatched labels.

    If label_filter is given, only emails with that specific label are checked.
    Otherwise, all emails with any managed label are re-evaluated.
    """
    if matcher is None:
        matcher = RegexMatcher(rules)

    name_to_id, id_to_name = _get_label_map(service)

    managed = {rule["label"] for rule in rules}
    managed.add(DEFAULT_LABEL)
    managed_ids = {name_to_id[n] for n in managed if n in name_to_id}

    # Validate label_filter if provided
    if label_filter and label_filter not in name_to_id:
        print(f"❌ Label '{label_filter}' not found in Gmail.")
        print(f"   Available managed labels: {', '.join(sorted(managed & set(name_to_id)))}")
        return

    label_ids = {}
    for name in managed:
        label_ids[name] = get_or_create_label(service, name)

    fixed = 0
    checked = 0
    page_token = None

    # Build query: either filter by specific label or fetch all
    query = f"label:{label_filter}" if label_filter else None
    scope = f"label:{label_filter}" if label_filter else "all labels"
    print(f"🔍 Re-evaluating emails ({scope})...")

    while True:
        kwargs = {"userId": "me", "maxResults": 100, "pageToken": page_token}
        if query:
            kwargs["q"] = query
        results = service.users().messages().list(**kwargs).execute()
        messages = results.get("messages", [])
        page_token = results.get("nextPageToken")

        if not messages:
            break

        # Phase 1: fetch headers and filter to managed-label emails
        page_emails = []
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

            headers = msg.get("payload", {}).get("headers", [])
            sender_domain = extract_sender_domain(headers)
            subject = extract_subject(headers)
            page_emails.append((msg_id, sender_domain, subject, current_managed))

        if not page_emails:
            if not page_token:
                break
            continue

        # Phase 2: classify all emails (batch if supported)
        if hasattr(matcher, 'batch_match'):
            pairs = [(s, sub) for _, s, sub, _ in page_emails]
            labels = matcher.batch_match(pairs)
        else:
            labels = [matcher.match(s, sub) for _, s, sub, _ in page_emails]

        # Phase 3: fix mismatches
        for (msg_id, sender_domain, subject, current_managed), new_label in zip(page_emails, labels):
            checked += 1
            if new_label is None:
                new_label = DEFAULT_LABEL

            if new_label != current_managed[0]:
                # Don't both add and remove the same label
                new_label_id = label_ids[new_label]
                remove_ids = [name_to_id[n] for n in current_managed
                              if n in name_to_id and name_to_id[n] != new_label_id]
                if remove_ids and not dry_run:
                    try:
                        service.users().messages().modify(
                            userId="me",
                            id=msg_id,
                            body={
                                "removeLabelIds": remove_ids,
                                "addLabelIds": [new_label_id],
                            },
                        ).execute()
                        time.sleep(0.1)
                    except Exception as e:
                        print(f"  ⚠️  Skipped {msg_id}: {e}")
                        continue
                subject_display = subject[:60] if subject else "(no subject)"
                print(f"  🔄 [{subject_display}] {current_managed[0]} → {new_label}")
                fixed += 1

            if checked % 50 == 0:
                print(f"  ✅ Checked {checked} emails, fixed {fixed}")

        if not page_token:
            break

    print(f"\n🎉 Done! Checked {checked} labeled emails, fixed {fixed}.")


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

        # Phase 1: fetch headers for all messages in this page
        page_emails = []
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
            page_emails.append((msg_id, sender_domain, subject))

        # Phase 2: classify all emails (batch if supported)
        if hasattr(matcher, 'batch_match'):
            pairs = [(s, sub) for _, s, sub in page_emails]
            labels = matcher.batch_match(pairs)
        else:
            labels = [matcher.match(s, sub) for _, s, sub in page_emails]

        # Phase 3: apply labels
        for (msg_id, sender_domain, subject), label_name in zip(page_emails, labels):
            if label_name is None:
                label_name = DEFAULT_LABEL

            if not dry_run:
                try:
                    apply_label(service, msg_id, label_ids[label_name])
                    processed_ids.add(msg_id)
                    time.sleep(0.1)
                except Exception as e:
                    print(f"  ⚠️  Skipped {msg_id}: {e}")
                    continue

            label_counts[label_name] += 1
            total_labeled += 1

            subject_display = subject[:60] if subject else "(no subject)"
            print(f"  🏷️  [{subject_display}] → {label_name}")

            if total_labeled % 50 == 0:
                print(f"  ✅ Processed {total_labeled} emails")

        if not dry_run:
            save_processed_ids(state_path, processed_ids)

        if not page_token:
            break

    print(f"\n🎉 Done! Labeled {total_labeled} emails:")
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
            print(f"  🔧 Created filter for: {label_name}")
            created += 1
        except Exception as e:
            print(f"  ❌ Failed to create filter for {label_name}: {e}")
            failed += 1
        time.sleep(0.5)  # Rate limiting

    print(f"\n✅ Filter setup: {created} created, {failed} failed")


# ============ SENDER COUNTING ============


# Known second-level domains under compound TLDs (e.g., .co.uk, .com.au)
_KNOWN_SLDS = {"co", "com", "org", "net", "ac", "gov", "edu", "ne", "or", "go",
               "asn", "id", "sch", "me"}


def _rollup_domain(domain):
    """Strip mail subdomains to the registered domain.

    mail.glassdoor.com -> glassdoor.com
    alerts.mail.glassdoor.com -> glassdoor.com
    mail.example.co.uk -> example.co.uk  (preserves compound TLDs)
    """
    parts = domain.split(".")
    if len(parts) <= 2:
        return domain
    # If the second-level is a known SLD (e.g., 'co' in .co.uk), keep 3 parts
    if parts[-2] in _KNOWN_SLDS:
        return ".".join(parts[-3:])
    # Otherwise keep 2 parts (registered domain)
    return ".".join(parts[-2:])


def _batch_execute_with_retry(batch, max_retries=5):
    """Execute a batch request with exponential backoff on rate limit errors."""
    for attempt in range(max_retries):
        try:
            batch.execute()
            return
        except Exception as e:
            if "rateLimitExceeded" in str(e) or "Quota exceeded" in str(e):
                wait = (2 ** attempt) * 2
                print(f"  ⏳ Rate limited, retrying in {wait}s...")
                time.sleep(wait)
                continue
            raise
    # Last attempt — let it raise
    batch.execute()


def run_count_by_sender(service, max_results=0, top_n=None):
    """Count emails per sender domain and return sorted totals."""
    target = f"max {max_results}" if max_results else "all"
    print(f"📊 Counting emails by sender ({target})...")

    counts = Counter()
    page_token = None
    fetched = 0

    while True:
        batch_size = min(100, max_results - fetched) if max_results else 100
        messages, page_token = fetch_all_messages(
            service, max_results=batch_size, page_token=page_token
        )
        if not messages:
            break

        # Fetch headers in batches with retry for failed sub-requests
        pending = [m["id"] for m in messages]
        results = {}

        for retry_round in range(5):
            if not pending:
                break
            if retry_round > 0:
                time.sleep(2 ** retry_round)

            batch = service.new_batch_http_request()
            failed = []

            def make_callback(mid):
                def callback(request_id, response, exception):
                    if exception is None:
                        results[mid] = response
                    else:
                        failed.append(mid)
                return callback

            for mid in pending:
                batch.add(
                    service.users().messages().get(
                        userId="me", id=mid,
                        format="metadata", metadataHeaders=["From"],
                    ),
                    callback=make_callback(mid),
                )

            _batch_execute_with_retry(batch)
            pending = failed

        for msg_id, msg in results.items():
            headers = msg.get("payload", {}).get("headers", [])
            sender = extract_sender_domain(headers)
            if sender:
                counts[_rollup_domain(sender)] += 1

        fetched += len(messages)
        print(f"  📧 Analyzed {fetched} emails...")

        if max_results and fetched >= max_results:
            break
        if not page_token:
            break

    sorted_counts = counts.most_common(top_n)

    print(f"\n📊 Sender counts ({fetched} emails analyzed):")
    print(f"{'Count':>6}  Sender")
    print(f"{'------':>6}  ------")
    for sender, count in sorted_counts:
        print(f"{count:>6}  {sender}")

    return sorted_counts


# ============ SENDER DELETION ============


def run_delete_by_sender(service, sender, dry_run=False, max_results=500):
    """Trash all emails from a specific sender domain or email address.

    Requires interactive confirmation (y/N) before proceeding.
    Trashed messages are recoverable from Gmail's Trash for 30 days.
    """
    print(f"\n🔍 Finding emails from: {sender}")

    # Count first
    to_trash = []
    page_token = None
    while True:
        batch_size = min(100, max_results - len(to_trash)) if max_results else 100
        messages, page_token = fetch_messages_by_sender(
            service, sender, page_token=page_token, max_results=batch_size
        )
        if not messages:
            break
        to_trash.extend(messages)
        if max_results and len(to_trash) >= max_results:
            break
        if not page_token:
            break

    if not to_trash:
        print("📭 No emails found.")
        return

    print(f"📦 Found {len(to_trash)} emails from {sender}.")

    if dry_run:
        print(f"🔍 DRY RUN — would trash {len(to_trash)} emails from {sender}.")
        print("   Run without --dry-run to proceed.")
        return

    print(f"🗑️  Move {len(to_trash)} emails to Trash? (y/N): ", end="")
    response = input().strip().lower()
    if response != "y":
        print("❌ Cancelled.")
        return

    trashed = 0
    pending = [m["id"] for m in to_trash]
    total = len(pending)

    for retry_round in range(5):
        if not pending:
            break

        if retry_round > 0:
            wait = 2 ** retry_round
            time.sleep(wait)

        failed = []
        batch_count = 0

        # Batch size 30 = 150 quota units, safely under the 250/sec limit
        for i in range(0, len(pending), 30):
            chunk = pending[i:i + 30]
            batch = service.new_batch_http_request()

            for msg_id in chunk:
                def make_callback(mid):
                    def callback(request_id, response, exception):
                        nonlocal trashed, failed
                        if exception is None:
                            trashed += 1
                        else:
                            failed.append(mid)
                    return callback

                batch.add(
                    service.users().messages().trash(
                        userId="me", id=msg_id
                    ),
                    callback=make_callback(msg_id),
                )

            _batch_execute_with_retry(batch)
            batch_count += 1
            time.sleep(1)

        pending = failed

        if retry_round == 0:
            label = "Trashed"
        else:
            label = f"🔄 Retry {retry_round}: trashed"
        print(f"  {label} {trashed}/{total}"
              + (f" ({len(pending)} to retry)" if pending else ""))

    if pending:
        print(f"  ⚠️  Gave up on {len(pending)} emails after 5 retries (rate limit)")
    print(f"✅ Trashed {trashed} emails from {sender}.")
