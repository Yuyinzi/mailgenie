"""Gmail inbox organizer - labels emails based on rules and creates filters."""

import json
import os
import time

from dotenv import load_dotenv
from openai import OpenAI

from organize_gmail.config import RULES, DEFAULT_LABEL, SCOPES
from organize_gmail.matching import _keyword_matches, match_message, RegexMatcher, EmbeddingMatcher
from organize_gmail.gmail import extract_sender_domain, extract_subject, authenticate, get_or_create_label, fetch_unlabeled_messages, apply_label, load_processed_ids, save_processed_ids, _get_label_map, build_filter_query, create_gmail_filter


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


# ============ EMAIL ANALYSIS ============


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
            time.sleep(1)  # Rate limiting between batches

    return all_categories


def consolidate_categories(results):
    """Merge categories with similar names and deduplicate domains."""
    normalized = {}

    for cat in results:
        name = cat.get("name", "General").strip()
        # Normalize name (singular/plural handling)
        key = name.lower().rstrip("s")

        if key not in normalized:
            normalized[key] = {
                "name": name,
                "domains": set(),
                "keywords": set(),
            }
        else:
            # Keep the most common form (first seen or capitalized)
            if name[0].isupper() and normalized[key]["name"][0].islower():
                normalized[key]["name"] = name

        normalized[key]["domains"].update(cat.get("domains", []))
        normalized[key]["keywords"].update(cat.get("keywords", []))

    # Convert back to list format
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
    import sys

    # Verify LLM credentials are configured
    try:
        get_llm_client()
    except RuntimeError as e:
        print(f"Error: {e}")
        print("Create a .env file with OPENAI_API_KEY and optionally OPENAI_BASE_URL")
        sys.exit(1)

    print(f"Fetching up to {max_emails} emails for analysis...")

    # Fetch emails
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

    # Extract domain + subject from each email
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

    # Aggregate by domain
    domain_data = aggregate_domains(email_data)
    print(f"Found {len(domain_data)} unique sender domains.")

    # Sort by frequency (most common first)
    domain_data = dict(
        sorted(domain_data.items(), key=lambda x: x[1]["count"], reverse=True)
    )

    # Categorize with LLM
    print(f"Categorizing domains with LLM (batch size: 50)...")
    categories = categorize_domains(domain_data, chunk_size=50)
    categories = consolidate_categories(categories)

    print(f"\nDiscovered {len(categories)} categories:")
    for cat in categories:
        domain_count = len(cat["domains"])
        print(f"  {cat['name']}: {domain_count} domains")

    # Generate rules
    rules = generate_rules(categories)

    # Save to file
    rules_path = "generated_rules.json"
    with open(rules_path, "w") as f:
        json.dump(rules, f, indent=2)
    print(f"\nGenerated rules saved to {rules_path}")

    return rules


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

    # Load rules: from file if provided, else use hardcoded RULES
    if args.rules_file:
        with open(args.rules_file, "r") as f:
            rules = json.load(f)
        print(f"Loaded {len(rules)} rules from {args.rules_file}")
    else:
        rules = RULES

    # Create matcher based on --method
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
