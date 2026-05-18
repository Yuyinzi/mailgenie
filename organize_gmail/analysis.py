"""LLM-powered email analysis: domain aggregation, categorization, rule generation."""

import json
import os
import sys
import time

from openai import OpenAI

from organize_gmail.gmail import extract_sender_domain, extract_subject


_llm_client = None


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
        '{"categories": [{"name": "...", "domains": ["..."], "keywords": ["..."}]}',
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

        print(f"  🤖 Analyzing batch {i + 1}/{len(chunks)} ({len(chunk)} domains)...")
        try:
            response = call_llm(messages)
            result = json.loads(response)
            categories = result.get("categories", [])
            all_categories.extend(categories)
        except (json.JSONDecodeError, KeyError, RuntimeError) as e:
            print(f"  ⚠️  Failed to process batch {i + 1}: {e}")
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

    # Verify LLM credentials are configured
    try:
        get_llm_client()
    except RuntimeError as e:
        print(f"❌ {e}")
        print("💡 Create a .env file with OPENAI_API_KEY and optionally OPENAI_BASE_URL")
        sys.exit(1)

    print(f"📧 Fetching up to {max_emails} emails for analysis...")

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

    print(f"📋 Fetched {len(all_messages)} emails. Extracting sender data...")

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
    print(f"🔍 Found {len(domain_data)} unique sender domains.")

    # Sort by frequency (most common first)
    domain_data = dict(
        sorted(domain_data.items(), key=lambda x: x[1]["count"], reverse=True)
    )

    # Categorize with LLM
    print(f"🤖 Categorizing domains with LLM (batch size: 50)...")
    categories = categorize_domains(domain_data, chunk_size=50)
    categories = consolidate_categories(categories)

    print(f"\n✨ Discovered {len(categories)} categories:")
    for cat in categories:
        domain_count = len(cat["domains"])
        print(f"  {cat['name']}: {domain_count} domains")

    # Generate rules
    rules = generate_rules(categories)

    # Save to file
    rules_path = "generated_rules.json"
    with open(rules_path, "w") as f:
        json.dump(rules, f, indent=2)
    print(f"\n💾 Generated rules saved to {rules_path}")

    return rules
