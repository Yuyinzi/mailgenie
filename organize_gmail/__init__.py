"""Gmail inbox organizer - labels emails based on rules and creates filters."""

import json

from dotenv import load_dotenv

from organize_gmail.analysis import fetch_all_messages, aggregate_domains, chunk_domains, build_categorization_prompt, get_llm_client, call_llm, categorize_domains, consolidate_categories, generate_rules, analyze_emails
from organize_gmail.config import RULES, DEFAULT_LABEL, SCOPES
from organize_gmail.matching import match_message, RegexMatcher, EmbeddingMatcher
from organize_gmail.gmail import extract_sender_domain, extract_subject, authenticate, get_or_create_label, fetch_unlabeled_messages, apply_label, load_processed_ids, save_processed_ids, build_filter_query, create_gmail_filter
from organize_gmail.operations import run_relabel, run_bulk_cleanup, run_filter_setup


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
