"""CLI entry point for the Gmail organizer."""

import argparse
import json
import os
import sys

from mailgenie.config import RULES
from mailgenie.matching import EmbeddingMatcher, LLMMatcher
from mailgenie.gmail import authenticate
from mailgenie.analysis import analyze_emails
from mailgenie.operations import run_bulk_cleanup, run_relabel, run_filter_setup, run_count_by_sender, run_delete_by_sender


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
        help="Re-evaluate already-labeled emails and fix mismatched labels. "
             "Use with --relabel-label to target a specific label.",
    )
    parser.add_argument(
        "--relabel-label",
        type=str,
        default=None,
        help="Only re-evaluate emails with this label (e.g., 'Security'). "
             "Without this, all labeled emails are checked.",
    )
    parser.add_argument(
        "--analyze",
        action="store_true",
        help="Analyze emails and discover categories using LLM",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=0,
        help="Max emails to process (default: 0 = all). Used by --count, --delete-sender, and --analyze (where default is 1000 if not set).",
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
        choices=["regex", "embedding", "llm"],
        default="regex",
        help="Matching method: regex (default, fast, keyword-based), embedding (semantic similarity using local models), or llm (OpenAI API classification)",
    )
    parser.add_argument(
        "--embedding-model",
        default="all-MiniLM-L6-v2",
        help="Sentence-transformers model (default: all-MiniLM-L6-v2). "
             "For multilingual/mixed-language email, use: paraphrase-multilingual-MiniLM-L12-v2.",
    )
    parser.add_argument(
        "--embedding-threshold",
        type=float,
        default=0.4,
        help="Minimum cosine similarity for embedding matching (default: 0.4). Lower = more lenient, higher = stricter.",
    )
    parser.add_argument(
        "--llm-model",
        default=None,
        help="Model for --method llm (default: OPENAI_MODEL env or gpt-4o). Examples: gpt-4o, gpt-4o-mini",
    )
    parser.add_argument(
        "--count",
        action="store_true",
        help="Count emails grouped by sender domain",
    )
    parser.add_argument(
        "--delete-sender",
        type=str,
        default=None,
        help="Trash all emails from the given sender domain or email address (requires confirmation)",
    )

    args = parser.parse_args()

    if not args.cleanup and not args.setup_filters and not args.analyze \
       and not args.relabel and not args.count and not args.delete_sender:
        parser.print_help()
        sys.exit(1)

    service = authenticate(args.credentials, args.token)

    # Load rules: from --rules-file, then generated_rules.json, then hardcoded
    if args.rules_file:
        with open(args.rules_file, "r") as f:
            rules = json.load(f)
        print(f"📋 Loaded {len(rules)} rules from {args.rules_file}")
    elif os.path.exists("generated_rules.json"):
        with open("generated_rules.json", "r") as f:
            rules = json.load(f)
        print(f"📋 Loaded {len(rules)} rules from generated_rules.json (auto-detected)")
    else:
        rules = RULES
        print(f"📋 Using {len(RULES)} built-in rules")

    # Create matcher based on --method
    matcher = None
    if args.method == "embedding":
        matcher = EmbeddingMatcher(rules, model_name=args.embedding_model, threshold=args.embedding_threshold)
        print(f"🧠 Using embedding matcher (model={args.embedding_model}, threshold={args.embedding_threshold})")
    elif args.method == "llm":
        try:
            from mailgenie.analysis import get_llm_client
            get_llm_client()
        except RuntimeError as e:
            print(f"❌ {e}")
            print("💡 Create a .env file with OPENAI_API_KEY and optionally OPENAI_BASE_URL")
            sys.exit(1)
        matcher = LLMMatcher(rules, model=args.llm_model)
        model_display = args.llm_model or os.environ.get("OPENAI_MODEL", "gpt-4o")
        print(f"🤖 Using LLM matcher (model={model_display})")

    if args.analyze:
        rules = analyze_emails(service, args.sample or 1000)
        print("\n🤖 Apply these rules? (y/n): ", end="")
        response = input().strip().lower()
        if response == "y":
            run_bulk_cleanup(service, rules, args.state, dry_run=args.dry_run, matcher=matcher)
            run_filter_setup(service, rules)
        else:
            print("💡 Rules saved but not applied. Review generated_rules.json")
        return

    if args.relabel:
        run_relabel(service, rules, dry_run=args.dry_run, matcher=matcher,
                    label_filter=args.relabel_label)

    if args.cleanup:
        run_bulk_cleanup(
            service, rules, args.state, dry_run=args.dry_run, matcher=matcher
        )

    if args.setup_filters:
        run_filter_setup(service, rules)

    if args.count:
        run_count_by_sender(service, max_results=args.sample, top_n=None)

    if args.delete_sender:
        run_delete_by_sender(service, args.delete_sender, dry_run=args.dry_run,
                             max_results=args.sample)
