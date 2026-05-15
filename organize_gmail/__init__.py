"""Gmail inbox organizer - labels emails based on rules and creates filters."""

from dotenv import load_dotenv

from organize_gmail.analysis import fetch_all_messages, aggregate_domains, chunk_domains, build_categorization_prompt, get_llm_client, call_llm, categorize_domains, consolidate_categories, generate_rules, analyze_emails
from organize_gmail.config import RULES, DEFAULT_LABEL, SCOPES
from organize_gmail.matching import match_message, RegexMatcher, EmbeddingMatcher
from organize_gmail.gmail import extract_sender_domain, extract_subject, authenticate, get_or_create_label, fetch_unlabeled_messages, apply_label, load_processed_ids, save_processed_ids, build_filter_query, create_gmail_filter, trash_message, fetch_messages_by_sender
from organize_gmail.operations import run_relabel, run_bulk_cleanup, run_filter_setup, run_count_by_sender, run_delete_by_sender
from organize_gmail.cli import main
