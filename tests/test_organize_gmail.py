import json
import os
from unittest.mock import Mock, patch, mock_open

import pytest

from organize_gmail import match_message, extract_sender_domain, extract_subject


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
        from organize_gmail import RULES

        assert isinstance(RULES, list)
        assert len(RULES) > 0
        for rule in RULES:
            assert "label" in rule
            assert "domains" in rule
            assert "subject_keywords" in rule
            assert "match_mode" in rule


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
