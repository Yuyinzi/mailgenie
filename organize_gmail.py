#!/usr/bin/env python3
"""Gmail inbox organizer - labels emails based on rules and creates filters."""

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
