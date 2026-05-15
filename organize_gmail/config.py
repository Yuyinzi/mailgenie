"""Constants and environment configuration for the Gmail organizer."""

import os

from dotenv import load_dotenv

# Load environment variables from .env file (overrides existing vars)
load_dotenv(override=True)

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

SCOPES = [
    "https://www.googleapis.com/auth/gmail.modify",
    "https://www.googleapis.com/auth/gmail.settings.basic",
]
