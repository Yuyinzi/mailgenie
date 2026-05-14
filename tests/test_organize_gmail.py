import json
import os
from unittest.mock import Mock, patch, mock_open

import pytest

from organize_gmail import (
    SCOPES,
    match_message,
    extract_sender_domain,
    extract_subject,
    authenticate,
    get_or_create_label,
    fetch_unlabeled_messages,
    apply_label,
    load_processed_ids,
    save_processed_ids,
)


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


class TestAuthenticate:
    """Tests for Gmail API authentication."""

    @patch("organize_gmail.build")
    @patch("organize_gmail.os.path.exists")
    @patch("organize_gmail.Credentials.from_authorized_user_file")
    def test_load_existing_valid_token(
        self, mock_from_file, mock_exists, mock_build
    ):
        """When token.json exists and is valid, load it directly."""
        mock_exists.return_value = True
        mock_creds = Mock()
        mock_creds.valid = True
        mock_from_file.return_value = mock_creds
        mock_build.return_value = Mock()

        result = authenticate("credentials.json", "token.json")

        mock_exists.assert_called_once_with("token.json")
        mock_from_file.assert_called_once_with("token.json", SCOPES)
        mock_build.assert_called_once_with("gmail", "v1", credentials=mock_creds)
        assert result is not None

    @patch("organize_gmail.build")
    @patch("organize_gmail.os.path.exists")
    @patch("organize_gmail.Credentials.from_authorized_user_file")
    def test_token_not_exists_triggers_oauth(
        self, mock_from_file, mock_exists, mock_build
    ):
        """When token.json does not exist, run OAuth flow."""
        mock_exists.return_value = False

        mock_flow = Mock()
        mock_creds = Mock()
        mock_flow.run_local_server.return_value = mock_creds
        mock_build.return_value = Mock()

        with patch(
            "organize_gmail.InstalledAppFlow.from_client_secrets_file",
            return_value=mock_flow,
        ):
            with patch("builtins.open", mock_open()):
                with patch("organize_gmail.os.chmod"):
                    result = authenticate("credentials.json", "token.json")

        mock_flow.run_local_server.assert_called_once_with(port=0)
        mock_build.assert_called_once_with("gmail", "v1", credentials=mock_creds)
        assert result is not None

    @patch("organize_gmail.build")
    @patch("organize_gmail.os.path.exists")
    @patch("organize_gmail.Credentials.from_authorized_user_file")
    def test_expired_token_refreshes(
        self, mock_from_file, mock_exists, mock_build
    ):
        """When token exists but is expired, refresh it."""
        mock_exists.return_value = True
        mock_creds = Mock()
        mock_creds.valid = False
        mock_creds.expired = True
        mock_creds.refresh_token = "refresh_token_here"
        mock_creds.to_json.return_value = "{}"
        mock_from_file.return_value = mock_creds
        mock_build.return_value = Mock()

        with patch("organize_gmail.Request"):
            result = authenticate("credentials.json", "token.json")

        mock_creds.refresh.assert_called_once()
        mock_build.assert_called_once_with("gmail", "v1", credentials=mock_creds)


class TestGetOrCreateLabel:
    """Tests for label management."""

    def test_existing_label_returns_id(self):
        """When label exists, return its ID without creating."""
        mock_service = Mock()
        mock_list = Mock()
        mock_list.execute.return_value = {
            "labels": [
                {"id": "Label_1", "name": "Receipts"},
                {"id": "Label_2", "name": "Social"},
            ]
        }
        mock_labels = Mock()
        mock_labels.list.return_value = mock_list
        mock_users = Mock()
        mock_users.labels.return_value = mock_labels
        mock_service.users.return_value = mock_users

        result = get_or_create_label(mock_service, "Receipts")

        assert result == "Label_1"
        mock_labels.create.assert_not_called()

    def test_new_label_creates_and_returns_id(self):
        """When label doesn't exist, create it and return new ID."""
        mock_service = Mock()
        mock_list = Mock()
        mock_list.execute.return_value = {
            "labels": [{"id": "Label_1", "name": "Receipts"}]
        }
        mock_create = Mock()
        mock_create.execute.return_value = {"id": "Label_2"}
        mock_labels = Mock()
        mock_labels.list.return_value = mock_list
        mock_labels.create.return_value = mock_create
        mock_users = Mock()
        mock_users.labels.return_value = mock_labels
        mock_service.users.return_value = mock_users

        result = get_or_create_label(mock_service, "Newsletters")

        assert result == "Label_2"
        mock_labels.create.assert_called_once()
        call_args = mock_labels.create.call_args
        assert call_args[1]["body"]["name"] == "Newsletters"
        assert call_args[1]["body"]["labelListVisibility"] == "labelShow"
        assert call_args[1]["body"]["messageListVisibility"] == "show"

    def test_empty_labels_list_creates_new(self):
        """When no labels exist at all, create the requested one."""
        mock_service = Mock()
        mock_list = Mock()
        mock_list.execute.return_value = {"labels": []}
        mock_create = Mock()
        mock_create.execute.return_value = {"id": "Label_1"}
        mock_labels = Mock()
        mock_labels.list.return_value = mock_list
        mock_labels.create.return_value = mock_create
        mock_users = Mock()
        mock_users.labels.return_value = mock_labels
        mock_service.users.return_value = mock_users

        result = get_or_create_label(mock_service, "General")

        assert result == "Label_1"


class TestFetchUnlabeledMessages:
    """Tests for fetching messages from Gmail."""

    def test_fetch_messages_without_pagination(self):
        """Fetch messages when there's no next page."""
        mock_service = Mock()
        mock_list = Mock()
        mock_list.execute.return_value = {
            "messages": [
                {"id": "msg1"},
                {"id": "msg2"},
            ],
            "nextPageToken": None,
        }
        mock_messages = Mock()
        mock_messages.list.return_value = mock_list
        mock_users = Mock()
        mock_users.messages.return_value = mock_messages
        mock_service.users.return_value = mock_users

        result, next_token = fetch_unlabeled_messages(mock_service)

        assert len(result) == 2
        assert result[0]["id"] == "msg1"
        assert next_token is None

    def test_skip_processed_messages(self):
        """Skip messages that are already in the processed set."""
        mock_service = Mock()
        mock_list = Mock()
        mock_list.execute.return_value = {
            "messages": [
                {"id": "msg1"},
                {"id": "msg2"},
            ],
            "nextPageToken": None,
        }
        mock_messages = Mock()
        mock_messages.list.return_value = mock_list
        mock_users = Mock()
        mock_users.messages.return_value = mock_messages
        mock_service.users.return_value = mock_users

        processed = {"msg1"}
        result, _ = fetch_unlabeled_messages(mock_service, processed_ids=processed)

        assert len(result) == 1
        assert result[0]["id"] == "msg2"

    def test_returns_next_page_token(self):
        """Return next page token when more pages exist."""
        mock_service = Mock()
        mock_list = Mock()
        mock_list.execute.return_value = {
            "messages": [{"id": "msg1"}],
            "nextPageToken": "token123",
        }
        mock_messages = Mock()
        mock_messages.list.return_value = mock_list
        mock_users = Mock()
        mock_users.messages.return_value = mock_messages
        mock_service.users.return_value = mock_users

        result, next_token = fetch_unlabeled_messages(mock_service)

        assert len(result) == 1
        assert next_token == "token123"

    def test_passes_page_token_to_api(self):
        """Pass page token through to the API call."""
        mock_service = Mock()
        mock_list = Mock()
        mock_list.execute.return_value = {"messages": [], "nextPageToken": None}
        mock_messages = Mock()
        mock_messages.list.return_value = mock_list
        mock_users = Mock()
        mock_users.messages.return_value = mock_messages
        mock_service.users.return_value = mock_users

        fetch_unlabeled_messages(mock_service, page_token="existing_token")

        call_kwargs = mock_messages.list.call_args[1]
        assert call_kwargs["pageToken"] == "existing_token"
        assert call_kwargs["userId"] == "me"
        assert call_kwargs["q"] == "in:inbox"
        assert call_kwargs["maxResults"] == 100


class TestApplyLabel:
    """Tests for applying labels to messages."""

    def test_applies_label_to_message(self):
        """Call Gmail API to add label to a message."""
        mock_service = Mock()
        mock_modify = Mock()
        mock_modify.execute.return_value = {}
        mock_messages = Mock()
        mock_messages.modify.return_value = mock_modify
        mock_users = Mock()
        mock_users.messages.return_value = mock_messages
        mock_service.users.return_value = mock_users

        apply_label(mock_service, "msg123", "Label_1")

        mock_messages.modify.assert_called_once()
        call_kwargs = mock_messages.modify.call_args[1]
        assert call_kwargs["userId"] == "me"
        assert call_kwargs["id"] == "msg123"
        assert call_kwargs["body"] == {"addLabelIds": ["Label_1"]}


class TestLoadProcessedIds:
    """Tests for loading processed message IDs."""

    def test_file_not_exists_returns_empty_set(self, tmp_path):
        state_path = tmp_path / "state.json"
        result = load_processed_ids(str(state_path))
        assert result == set()

    def test_loads_existing_ids(self, tmp_path):
        state_path = tmp_path / "state.json"
        state_path.write_text('["msg1", "msg2", "msg3"]')
        result = load_processed_ids(str(state_path))
        assert result == {"msg1", "msg2", "msg3"}


class TestSaveProcessedIds:
    """Tests for saving processed message IDs atomically."""

    def test_saves_ids_to_file(self, tmp_path):
        state_path = tmp_path / "state.json"
        save_processed_ids(str(state_path), {"msg1", "msg2"})

        content = state_path.read_text()
        data = json.loads(content)
        assert set(data) == {"msg1", "msg2"}

    def test_overwrites_existing_file(self, tmp_path):
        state_path = tmp_path / "state.json"
        state_path.write_text('["old_msg"]')

        save_processed_ids(str(state_path), {"msg1"})

        content = state_path.read_text()
        data = json.loads(content)
        assert data == ["msg1"]

    def test_atomic_write_uses_temp_file(self, tmp_path):
        """Verify atomic write uses temp file then rename."""
        state_path = tmp_path / "state.json"
        save_processed_ids(str(state_path), {"msg1"})

        temp_path = tmp_path / "state.json.tmp"
        assert not temp_path.exists()
        assert state_path.exists()
