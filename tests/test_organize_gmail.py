import json
import os
from unittest.mock import Mock, patch, mock_open

import pytest

from mailgenie.config import SCOPES, RULES, DEFAULT_LABEL
from mailgenie.matching import match_message, RegexMatcher, EmbeddingMatcher, LLMMatcher
from mailgenie.gmail import (
    extract_sender_domain, extract_subject, authenticate,
    get_or_create_label, fetch_unlabeled_messages, apply_label,
    load_processed_ids, save_processed_ids,
    build_filter_query, create_gmail_filter,
    trash_message, fetch_messages_by_sender,
)
from mailgenie.analysis import (
    fetch_all_messages, aggregate_domains, chunk_domains,
    build_categorization_prompt, call_llm, get_llm_client,
    categorize_domains, consolidate_categories, generate_rules,
)
from mailgenie.operations import (
    run_bulk_cleanup, run_filter_setup, run_relabel,
    run_count_by_sender, run_delete_by_sender, _rollup_domain,
)
from mailgenie.cli import main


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

    def test_keyword_does_not_match_as_substring(self):
        """'code' should not match 'leetcode' (word boundary matching)."""
        rules = [
            {
                "label": "Security",
                "domains": [],
                "subject_keywords": ["code"],
                "match_mode": "any",
            }
        ]
        result = match_message("leetcode.com", "Daily leetcode challenge", rules)
        assert result is None

    def test_keyword_matches_whole_word(self):
        """'code' should match 'verification code' (whole word match)."""
        rules = [
            {
                "label": "Security",
                "domains": [],
                "subject_keywords": ["code"],
                "match_mode": "any",
            }
        ]
        result = match_message("bank.com", "Your verification code is 1234", rules)
        assert result == "Security"

    def test_multi_word_keyword_matching(self):
        """Multi-word keywords match as a phrase."""
        rules = [
            {
                "label": "Jobs",
                "domains": [],
                "subject_keywords": ["job alert", "new job"],
                "match_mode": "any",
            }
        ]
        assert match_message("jobs.com", "New job alert for you", rules) == "Jobs"
        assert match_message("jobs.com", "Alert: job postings", rules) is None

    def test_rules_constant_is_defined(self):
        """Verify RULES is a non-empty list."""
        from mailgenie.config import RULES

        assert isinstance(RULES, list)
        assert len(RULES) > 0
        for rule in RULES:
            assert "label" in rule
            assert "domains" in rule
            assert "subject_keywords" in rule
            assert "match_mode" in rule


class TestRegexMatcher:
    """Tests for the regex matcher wrapper."""

    def test_matches_domain(self):
        rules = [
            {
                "label": "Receipts",
                "domains": ["amazon.com"],
                "subject_keywords": [],
                "match_mode": "any",
            }
        ]
        matcher = RegexMatcher(rules)
        assert matcher.match("amazon.com", "order") == "Receipts"

    def test_returns_none_for_no_match(self):
        rules = [
            {
                "label": "Receipts",
                "domains": ["amazon.com"],
                "subject_keywords": [],
                "match_mode": "any",
            }
        ]
        matcher = RegexMatcher(rules)
        assert matcher.match("unknown.com", "order") is None


class MockArray:
    """Minimal mock for numpy array operations used by EmbeddingMatcher."""

    def __init__(self, data):
        self._data = data
        self.shape = (len(data), len(data[0]) if data else 0)

    def __truediv__(self, other):
        return MockArray([[v / other._data[0][0] for v in row] for row in self._data])

    @property
    def T(self):
        cols = len(self._data[0]) if self._data else 0
        return MockArray([[self._data[r][c] for r in range(len(self._data))] for c in range(cols)])

    def flatten(self):
        return [v for row in self._data for v in row]


class TestEmbeddingMatcher:
    """Tests for the embedding-based semantic matcher."""

    def _make_mock_np(self):
        """Create a minimal mock numpy module."""
        mock_np = Mock()

        def mock_norm(arr, axis=None, keepdims=False):
            # Simple L2 norm per row
            norms = []
            for row in arr._data:
                val = sum(v * v for v in row) ** 0.5
                norms.append([val])
            return MockArray(norms)

        def mock_dot(a, b_T):
            # a is MockArray (categories x dims), b_T is the transposed result (dims x emails)
            b_data = b_T._data
            result = []
            for row in a._data:
                total = sum(row[i] * b_data[i][0] for i in range(len(row)))
                result.append([total])
            return MockArray(result)

        def mock_argmax(arr):
            flat = arr.flatten() if hasattr(arr, 'flatten') else arr
            return flat.index(max(flat))

        mock_np.linalg.norm = mock_norm
        mock_np.dot = mock_dot
        mock_np.argmax = mock_argmax
        return mock_np

    def _make_mock_st(self, encode_responses=None):
        """Create mock sentence_transformers module."""
        if encode_responses is None:
            encode_responses = []
        call_idx = [0]

        mock_model = Mock()

        def mock_encode(texts, **kwargs):
            idx = call_idx[0]
            call_idx[0] += 1
            if idx < len(encode_responses):
                return MockArray(encode_responses[idx])
            return MockArray([[1.0, 0.0]])

        mock_model.encode = mock_encode
        mock_st = Mock(return_value=mock_model)

        mock_sentence_transformers = Mock()
        mock_sentence_transformers.SentenceTransformer = mock_st
        return mock_sentence_transformers, mock_model

    def test_raises_without_sentence_transformers(self):
        """EmbeddingMatcher raises ImportError if library not installed."""
        import sys

        rules = [
            {"label": "Receipts", "domains": ["amazon.com"], "subject_keywords": ["invoice"], "match_mode": "any"}
        ]

        with patch.dict(sys.modules, {"sentence_transformers": None}, clear=False):
            with pytest.raises(ImportError) as exc_info:
                EmbeddingMatcher(rules)

            assert "sentence-transformers" in str(exc_info.value).lower()

    def test_matches_based_on_similarity(self):
        """Email embedding closer to Receipts category returns Receipts."""
        import sys

        # Category embeddings: Receipts=[1,0,0], Newsletters=[0,1,0]
        # Email embedding: [0.9, 0.1, 0]  -> closer to Receipts
        mock_st_module, _ = self._make_mock_st([
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],  # categories
            [[0.9, 0.1, 0.0]],                      # email
        ])
        mock_np = self._make_mock_np()

        with patch.dict(sys.modules, {
            "sentence_transformers": mock_st_module,
            "numpy": mock_np,
        }):
            rules = [
                {"label": "Receipts", "domains": ["amazon.com"], "subject_keywords": ["invoice"], "match_mode": "any"},
                {"label": "Newsletters", "domains": ["substack.com"], "subject_keywords": ["digest"], "match_mode": "any"},
            ]

            matcher = EmbeddingMatcher(rules, model_name="test-model", threshold=0.1)
            result = matcher.match("amazon.com", "Your invoice")
            assert result == "Receipts"

            mock_st_module.SentenceTransformer.assert_called_once_with("test-model")

    def test_returns_none_below_threshold(self):
        """If similarity is below threshold, return None."""
        import sys

        # Category: [1, 0], Email: [0, 1] (orthogonal, similarity ~0)
        mock_st_module, _ = self._make_mock_st([
            [[1.0, 0.0]],  # category
            [[0.0, 1.0]],  # email (orthogonal)
        ])
        mock_np = self._make_mock_np()

        with patch.dict(sys.modules, {
            "sentence_transformers": mock_st_module,
            "numpy": mock_np,
        }):
            rules = [
                {"label": "Receipts", "domains": ["amazon.com"], "subject_keywords": ["invoice"], "match_mode": "any"},
            ]

            matcher = EmbeddingMatcher(rules, threshold=0.9)
            result = matcher.match("unknown.com", "random subject")
            assert result is None

    def test_builds_reference_texts(self):
        """Reference texts include category name, domains, and keywords."""
        import sys

        captured_texts = []

        mock_model = Mock()

        def capture_encode(texts, **kwargs):
            captured_texts.extend(texts if isinstance(texts, list) else [texts])
            n = len(texts) if isinstance(texts, list) else 1
            return MockArray([[1.0, 0.0]] * n)

        mock_model.encode = capture_encode
        mock_st_module = Mock()
        mock_st_module.SentenceTransformer = Mock(return_value=mock_model)
        mock_np = self._make_mock_np()

        with patch.dict(sys.modules, {
            "sentence_transformers": mock_st_module,
            "numpy": mock_np,
        }):
            rules = [
                {"label": "Receipts", "domains": ["amazon.com", "stripe.com"], "subject_keywords": ["invoice", "receipt"], "match_mode": "any"},
            ]

            EmbeddingMatcher(rules)

            assert len(captured_texts) == 1
            ref_text = captured_texts[0]
            assert "Receipts" in ref_text
            assert "amazon.com" in ref_text
            assert "invoice" in ref_text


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

    @patch("mailgenie.gmail.build")
    @patch("mailgenie.gmail.os.path.exists")
    @patch("mailgenie.gmail.Credentials.from_authorized_user_file")
    def test_load_existing_valid_token(
        self, mock_from_file, mock_exists, mock_build
    ):
        """When token.json exists, is valid, and has a refresh token, load it directly."""

        def exists_side_effect(path):
            return path in ("credentials.json", "token.json")

        mock_exists.side_effect = exists_side_effect
        mock_creds = Mock()
        mock_creds.valid = True
        mock_creds.refresh_token = "refresh_token_here"
        mock_from_file.return_value = mock_creds
        mock_build.return_value = Mock()

        result = authenticate("credentials.json", "token.json")

        mock_from_file.assert_called_once_with("token.json", SCOPES)
        mock_build.assert_called_once_with("gmail", "v1", credentials=mock_creds)
        assert result is not None

    @patch("mailgenie.gmail.build")
    @patch("mailgenie.gmail.os.path.exists")
    @patch("mailgenie.gmail.Credentials.from_authorized_user_file")
    def test_token_not_exists_triggers_oauth(
        self, mock_from_file, mock_exists, mock_build
    ):
        """When token.json does not exist, run OAuth flow."""

        def exists_side_effect(path):
            return path == "credentials.json"

        mock_exists.side_effect = exists_side_effect

        mock_flow = Mock()
        mock_creds = Mock()
        mock_creds.to_json.return_value = '{"refresh_token": "x", "token": "y"}'
        mock_flow.run_local_server.return_value = mock_creds
        mock_build.return_value = Mock()

        with patch(
            "mailgenie.gmail.InstalledAppFlow.from_client_secrets_file",
            return_value=mock_flow,
        ):
            with patch("builtins.open", mock_open()):
                with patch("mailgenie.gmail.os.chmod"):
                    with patch("mailgenie.gmail.os.replace"):
                        with patch("mailgenie.gmail.os.path.getsize", return_value=100):
                            result = authenticate("credentials.json", "token.json")

        mock_flow.run_local_server.assert_called_once_with(
            port=0, access_type="offline", prompt="consent"
        )
        mock_build.assert_called_once_with("gmail", "v1", credentials=mock_creds)
        assert result is not None

    @patch("mailgenie.gmail.build")
    @patch("mailgenie.gmail.os.path.exists")
    @patch("mailgenie.gmail.Credentials.from_authorized_user_file")
    def test_credentials_not_found_raises_error(
        self, mock_from_file, mock_exists, mock_build
    ):
        """When credentials.json does not exist, raise helpful error."""
        mock_exists.return_value = False

        with pytest.raises(FileNotFoundError) as exc_info:
            authenticate("credentials.json", "token.json")

        assert "credentials.json" in str(exc_info.value)
        assert "README" in str(exc_info.value)

    @patch("mailgenie.gmail.build")
    @patch("mailgenie.gmail.os.path.exists")
    @patch("mailgenie.gmail.Credentials.from_authorized_user_file")
    def test_malformed_token_falls_back_to_oauth(
        self, mock_from_file, mock_exists, mock_build
    ):
        """When token.json is malformed, delete it and run OAuth flow."""

        def exists_side_effect(path):
            return path in ("credentials.json", "token.json")

        mock_exists.side_effect = exists_side_effect
        mock_from_file.side_effect = ValueError("malformed token")

        mock_flow = Mock()
        mock_creds = Mock()
        mock_creds.to_json.return_value = '{"refresh_token": "x", "token": "y"}'
        mock_flow.run_local_server.return_value = mock_creds
        mock_build.return_value = Mock()

        with patch("mailgenie.gmail.os.remove") as mock_remove:
            with patch(
                "mailgenie.gmail.InstalledAppFlow.from_client_secrets_file",
                return_value=mock_flow,
            ):
                with patch("builtins.open", mock_open()):
                    with patch("mailgenie.gmail.os.chmod"):
                        with patch("mailgenie.gmail.os.replace"):
                            with patch("mailgenie.gmail.os.path.getsize", return_value=100):
                                result = authenticate("credentials.json", "token.json")

        mock_remove.assert_called_once_with("token.json")
        mock_flow.run_local_server.assert_called_once_with(
            port=0, access_type="offline", prompt="consent"
        )
        mock_build.assert_called_once_with("gmail", "v1", credentials=mock_creds)
        assert result is not None

    @patch("mailgenie.gmail.build")
    @patch("mailgenie.gmail.os.path.exists")
    @patch("mailgenie.gmail.Credentials.from_authorized_user_file")
    def test_expired_token_refreshes(
        self, mock_from_file, mock_exists, mock_build
    ):
        """When token exists but is expired, refresh it."""
        mock_exists.return_value = True
        mock_creds = Mock()
        mock_creds.valid = False
        mock_creds.expired = True
        mock_creds.refresh_token = "refresh_token_here"
        mock_creds.to_json.return_value = '{"refresh_token": "x", "token": "y"}'

        def refresh_side_effect(_):
            mock_creds.valid = True

        mock_creds.refresh.side_effect = refresh_side_effect
        mock_from_file.return_value = mock_creds
        mock_build.return_value = Mock()

        with patch("mailgenie.gmail.Request"):
            with patch("builtins.open", mock_open()):
                with patch("mailgenie.gmail.os.chmod"):
                    with patch("mailgenie.gmail.os.replace"):
                        with patch("mailgenie.gmail.os.path.getsize", return_value=100):
                            result = authenticate("credentials.json", "token.json")

        mock_creds.refresh.assert_called_once()
        mock_build.assert_called_once_with("gmail", "v1", credentials=mock_creds)

    @patch("mailgenie.gmail.build")
    @patch("mailgenie.gmail.os.path.exists")
    @patch("mailgenie.gmail.Credentials.from_authorized_user_file")
    def test_token_without_refresh_token_forces_reauth(
        self, mock_from_file, mock_exists, mock_build
    ):
        """Token without refresh_token is deleted and OAuth runs again."""
        mock_exists.return_value = True
        mock_creds = Mock()
        mock_creds.valid = True
        mock_creds.refresh_token = None  # missing!
        mock_from_file.return_value = mock_creds

        mock_flow = Mock()
        mock_creds2 = Mock()
        mock_creds2.to_json.return_value = '{"refresh_token": "x", "token": "y"}'
        mock_flow.run_local_server.return_value = mock_creds2
        mock_build.return_value = Mock()

        with patch("mailgenie.gmail.os.remove") as mock_remove:
            with patch(
                "mailgenie.gmail.InstalledAppFlow.from_client_secrets_file",
                return_value=mock_flow,
            ):
                with patch("builtins.open", mock_open()):
                    with patch("mailgenie.gmail.os.chmod"):
                        with patch("mailgenie.gmail.os.replace"):
                            with patch("mailgenie.gmail.os.path.getsize", return_value=100):
                                result = authenticate("credentials.json", "token.json")

        mock_remove.assert_called_once_with("token.json")
        mock_flow.run_local_server.assert_called_once_with(
            port=0, access_type="offline", prompt="consent"
        )
        assert result is not None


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


class TestRunBulkCleanup:
    """Tests for bulk cleanup orchestration."""

    def _build_mock_service(self, messages, msg_data=None):
        """Helper to build a fully mocked Gmail service."""
        if msg_data is None:
            msg_data = {}

        mock_service = Mock()

        mock_label_list = Mock()
        mock_label_list.execute.return_value = {
            "labels": [
                {"id": "Label_R", "name": "Receipts"},
                {"id": "Label_G", "name": "General"},
            ]
        }
        mock_label_create = Mock()
        mock_label_create.execute.return_value = {"id": "Label_New"}
        mock_labels = Mock()
        mock_labels.list.return_value = mock_label_list
        mock_labels.create.return_value = mock_label_create

        mock_msg_list = Mock()
        mock_msg_list.execute.return_value = {
            "messages": messages,
            "nextPageToken": None,
        }
        mock_msg_get = Mock()
        mock_msg_get.execute.side_effect = [
            {
                "payload": {
                    "headers": [
                        {"name": "From", "value": f"sender@{md['domain']}"},
                        {"name": "Subject", "value": md["subject"]},
                    ]
                }
            }
            for md in msg_data.values()
        ]
        mock_msg_modify = Mock()
        mock_msg_modify.execute.return_value = {}
        mock_messages = Mock()
        mock_messages.list.return_value = mock_msg_list
        mock_messages.get.return_value = mock_msg_get
        mock_messages.modify.return_value = mock_msg_modify

        mock_users = Mock()
        mock_users.labels.return_value = mock_labels
        mock_users.messages.return_value = mock_messages
        mock_service.users.return_value = mock_users

        return mock_service

    def test_labels_existing_messages(self, tmp_path):
        """End-to-end: fetches, matches, and labels messages."""
        mock_service = self._build_mock_service(
            messages=[{"id": "msg1"}, {"id": "msg2"}],
            msg_data={
                "msg1": {"domain": "amazon.com", "subject": "Your receipt"},
                "msg2": {"domain": "unknown.com", "subject": "Hello"},
            },
        )
        state_path = str(tmp_path / "state.json")

        with patch("mailgenie.operations.time.sleep"):
            count = run_bulk_cleanup(mock_service, RULES, state_path)

        assert count == 2

        modify_calls = mock_service.users().messages().modify.call_args_list
        assert len(modify_calls) == 2
        assert modify_calls[0][1]["body"] == {"addLabelIds": ["Label_R"]}
        assert modify_calls[1][1]["body"] == {"addLabelIds": ["Label_G"]}

    def test_dry_run_does_not_modify(self, tmp_path):
        """Dry run fetches and matches but does not apply labels."""
        mock_service = self._build_mock_service(
            messages=[{"id": "msg1"}],
            msg_data={"msg1": {"domain": "amazon.com", "subject": "receipt"}},
        )
        state_path = str(tmp_path / "state.json")

        with patch("mailgenie.operations.time.sleep"):
            count = run_bulk_cleanup(mock_service, RULES, state_path, dry_run=True)

        assert count == 1
        mock_service.users().messages().modify.assert_not_called()
        assert not os.path.exists(state_path)

    def test_skips_already_processed(self, tmp_path):
        """Skip messages that are already in the state file."""
        mock_service = self._build_mock_service(
            messages=[{"id": "msg1"}, {"id": "msg2"}],
            msg_data={
                "msg1": {"domain": "amazon.com", "subject": "receipt"},
                "msg2": {"domain": "unknown.com", "subject": "hello"},
            },
        )
        state_path = str(tmp_path / "state.json")
        with open(state_path, "w") as f:
            json.dump(["msg1"], f)

        with patch("mailgenie.operations.time.sleep"):
            count = run_bulk_cleanup(mock_service, RULES, state_path)

        assert count == 1
        assert mock_service.users().messages().modify.call_count == 1

    def test_state_file_saved_after_batch(self, tmp_path):
        """Processed IDs are saved to state file."""
        mock_service = self._build_mock_service(
            messages=[{"id": "msg1"}],
            msg_data={"msg1": {"domain": "amazon.com", "subject": "receipt"}},
        )
        state_path = str(tmp_path / "state.json")

        with patch("mailgenie.operations.time.sleep"):
            run_bulk_cleanup(mock_service, RULES, state_path)

        with open(state_path, "r") as f:
            saved = set(json.load(f))
        assert "msg1" in saved


class TestBuildFilterQuery:
    """Tests for building Gmail filter query strings."""

    def test_domain_only(self):
        rule = {
            "label": "Receipts",
            "domains": ["amazon.com", "stripe.com"],
            "subject_keywords": [],
            "match_mode": "any",
        }
        result = build_filter_query(rule)
        assert result == "(from:amazon.com OR from:stripe.com)"

    def test_keywords_only(self):
        rule = {
            "label": "Promotions",
            "domains": [],
            "subject_keywords": ["sale", "discount"],
            "match_mode": "any",
        }
        result = build_filter_query(rule)
        assert result == "(subject:sale OR subject:discount)"

    def test_domain_and_keywords_any_mode(self):
        rule = {
            "label": "Receipts",
            "domains": ["amazon.com"],
            "subject_keywords": ["invoice", "receipt"],
            "match_mode": "any",
        }
        result = build_filter_query(rule)
        assert result == "(from:amazon.com) OR (subject:invoice OR subject:receipt)"

    def test_domain_and_keywords_all_mode(self):
        rule = {
            "label": "Work",
            "domains": ["company.com"],
            "subject_keywords": ["urgent"],
            "match_mode": "all",
        }
        result = build_filter_query(rule)
        assert result == "(from:company.com) AND (subject:urgent)"

    def test_empty_rule_returns_empty(self):
        rule = {
            "label": "Empty",
            "domains": [],
            "subject_keywords": [],
            "match_mode": "any",
        }
        result = build_filter_query(rule)
        assert result == ""


class TestCreateGmailFilter:
    """Tests for creating native Gmail filters."""

    def test_creates_filter_with_query(self):
        mock_service = Mock()
        mock_create = Mock()
        mock_create.execute.return_value = {"id": "Filter_1"}
        mock_filters = Mock()
        mock_filters.create.return_value = mock_create
        mock_settings = Mock()
        mock_settings.filters.return_value = mock_filters
        mock_users = Mock()
        mock_users.settings.return_value = mock_settings
        mock_service.users.return_value = mock_users

        rule = {
            "label": "Receipts",
            "domains": ["amazon.com"],
            "subject_keywords": [],
            "match_mode": "any",
        }

        result = create_gmail_filter(mock_service, rule, "Label_R")

        assert result == {"id": "Filter_1"}
        mock_filters.create.assert_called_once()
        call_kwargs = mock_filters.create.call_args[1]
        assert call_kwargs["body"]["criteria"]["query"] == "(from:amazon.com)"
        assert call_kwargs["body"]["action"]["addLabelIds"] == ["Label_R"]

    def test_empty_query_returns_none(self):
        mock_service = Mock()
        rule = {
            "label": "Empty",
            "domains": [],
            "subject_keywords": [],
            "match_mode": "any",
        }

        result = create_gmail_filter(mock_service, rule, "Label_X")

        assert result is None


class TestRunFilterSetup:
    """Tests for filter setup orchestration."""

    def test_creates_filters_for_all_rules(self):
        mock_service = Mock()

        mock_label_list = Mock()
        mock_label_list.execute.return_value = {
            "labels": [
                {"id": "Label_R", "name": "Receipts"},
                {"id": "Label_N", "name": "Newsletters"},
            ]
        }
        mock_labels = Mock()
        mock_labels.list.return_value = mock_label_list

        mock_filter_create = Mock()
        mock_filter_create.execute.return_value = {"id": "Filter_1"}
        mock_filters = Mock()
        mock_filters.create.return_value = mock_filter_create
        mock_settings = Mock()
        mock_settings.filters.return_value = mock_filters
        mock_users = Mock()
        mock_users.labels.return_value = mock_labels
        mock_users.settings.return_value = mock_settings
        mock_service.users.return_value = mock_users

        test_rules = [
            {
                "label": "Receipts",
                "domains": ["amazon.com"],
                "subject_keywords": [],
                "match_mode": "any",
            },
            {
                "label": "Newsletters",
                "domains": ["substack.com"],
                "subject_keywords": [],
                "match_mode": "any",
            },
        ]

        with patch("mailgenie.operations.time.sleep"):
            run_filter_setup(mock_service, test_rules)

        assert mock_filters.create.call_count == 2


class TestMain:
    """Tests for CLI entry point."""

    @patch("mailgenie.cli.os.path.exists", return_value=False)
    @patch("mailgenie.cli.authenticate")
    @patch("mailgenie.cli.run_bulk_cleanup")
    @patch("mailgenie.cli.run_filter_setup")
    def test_cleanup_flag_runs_bulk_cleanup(
        self, mock_filter_setup, mock_cleanup, mock_auth, mock_exists
    ):
        mock_service = Mock()
        mock_auth.return_value = mock_service

        with patch("sys.argv", ["mailgenie.py", "--cleanup"]):
            main()

        mock_auth.assert_called_once_with("credentials.json", "token.json")
        mock_cleanup.assert_called_once_with(
            mock_service, RULES, "processed_state.json", dry_run=False, matcher=None
        )
        mock_filter_setup.assert_not_called()

    @patch("mailgenie.cli.os.path.exists", return_value=False)
    @patch("mailgenie.cli.authenticate")
    @patch("mailgenie.cli.run_bulk_cleanup")
    @patch("mailgenie.cli.run_filter_setup")
    def test_setup_filters_flag_runs_filter_setup(
        self, mock_filter_setup, mock_cleanup, mock_auth, mock_exists
    ):
        mock_service = Mock()
        mock_auth.return_value = mock_service

        with patch("sys.argv", ["mailgenie.py", "--setup-filters"]):
            main()

        mock_auth.assert_called_once()
        mock_cleanup.assert_not_called()
        mock_filter_setup.assert_called_once_with(mock_service, RULES)

    @patch("mailgenie.cli.os.path.exists", return_value=False)
    @patch("mailgenie.cli.authenticate")
    @patch("mailgenie.cli.run_bulk_cleanup")
    @patch("mailgenie.cli.run_filter_setup")
    def test_both_flags_runs_both(
        self, mock_filter_setup, mock_cleanup, mock_auth, mock_exists
    ):
        mock_service = Mock()
        mock_auth.return_value = mock_service

        with patch(
            "sys.argv",
            ["mailgenie.py", "--cleanup", "--setup-filters"],
        ):
            main()

        mock_cleanup.assert_called_once()
        mock_filter_setup.assert_called_once()

    @patch("mailgenie.cli.os.path.exists", return_value=False)
    @patch("mailgenie.cli.authenticate")
    @patch("mailgenie.cli.run_bulk_cleanup")
    def test_dry_run_passed_to_cleanup(self, mock_cleanup, mock_auth, mock_exists):
        mock_service = Mock()
        mock_auth.return_value = mock_service

        with patch(
            "sys.argv",
            ["mailgenie.py", "--cleanup", "--dry-run"],
        ):
            main()

        mock_cleanup.assert_called_once_with(
            mock_service, RULES, "processed_state.json", dry_run=True, matcher=None
        )

    @patch("mailgenie.cli.authenticate")
    def test_no_flags_prints_help(self, mock_auth):
        with patch("sys.argv", ["mailgenie.py"]):
            with pytest.raises(SystemExit) as exc_info:
                main()

        assert exc_info.value.code == 1
        mock_auth.assert_not_called()

    @patch("mailgenie.cli.os.path.exists", return_value=False)
    @patch("mailgenie.cli.authenticate")
    @patch("mailgenie.cli.run_bulk_cleanup")
    def test_custom_paths(self, mock_cleanup, mock_auth, mock_exists):
        mock_service = Mock()
        mock_auth.return_value = mock_service

        with patch(
            "sys.argv",
            [
                "mailgenie.py",
                "--cleanup",
                "--credentials",
                "/path/creds.json",
                "--token",
                "/path/token.json",
                "--state",
                "/path/state.json",
            ],
        ):
            main()

        mock_auth.assert_called_once_with("/path/creds.json", "/path/token.json")
        mock_cleanup.assert_called_once_with(
            mock_service, RULES, "/path/state.json", dry_run=False, matcher=None
        )


class TestFetchAllMessages:
    """Tests for fetching all messages (not just inbox)."""

    def test_fetches_messages_without_query(self):
        mock_service = Mock()
        mock_list = Mock()
        mock_list.execute.return_value = {
            "messages": [{"id": "msg1"}, {"id": "msg2"}],
            "nextPageToken": None,
        }
        mock_messages = Mock()
        mock_messages.list.return_value = mock_list
        mock_users = Mock()
        mock_users.messages.return_value = mock_messages
        mock_service.users.return_value = mock_users

        result, next_token = fetch_all_messages(mock_service, max_results=100)

        assert len(result) == 2
        assert next_token is None
        call_kwargs = mock_messages.list.call_args[1]
        assert call_kwargs["q"] == ""
        assert call_kwargs["userId"] == "me"
        assert call_kwargs["maxResults"] == 100

    def test_returns_next_page_token(self):
        mock_service = Mock()
        mock_list = Mock()
        mock_list.execute.return_value = {
            "messages": [{"id": "msg1"}],
            "nextPageToken": "token456",
        }
        mock_messages = Mock()
        mock_messages.list.return_value = mock_list
        mock_users = Mock()
        mock_users.messages.return_value = mock_messages
        mock_service.users.return_value = mock_users

        result, next_token = fetch_all_messages(mock_service, page_token="token123")

        assert next_token == "token456"


class TestAggregateDomains:
    """Tests for aggregating email data by domain."""

    def test_groups_by_domain(self):
        email_data = [
            {"domain": "amazon.com", "subject": "Order 123"},
            {"domain": "amazon.com", "subject": "Receipt"},
            {"domain": "substack.com", "subject": "Weekly digest"},
        ]
        result = aggregate_domains(email_data)

        assert result["amazon.com"]["count"] == 2
        assert "Order 123" in result["amazon.com"]["subjects"]
        assert "Receipt" in result["amazon.com"]["subjects"]
        assert result["substack.com"]["count"] == 1

    def test_limits_sample_subjects(self):
        email_data = [
            {"domain": "amazon.com", "subject": f"Order {i}"}
            for i in range(10)
        ]
        result = aggregate_domains(email_data, max_subjects=5)

        assert result["amazon.com"]["count"] == 10
        assert len(result["amazon.com"]["subjects"]) == 5

    def test_empty_input(self):
        assert aggregate_domains([]) == {}


class TestChunkDomains:
    """Tests for chunking domain data."""

    def test_chunks_correctly(self):
        domain_data = {f"domain{i}.com": {"count": i} for i in range(10)}
        chunks = chunk_domains(domain_data, chunk_size=3)

        assert len(chunks) == 4
        assert len(chunks[0]) == 3
        assert len(chunks[-1]) == 1

    def test_single_chunk(self):
        domain_data = {"a.com": {"count": 1}}
        chunks = chunk_domains(domain_data, chunk_size=10)

        assert len(chunks) == 1
        assert len(chunks[0]) == 1

    def test_empty(self):
        assert chunk_domains({}, chunk_size=5) == []


class TestBuildCategorizationPrompt:
    """Tests for building LLM prompts."""

    def test_includes_domain_data(self):
        chunk = {
            "amazon.com": {"count": 5, "subjects": ["Order", "Receipt"]},
            "substack.com": {"count": 2, "subjects": ["Digest"]},
        }
        prompt = build_categorization_prompt(chunk)

        assert "amazon.com" in prompt
        assert "5 emails" in prompt
        assert "Order" in prompt
        assert "substack.com" in prompt
        assert "json" in prompt.lower()

    def test_empty_chunk(self):
        prompt = build_categorization_prompt({})
        assert "No domains" in prompt or prompt == ""


class TestGetLLMClient:
    """Tests for LLM client initialization."""

    def test_raises_without_api_key(self):
        with patch.dict(os.environ, {}, clear=True):
            with patch("mailgenie.analysis._llm_client", None):
                with pytest.raises(RuntimeError):
                    get_llm_client()

    def test_uses_base_url_when_set(self):
        with patch.dict(
            os.environ,
            {"OPENAI_API_KEY": "test-key", "OPENAI_BASE_URL": "https://custom.api/v1"},
            clear=True,
        ):
            with patch("mailgenie.analysis._llm_client", None):
                with patch("mailgenie.analysis.OpenAI") as mock_openai:
                    mock_client = Mock()
                    mock_openai.return_value = mock_client
                    client = get_llm_client()
                    assert client is mock_client
                    mock_openai.assert_called_once_with(
                        api_key="test-key", base_url="https://custom.api/v1"
                    )


class TestCallLLM:
    """Tests for LLM API calls via OpenAI SDK."""

    def test_calls_chat_completions(self):
        mock_client = Mock()
        mock_response = Mock()
        mock_response.choices = [Mock(message=Mock(content='{"categories": []}'))]
        mock_client.chat.completions.create.return_value = mock_response

        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}, clear=True):
            with patch("mailgenie.analysis._llm_client", mock_client):
                result = call_llm([{"role": "user", "content": "test"}])

        assert result == '{"categories": []}'
        mock_client.chat.completions.create.assert_called_once()

    def test_uses_model_from_env(self):
        mock_client = Mock()
        mock_response = Mock()
        mock_response.choices = [Mock(message=Mock(content='{}'))]
        mock_client.chat.completions.create.return_value = mock_response

        with patch.dict(
            os.environ,
            {"OPENAI_API_KEY": "test-key", "OPENAI_MODEL": "gpt-4o-mini"},
            clear=True,
        ):
            with patch("mailgenie.analysis._llm_client", mock_client):
                call_llm([{"role": "user", "content": "test"}])

        call_kwargs = mock_client.chat.completions.create.call_args[1]
        assert call_kwargs["model"] == "gpt-4o-mini"


class TestCategorizeDomains:
    """Tests for domain categorization orchestration."""

    @patch("mailgenie.analysis.call_llm")
    @patch("mailgenie.analysis.time.sleep")
    def test_processes_all_chunks(self, mock_sleep, mock_call):
        mock_call.return_value = '{"categories": [{"name": "Shopping", "domains": ["amazon.com"], "keywords": ["order"]}]}'

        domain_data = {
            "amazon.com": {"count": 5, "subjects": ["Order"]},
            "substack.com": {"count": 2, "subjects": ["Digest"]},
        }
        result = categorize_domains(domain_data, chunk_size=1)

        assert mock_call.call_count == 2
        assert len(result) == 2
        assert result[0]["name"] == "Shopping"


class TestConsolidateCategories:
    """Tests for merging similar category names."""

    def test_exact_duplicates_merged(self):
        results = [
            {"name": "Newsletters", "domains": ["a.com"], "keywords": ["digest"]},
            {"name": "Newsletters", "domains": ["b.com"], "keywords": ["weekly"]},
        ]
        consolidated = consolidate_categories(results)

        assert len(consolidated) == 1
        assert "a.com" in consolidated[0]["domains"]
        assert "b.com" in consolidated[0]["domains"]

    def test_similar_names_merged(self):
        results = [
            {"name": "Receipt", "domains": ["a.com"], "keywords": []},
            {"name": "Receipts", "domains": ["b.com"], "keywords": []},
        ]
        consolidated = consolidate_categories(results)

        assert len(consolidated) == 1
        assert "a.com" in consolidated[0]["domains"]
        assert "b.com" in consolidated[0]["domains"]

    def test_different_names_kept(self):
        results = [
            {"name": "Newsletters", "domains": ["a.com"], "keywords": []},
            {"name": "Receipts", "domains": ["b.com"], "keywords": []},
        ]
        consolidated = consolidate_categories(results)

        assert len(consolidated) == 2


class TestGenerateRules:
    """Tests for converting categories to RULES format."""

    def test_converts_to_rules(self):
        categories = [
            {"name": "Receipts", "domains": ["amazon.com", "stripe.com"], "keywords": ["invoice", "receipt"]},
            {"name": "Newsletters", "domains": ["substack.com"], "keywords": ["digest"]},
        ]
        rules = generate_rules(categories)

        assert len(rules) == 2
        assert rules[0]["label"] == "Receipts"
        assert rules[0]["domains"] == ["amazon.com", "stripe.com"]
        assert rules[0]["subject_keywords"] == ["invoice", "receipt"]
        assert rules[0]["match_mode"] == "any"
        assert rules[1]["label"] == "Newsletters"

    def test_empty_categories(self):
        assert generate_rules([]) == []


class TestRunRelabel:
    """Tests for re-evaluating and fixing mislabeled emails."""

    def test_fixes_mismatched_label(self):
        """Email labeled 'Security' from leetcode.com gets relabeled to 'Jobs'."""
        mock_service = Mock()

        # Label mapping
        mock_label_list = Mock()
        mock_label_list.execute.return_value = {
            "labels": [
                {"id": "L_Sec", "name": "Security"},
                {"id": "L_Jobs", "name": "Jobs"},
                {"id": "L_Gen", "name": "General"},
            ]
        }
        mock_labels = Mock()
        mock_labels.list.return_value = mock_label_list
        mock_users = Mock()
        mock_users.labels.return_value = mock_labels
        mock_service.users.return_value = mock_users

        # Email currently labeled Security, from leetcode.com
        mock_msg_get = Mock()
        mock_msg_get.execute.return_value = {
            "labelIds": ["L_Sec"],
            "payload": {
                "headers": [
                    {"name": "From", "value": "noreply@leetcode.com"},
                    {"name": "Subject", "value": "Daily Challenge"},
                ]
            },
        }
        mock_messages = Mock()
        mock_messages.get.return_value = mock_msg_get
        mock_messages.list.return_value = Mock(execute=Mock(return_value={
            "messages": [{"id": "msg1"}],
            "nextPageToken": None,
        }))
        mock_users.messages.return_value = mock_messages

        rules = [
            {"label": "Jobs", "domains": ["leetcode.com"], "subject_keywords": [], "match_mode": "any"},
            {"label": "Security", "domains": ["bank.com"], "subject_keywords": [], "match_mode": "any"},
        ]

        with patch("mailgenie.operations.time.sleep"):
            run_relabel(mock_service, rules)

        # Should remove Security label and add Jobs label
        modify_call = mock_messages.modify.call_args[1]
        assert modify_call["body"]["removeLabelIds"] == ["L_Sec"]
        assert modify_call["body"]["addLabelIds"] == ["L_Jobs"]

    def test_skips_correctly_labeled(self):
        """Email already correctly labeled is not touched."""
        mock_service = Mock()

        mock_label_list = Mock()
        mock_label_list.execute.return_value = {
            "labels": [
                {"id": "L_Jobs", "name": "Jobs"},
                {"id": "L_Gen", "name": "General"},
            ]
        }
        mock_labels = Mock()
        mock_labels.list.return_value = mock_label_list
        mock_users = Mock()
        mock_users.labels.return_value = mock_labels
        mock_service.users.return_value = mock_users

        mock_msg_get = Mock()
        mock_msg_get.execute.return_value = {
            "labelIds": ["L_Jobs"],
            "payload": {
                "headers": [
                    {"name": "From", "value": "noreply@leetcode.com"},
                    {"name": "Subject", "value": "Daily Challenge"},
                ]
            },
        }
        mock_messages = Mock()
        mock_messages.get.return_value = mock_msg_get
        mock_messages.list.return_value = Mock(execute=Mock(return_value={
            "messages": [{"id": "msg1"}],
            "nextPageToken": None,
        }))
        mock_users.messages.return_value = mock_messages

        rules = [
            {"label": "Jobs", "domains": ["leetcode.com"], "subject_keywords": [], "match_mode": "any"},
        ]

        with patch("mailgenie.operations.time.sleep"):
            run_relabel(mock_service, rules)

        mock_messages.modify.assert_not_called()

    def test_dry_run_does_not_modify(self):
        """Dry run shows changes but does not call modify."""
        mock_service = Mock()

        mock_label_list = Mock()
        mock_label_list.execute.return_value = {
            "labels": [
                {"id": "L_Sec", "name": "Security"},
                {"id": "L_Jobs", "name": "Jobs"},
                {"id": "L_Gen", "name": "General"},
            ]
        }
        mock_labels = Mock()
        mock_labels.list.return_value = mock_label_list
        mock_users = Mock()
        mock_users.labels.return_value = mock_labels
        mock_service.users.return_value = mock_users

        mock_msg_get = Mock()
        mock_msg_get.execute.return_value = {
            "labelIds": ["L_Sec"],
            "payload": {
                "headers": [
                    {"name": "From", "value": "noreply@leetcode.com"},
                    {"name": "Subject", "value": "Daily Challenge"},
                ]
            },
        }
        mock_messages = Mock()
        mock_messages.get.return_value = mock_msg_get
        mock_messages.list.return_value = Mock(execute=Mock(return_value={
            "messages": [{"id": "msg1"}],
            "nextPageToken": None,
        }))
        mock_users.messages.return_value = mock_messages

        rules = [
            {"label": "Jobs", "domains": ["leetcode.com"], "subject_keywords": [], "match_mode": "any"},
            {"label": "Security", "domains": ["bank.com"], "subject_keywords": [], "match_mode": "any"},
        ]

        with patch("mailgenie.operations.time.sleep"):
            run_relabel(mock_service, rules, dry_run=True)

        mock_messages.modify.assert_not_called()

    def test_relabel_with_label_filter(self):
        """Only emails with the specified label are evaluated."""
        mock_service = Mock()

        mock_label_list = Mock()
        mock_label_list.execute.return_value = {
            "labels": [
                {"id": "L_Jobs", "name": "Jobs"},
                {"id": "L_Sec", "name": "Security"},
                {"id": "L_Gen", "name": "General"},
            ]
        }
        mock_labels = Mock()
        mock_labels.list.return_value = mock_label_list
        mock_users = Mock()
        mock_users.labels.return_value = mock_labels
        mock_service.users.return_value = mock_users

        mock_msg_get = Mock()
        mock_msg_get.execute.return_value = {
            "labelIds": ["L_Sec"],
            "payload": {
                "headers": [
                    {"name": "From", "value": "noreply@bank.com"},
                    {"name": "Subject", "value": "Suspicious login attempt"},
                ]
            },
        }
        mock_messages = Mock()
        mock_messages.get.return_value = mock_msg_get
        mock_msg_list = Mock()
        mock_msg_list.execute.return_value = {
            "messages": [{"id": "msg1"}],
            "nextPageToken": None,
        }
        mock_messages.list.return_value = mock_msg_list
        mock_users.messages.return_value = mock_messages

        rules = [
            {"label": "Security", "domains": ["bank.com"], "subject_keywords": ["login"], "match_mode": "any"},
        ]

        with patch("mailgenie.operations.time.sleep"):
            run_relabel(mock_service, rules, label_filter="Security")

        # list() should have been called with q="label:Security"
        list_kwargs = mock_messages.list.call_args[1]
        assert list_kwargs["q"] == "label:Security"

    def test_relabel_bad_label_filter(self):
        """Invalid label_filter shows error and returns early."""
        mock_service = Mock()

        mock_label_list = Mock()
        mock_label_list.execute.return_value = {
            "labels": [{"id": "L_Jobs", "name": "Jobs"}]
        }
        mock_labels = Mock()
        mock_labels.list.return_value = mock_label_list
        mock_users = Mock()
        mock_users.labels.return_value = mock_labels
        mock_messages = Mock()
        mock_users.messages.return_value = mock_messages
        mock_service.users.return_value = mock_users

        with patch("mailgenie.operations.time.sleep"):
            run_relabel(mock_service, [], label_filter="NoSuchLabel")

        # Should return early without calling messages().list()
        mock_messages.list.assert_not_called()


class TestTrashMessage:
    """Tests for trashing (soft-deleting) messages."""

    def test_trashes_message(self):
        mock_service = Mock()
        mock_trash = Mock()
        mock_trash.execute.return_value = {}
        mock_messages = Mock()
        mock_messages.trash.return_value = mock_trash
        mock_users = Mock()
        mock_users.messages.return_value = mock_messages
        mock_service.users.return_value = mock_users

        trash_message(mock_service, "msg123")

        mock_messages.trash.assert_called_once_with(userId="me", id="msg123")


class TestFetchMessagesBySender:
    """Tests for fetching messages filtered by sender."""

    def test_fetches_with_sender_query(self):
        mock_service = Mock()
        mock_list = Mock()
        mock_list.execute.return_value = {
            "messages": [{"id": "msg1"}, {"id": "msg2"}],
            "nextPageToken": None,
        }
        mock_messages = Mock()
        mock_messages.list.return_value = mock_list
        mock_users = Mock()
        mock_users.messages.return_value = mock_messages
        mock_service.users.return_value = mock_users

        messages, next_token = fetch_messages_by_sender(mock_service, "amazon.com", max_results=100)

        assert len(messages) == 2
        assert next_token is None
        call_kwargs = mock_messages.list.call_args[1]
        assert "from:amazon.com" in call_kwargs["q"]
        assert call_kwargs["maxResults"] == 100

    def test_returns_next_page_token(self):
        mock_service = Mock()
        mock_list = Mock()
        mock_list.execute.return_value = {
            "messages": [{"id": "msg1"}],
            "nextPageToken": "token789",
        }
        mock_messages = Mock()
        mock_messages.list.return_value = mock_list
        mock_users = Mock()
        mock_users.messages.return_value = mock_messages
        mock_service.users.return_value = mock_users

        messages, next_token = fetch_messages_by_sender(mock_service, "spam.com", page_token="token123")

        assert next_token == "token789"
        call_kwargs = mock_messages.list.call_args[1]
        assert call_kwargs["pageToken"] == "token123"


class TestRunCountBySender:
    """Tests for counting emails grouped by sender."""

    def _make_batch_mock(self, responses):
        """Build a mock batch that calls callbacks with the given responses."""
        mock_batch = Mock()
        callbacks = []

        def mock_add(request, callback):
            callbacks.append(callback)

        def mock_execute():
            for i, cb in enumerate(callbacks):
                cb(f"req_{i}", responses[i], None)

        mock_batch.add = mock_add
        mock_batch.execute = mock_execute
        return mock_batch

    def test_counts_by_domain_sorted(self):
        mock_service = Mock()

        mock_msg_list = Mock()
        mock_msg_list.execute.return_value = {
            "messages": [{"id": "msg1"}, {"id": "msg2"}, {"id": "msg3"}],
            "nextPageToken": None,
        }
        mock_batch = self._make_batch_mock([
            {"payload": {"headers": [{"name": "From", "value": "Amazon <orders@amazon.com>"}]}},
            {"payload": {"headers": [{"name": "From", "value": "noreply@amazon.com"}]}},
            {"payload": {"headers": [{"name": "From", "value": "info@substack.com"}]}},
        ])
        mock_service.new_batch_http_request.return_value = mock_batch

        mock_messages = Mock()
        mock_messages.list.return_value = mock_msg_list
        mock_users = Mock()
        mock_users.messages.return_value = mock_messages
        mock_service.users.return_value = mock_users

        with patch("mailgenie.operations.time.sleep"):
            counts = run_count_by_sender(mock_service, max_results=100)

        assert counts[0] == ("amazon.com", 2)
        assert counts[1] == ("substack.com", 1)

    def test_respects_max_results(self):
        mock_service = Mock()

        mock_msg_list = Mock()
        mock_msg_list.execute.return_value = {
            "messages": [{"id": "msg1"}],
            "nextPageToken": None,
        }
        mock_batch = self._make_batch_mock([
            {"payload": {"headers": [{"name": "From", "value": "sender@test.com"}]}},
        ])
        mock_service.new_batch_http_request.return_value = mock_batch

        mock_messages = Mock()
        mock_messages.list.return_value = mock_msg_list
        mock_users = Mock()
        mock_users.messages.return_value = mock_messages
        mock_service.users.return_value = mock_users

        with patch("mailgenie.operations.time.sleep"):
            counts = run_count_by_sender(mock_service, max_results=2)

        assert len(counts) == 1

    def test_retries_failed_gets(self):
        """Failed sub-requests are retried in subsequent batch rounds."""
        mock_service = Mock()

        mock_msg_list = Mock()
        mock_msg_list.execute.return_value = {
            "messages": [{"id": "a"}, {"id": "b"}],
            "nextPageToken": None,
        }

        # First batch: "a" succeeds, "b" fails
        batch1 = Mock()
        cbs1 = []
        def add1(request, callback=None, request_id=None):
            cbs1.append(callback)
        def exec1():
            cbs1[0]("r0", {"payload": {"headers": [{"name": "From", "value": "x@a.com"}]}}, None)
            cbs1[1]("r1", None, Exception("rate limit"))
        batch1.add = add1
        batch1.execute = exec1

        # Second batch (retry): "b" succeeds
        batch2 = Mock()
        cbs2 = []
        def add2(request, callback=None, request_id=None):
            cbs2.append(callback)
        def exec2():
            cbs2[0]("r0", {"payload": {"headers": [{"name": "From", "value": "y@b.com"}]}}, None)
        batch2.add = add2
        batch2.execute = exec2

        mock_service.new_batch_http_request.side_effect = [batch1, batch2]

        mock_messages = Mock()
        mock_messages.list.return_value = mock_msg_list
        mock_users = Mock()
        mock_users.messages.return_value = mock_messages
        mock_service.users.return_value = mock_users

        with patch("mailgenie.operations.time.sleep"):
            counts = run_count_by_sender(mock_service, max_results=100)

        assert counts == [("a.com", 1), ("b.com", 1)]

    def test_empty_inbox(self):
        mock_service = Mock()
        mock_msg_list = Mock()
        mock_msg_list.execute.return_value = {
            "messages": [],
            "nextPageToken": None,
        }
        mock_messages = Mock()
        mock_messages.list.return_value = mock_msg_list
        mock_users = Mock()
        mock_users.messages.return_value = mock_messages
        mock_service.users.return_value = mock_users

        with patch("mailgenie.operations.time.sleep"):
            counts = run_count_by_sender(mock_service, max_results=100)

        assert counts == []


class TestRunDeleteBySender:
    """Tests for deleting emails from a specific sender."""

    def test_dry_run_previews_without_trashing(self):
        mock_service = Mock()
        mock_msg_list = Mock()
        mock_msg_list.execute.return_value = {
            "messages": [{"id": "msg1"}, {"id": "msg2"}],
            "nextPageToken": None,
        }
        mock_messages = Mock()
        mock_messages.list.return_value = mock_msg_list
        mock_users = Mock()
        mock_users.messages.return_value = mock_messages
        mock_service.users.return_value = mock_users

        with patch("mailgenie.operations.time.sleep"):
            run_delete_by_sender(mock_service, "spam.com", dry_run=True, max_results=500)

        # batch never created in dry-run
        mock_service.new_batch_http_request.assert_not_called()

    def test_trashes_messages_when_confirmed(self, monkeypatch):
        import io
        mock_service = Mock()
        mock_msg_list = Mock()
        mock_msg_list.execute.side_effect = [
            {"messages": [{"id": "msg1"}], "nextPageToken": None},
        ]
        # Build a batch mock that invokes callbacks
        mock_batch = TestRunCountBySender._make_batch_mock(None, [None])
        mock_service.new_batch_http_request.return_value = mock_batch
        mock_messages = Mock()
        mock_messages.list.return_value = mock_msg_list
        mock_messages.trash.return_value = Mock()
        mock_users = Mock()
        mock_users.messages.return_value = mock_messages
        mock_service.users.return_value = mock_users

        monkeypatch.setattr("sys.stdin", io.StringIO("y\n"))
        with patch("mailgenie.operations.time.sleep"):
            run_delete_by_sender(mock_service, "spam.com", dry_run=False, max_results=500)

        mock_messages.trash.assert_called_once_with(userId="me", id="msg1")

    def test_skips_when_user_declines(self, monkeypatch):
        import io
        mock_service = Mock()
        mock_msg_list = Mock()
        mock_msg_list.execute.return_value = {
            "messages": [{"id": "msg1"}],
            "nextPageToken": None,
        }
        mock_messages = Mock()
        mock_messages.list.return_value = mock_msg_list
        mock_users = Mock()
        mock_users.messages.return_value = mock_messages
        mock_service.users.return_value = mock_users

        monkeypatch.setattr("sys.stdin", io.StringIO("n\n"))
        with patch("mailgenie.operations.time.sleep"):
            run_delete_by_sender(mock_service, "spam.com", dry_run=False, max_results=500)

        mock_messages.trash.assert_not_called()

    def test_dry_run_shows_what_would_happen(self, capsys):
        mock_service = Mock()
        mock_msg_list = Mock()
        mock_msg_list.execute.return_value = {
            "messages": [{"id": "msg1"}, {"id": "msg2"}],
            "nextPageToken": None,
        }
        mock_messages = Mock()
        mock_messages.list.return_value = mock_msg_list
        mock_users = Mock()
        mock_users.messages.return_value = mock_messages
        mock_service.users.return_value = mock_users

        with patch("mailgenie.operations.time.sleep"):
            run_delete_by_sender(mock_service, "spam.com", dry_run=True, max_results=500)

        captured = capsys.readouterr()
        assert "would trash 2 emails" in captured.out
        assert "spam.com" in captured.out


class TestCountAndDeleteCLI:
    """Tests for --count and --delete-sender CLI flags."""

    @patch("mailgenie.cli.os.path.exists", return_value=False)
    @patch("mailgenie.cli.authenticate")
    @patch("mailgenie.cli.run_count_by_sender")
    def test_count_flag(self, mock_count, mock_auth, mock_exists):
        mock_service = Mock()
        mock_auth.return_value = mock_service

        with patch("sys.argv", ["mailgenie.py", "--count"]):
            main()

        mock_count.assert_called_once_with(mock_service, max_results=0, top_n=None)

    @patch("mailgenie.cli.os.path.exists", return_value=False)
    @patch("mailgenie.cli.authenticate")
    @patch("mailgenie.cli.run_count_by_sender")
    def test_count_with_sample(self, mock_count, mock_auth, mock_exists):
        mock_service = Mock()
        mock_auth.return_value = mock_service

        with patch("sys.argv", ["mailgenie.py", "--count", "--sample", "200"]):
            main()

        mock_count.assert_called_once_with(mock_service, max_results=200, top_n=None)

    @patch("mailgenie.cli.os.path.exists", return_value=False)
    @patch("mailgenie.cli.authenticate")
    @patch("mailgenie.cli.run_delete_by_sender")
    def test_delete_sender_flag(self, mock_delete, mock_auth, mock_exists):
        mock_service = Mock()
        mock_auth.return_value = mock_service

        with patch("sys.argv", ["mailgenie.py", "--delete-sender", "spam.com"]):
            main()

        mock_delete.assert_called_once_with(
            mock_service, "spam.com", dry_run=False, max_results=0
        )

    @patch("mailgenie.cli.os.path.exists", return_value=False)
    @patch("mailgenie.cli.authenticate")
    @patch("mailgenie.cli.run_delete_by_sender")
    def test_delete_sender_with_dry_run(self, mock_delete, mock_auth, mock_exists):
        mock_service = Mock()
        mock_auth.return_value = mock_service

        with patch("sys.argv", [
            "mailgenie.py", "--delete-sender", "spam.com", "--dry-run"
        ]):
            main()

        mock_delete.assert_called_once_with(
            mock_service, "spam.com", dry_run=True, max_results=0
        )

    @patch("mailgenie.cli.os.path.exists", return_value=False)
    @patch("mailgenie.cli.authenticate")
    @patch("mailgenie.cli.run_delete_by_sender")
    def test_delete_sender_with_sample(self, mock_delete, mock_auth, mock_exists):
        mock_service = Mock()
        mock_auth.return_value = mock_service

        with patch("sys.argv", [
            "mailgenie.py", "--delete-sender", "spam.com", "--sample", "100"
        ]):
            main()

        mock_delete.assert_called_once_with(
            mock_service, "spam.com", dry_run=False, max_results=100
        )


class TestRollupDomain:
    """Tests for domain subdomain rollup."""

    def test_two_part_domain_unchanged(self):
        assert _rollup_domain("glassdoor.com") == "glassdoor.com"

    def test_subdomain_rolls_up(self):
        assert _rollup_domain("mail.glassdoor.com") == "glassdoor.com"
        assert _rollup_domain("email.glassdoor.com") == "glassdoor.com"

    def test_deep_subdomain_rolls_up(self):
        assert _rollup_domain("alerts.mail.glassdoor.com") == "glassdoor.com"

    def test_compound_tld_preserved(self):
        assert _rollup_domain("example.co.uk") == "example.co.uk"
        assert _rollup_domain("mail.example.co.uk") == "example.co.uk"
        assert _rollup_domain("example.com.au") == "example.com.au"

    def test_single_part_passthrough(self):
        assert _rollup_domain("localhost") == "localhost"


class TestLLMMatcher:
    """Tests for LLM-based email classification."""

    def test_build_categories_text(self):
        rules = [
            {"label": "Receipts", "domains": ["amazon.com"], "subject_keywords": ["invoice"], "match_mode": "any"},
        ]
        matcher = LLMMatcher(rules)
        text = matcher._build_categories_text()
        assert "Receipts" in text
        assert "amazon.com" in text
        assert "invoice" in text

    def test_build_categories_text_includes_all_rules(self):
        rules = [
            {"label": "Receipts", "domains": ["amazon.com"], "subject_keywords": ["invoice"], "match_mode": "any"},
            {"label": "Social", "domains": ["twitter.com"], "subject_keywords": ["notification"], "match_mode": "any"},
        ]
        matcher = LLMMatcher(rules)
        text = matcher._build_categories_text()
        assert "Receipts" in text
        assert "Social" in text
        assert "twitter.com" in text

    @patch("mailgenie.analysis.get_llm_client")
    def test_batch_match_returns_labels(self, mock_get_client):
        mock_client = Mock()
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = '{"results": ["Receipts"]}'
        mock_client.chat.completions.create.return_value = mock_response
        mock_get_client.return_value = mock_client

        rules = [
            {"label": "Receipts", "domains": ["amazon.com"], "subject_keywords": ["invoice"], "match_mode": "any"},
        ]
        matcher = LLMMatcher(rules)
        results = matcher.batch_match([("amazon.com", "Your invoice")])
        assert results == ["Receipts"]

    @patch("mailgenie.analysis.get_llm_client")
    def test_batch_match_rejects_invalid_label(self, mock_get_client):
        mock_client = Mock()
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = '{"results": ["FakeLabel"]}'
        mock_client.chat.completions.create.return_value = mock_response
        mock_get_client.return_value = mock_client

        rules = [
            {"label": "Receipts", "domains": ["amazon.com"], "subject_keywords": ["invoice"], "match_mode": "any"},
        ]
        matcher = LLMMatcher(rules)
        results = matcher.batch_match([("amazon.com", "Test")])
        assert results == [None]

    @patch("mailgenie.analysis.get_llm_client")
    def test_match_delegates_to_batch_match(self, mock_get_client):
        mock_client = Mock()
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = '{"results": ["Receipts"]}'
        mock_client.chat.completions.create.return_value = mock_response
        mock_get_client.return_value = mock_client

        rules = [
            {"label": "Receipts", "domains": ["amazon.com"], "subject_keywords": ["invoice"], "match_mode": "any"},
        ]
        matcher = LLMMatcher(rules)
        result = matcher.match("amazon.com", "Your invoice")
        assert result == "Receipts"

    @patch("mailgenie.analysis.get_llm_client")
    def test_batch_match_general_for_unmatched(self, mock_get_client):
        mock_client = Mock()
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = '{"results": ["General"]}'
        mock_client.chat.completions.create.return_value = mock_response
        mock_get_client.return_value = mock_client

        rules = [
            {"label": "Receipts", "domains": ["amazon.com"], "subject_keywords": ["invoice"], "match_mode": "any"},
        ]
        matcher = LLMMatcher(rules)
        results = matcher.batch_match([("random.com", "Hello")])
        assert results == ["General"]

    @patch("mailgenie.analysis.get_llm_client")
    def test_batch_match_handles_malformed_json(self, mock_get_client):
        mock_client = Mock()
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = 'not json at all'
        mock_client.chat.completions.create.return_value = mock_response
        mock_get_client.return_value = mock_client

        rules = [
            {"label": "Receipts", "domains": ["amazon.com"], "subject_keywords": ["invoice"], "match_mode": "any"},
        ]
        matcher = LLMMatcher(rules)
        results = matcher.batch_match([("amazon.com", "Test")])
        assert results == [None]
