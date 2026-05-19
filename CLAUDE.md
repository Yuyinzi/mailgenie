# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Python environment

Always use the virtual environment at `venv/`. Activate before running Python:

```bash
source venv/bin/activate
```

Or use the venv Python directly:

```bash
venv/bin/python -m pytest tests/
venv/bin/pip install <package>
```

Never run `pip install` outside the venv. Never install packages globally.

## Architecture

Layered design, bottom-up:

```
config.py          — constants, RULES, SCOPES, load_dotenv
gmail.py           — low-level Gmail API: auth, labels, batch helpers, state
matching.py        — matchers: RegexMatcher, EmbeddingMatcher, LLMMatcher
analysis.py        — LLM-powered rule discovery (--analyze)
operations.py      — orchestration: cleanup, relabel, count, delete, filters
cli.py             — argparse, matcher creation, dispatch
```

## Matchers

All three matchers expose a `match(sender_domain, subject) -> label | None` method. `None` means fall back to the "General" label.

- **RegexMatcher** — keyword + domain matching with word-boundary regex
- **EmbeddingMatcher** — sentence-transformers cosine similarity; requires `pip install sentence-transformers`
- **LLMMatcher** — OpenAI API classification; reuses `get_llm_client()` from analysis.py

`LLMMatcher` additionally exposes `batch_match(emails)` (list of tuples → list of labels). Operations use `hasattr(matcher, 'batch_match')` to batch when available, falling back to per-email `match()`.

## Gmail API patterns

**Auth:** Uses `access_type='offline'` + `prompt='consent'` so `token.json` includes a refresh token. If a token lacks `refresh_token`, it's auto-deleted and re-auth is triggered. Token auto-refreshes silently.

**Rate limits:** 250 quota units/sec, 15,000/min. `messages.get` = 5 units, `messages.trash` = 5 units. Batch sub-requests within a single HTTP call can individually fail with 403 rate limits.

**`_batch_execute_with_retry(batch, max_retries=5)`** in operations.py wraps batch execution with exponential backoff (2s, 4s, 8s...). Trash uses batch size 30; get uses 100.

## Rules format

```python
{
    "label": "Receipts",
    "domains": ["amazon.com", "stripe.com"],
    "subject_keywords": ["invoice", "receipt"],
    "match_mode": "any"  # or "all"
}
```

Rules auto-load from `generated_rules.json` if it exists and `--rules-file` is not set. Built-in `RULES` (4 categories) are the fallback.

## Testing

```bash
venv/bin/python -m pytest tests/ -v          # all tests
venv/bin/python -m pytest tests/ -k TestLLM  # specific test class
```

Mock paths use the `mailgenie.` prefix (the package was renamed from `organize_gmail`). For functions imported locally with `from X import Y`, mock at `X.func` (the definition site), not the call site.

CLI tests `@patch("mailgenie.cli.os.path.exists", return_value=False)` to prevent auto-detection of `generated_rules.json`.

## Dependencies

`numpy<2` is pinned because torch 2.2.2 (last with macOS Intel wheels) is compiled against numpy 1.x. The `embedding` extra installs `sentence-transformers` + `numpy<2`.
