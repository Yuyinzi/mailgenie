# Gmail Organizer — Restructure Design

**Date:** 2026-05-15
**Context:** The current `organize_gmail.py` (954 lines) is a single file with multiple concerns interleaved, making comprehension difficult.

---

## 1. Goal

Split `organize_gmail.py` into a package of small, single-purpose modules. Each module should be understandable without reading the others. No logic changes, no signature changes — purely moving code to the right home.

---

## 2. New Structure

```
organize_gmail/
  __init__.py
  config.py        (~50 lines)  — RULES, DEFAULT_LABEL, SCOPES, load_dotenv()
  matching.py      (~160 lines) — _keyword_matches, match_message, RegexMatcher, EmbeddingMatcher
  gmail.py         (~215 lines) — authenticate, get_or_create_label, _get_label_map,
                                   fetch_unlabeled_messages, apply_label, load/save_processed_ids,
                                   build_filter_query, create_gmail_filter,
                                   extract_sender_domain, extract_subject
  analysis.py      (~290 lines) — fetch_all_messages, aggregate_domains, chunk_domains,
                                   build_categorization_prompt, get_llm_client, call_llm,
                                   categorize_domains, consolidate_categories, generate_rules,
                                   analyze_emails
  operations.py    (~175 lines) — run_bulk_cleanup, run_relabel, run_filter_setup
  cli.py           (~115 lines) — argparse, main()
  __main__.py      (1 line)     — from organize_gmail.cli import main; main()
```

Root-level shim for backward compatibility:

```python
# organize_gmail.py (root, 2 lines)
from organize_gmail.cli import main
main()
```

---

## 3. Module Responsibilities

### config.py
- `load_dotenv(override=True)` — called at import time
- `RULES` — hardcoded default categorization rules (list of dicts)
- `DEFAULT_LABEL` — `"General"`
- `SCOPES` — Gmail API OAuth scopes

### matching.py
- `_keyword_matches(keyword, subject)` — word-boundary keyword matching
- `match_message(sender_domain, subject, rules)` — domain + keyword rule matching
- `RegexMatcher` — class wrapping `match_message` with `match(sender_domain, subject)` interface
- `EmbeddingMatcher` — sentence-transformers based semantic matching with `match(sender_domain, subject)` interface

### gmail.py
- `extract_sender_domain(headers)` / `extract_subject(headers)` — message header parsing
- `authenticate(credentials_path, token_path)` — OAuth 2.0 flow, returns Gmail service
- `get_or_create_label(service, label_name)` — find or create Gmail label
- `_get_label_map(service)` — build name→id and id→name mappings for all Gmail labels
- `fetch_unlabeled_messages(service, processed_ids, page_token)` — fetch unlabeled inbox messages
- `apply_label(service, msg_id, label_id)` — add label to a message
- `load_processed_ids(state_path)` / `save_processed_ids(state_path, processed_ids)` — atomic state persistence
- `build_filter_query(rule)` — build Gmail filter query string from rule
- `create_gmail_filter(service, rule, label_id)` — create native Gmail filter

### analysis.py
- `fetch_all_messages(service, max_results, page_token)` — fetch messages from all mail
- `aggregate_domains(email_data, max_subjects)` — group email data by sender domain
- `chunk_domains(domain_data, chunk_size)` — split domains into LLM-sized batches
- `build_categorization_prompt(domains_chunk)` — build LLM prompt for categorization
- `get_llm_client()` / `call_llm(messages, model)` — OpenAI-compatible LLM client (singleton)
- `categorize_domains(domain_data, chunk_size)` — batch domains through LLM
- `consolidate_categories(results)` — merge similar categories, deduplicate
- `generate_rules(categories)` — convert LLM output to RULES format
- `analyze_emails(service, max_emails)` — full analysis pipeline

### operations.py
- `run_bulk_cleanup(service, rules, state_path, dry_run, matcher)` — label unlabeled inbox emails
- `run_relabel(service, rules, dry_run, matcher)` — re-evaluate already-labeled emails
- `run_filter_setup(service, rules)` — create native Gmail filters for all rules

### cli.py
- `main()` — argparse setup, dispatch to operations or analysis

---

## 4. Dependency Graph

```
config              (leaf — no internal deps)
  ↑
matching            (config.RULES)
gmail               (config.SCOPES)
  ↑       ↑
analysis            (gmail.fetch_all_messages, config for env vars)
operations          (matching + gmail + analysis)
  ↑       ↑
cli                 (wires everything together)
```

No circular dependencies. Each arrow means "imports from."

---

## 5. Entry Point Changes

Before:
```
python organize_gmail.py --cleanup
```

After:
```
python -m organize_gmail --cleanup
```

The root-level `organize_gmail.py` shim preserves backward compatibility with the old command.

---

## 6. parse_pdf.py

Moved to `/Users/littlemay/agents/pdf-parser/` — a separate project with its own `requirements.txt` (pdfplumber, openpyxl). This script is unrelated to Gmail organization and should never have shared the same repo.

---

## 7. Tests

The test file (`tests/test_organize_gmail.py`) will have its imports updated to match the new module paths. For example:

```python
# Before
from organize_gmail import authenticate

# After
from organize_gmail.gmail import authenticate
```

No test logic changes — only import path updates. The test file itself may be split into per-module test files as a follow-up, but that is out of scope for this restructure.

---

## 8. What Does NOT Change

- Function signatures and logic
- Rate limiting behavior (`time.sleep(0.1)`)
- Error handling (existing try/except patterns)
- The `_llm_client` singleton pattern in analysis.py
- `generated_rules.json` output format
- `processed_state.json` format
- CLI flags and behavior
