# MailGenie

Your wish is my command — organize Gmail with smart categorization.

## Features

- **Bulk cleanup** — Labels all unlabeled emails in your inbox based on rules
- **LLM-powered analysis** (`--analyze`) — Automatically discovers categories by analyzing your email history
- **Native Gmail filters** — Creates filters so future emails are auto-organized
- **Embedding-based matching** (`--method embedding`) — Uses local sentence-transformer models for semantic similarity instead of regex
- **LLM-based matching** (`--method llm`) — Uses OpenAI API for accurate classification, handles nuanced content
- **Sender counting** (`--count`) — Shows who sends you the most email, grouped by domain
- **Sender deletion** (`--delete-sender`) — Trashes all emails from a given sender (with confirmation)
- **Re-runnable** — Tracks processed emails so re-runs only handle new messages
- **Dry-run mode** — Preview what would happen without making changes

## Installation

### Global install (recommended)

```bash
# Install pipx once: brew install pipx && pipx ensurepath
cd /path/to/mailgenie
pipx install -e .
```

After that, `mailgenie` is available from any directory.

### Venv install

```bash
cd /path/to/mailgenie
python3 -m venv venv
source venv/bin/activate
pip install -e .
mailgenie --help
```

Command only works while the venv is activated.

## Configuration

### 1. Gmail API Credentials

You need a `credentials.json` file from Google Cloud:

1. Go to [Google Cloud Console](https://console.cloud.google.com/)
2. Create a new project (or use an existing one)
3. Enable the **Gmail API** (APIs & Services > Library > Gmail API > Enable)
4. Go to **Credentials** > **Create Credentials** > **OAuth client ID**
5. Select **Desktop app** as the application type
6. Download the JSON file and rename it to `credentials.json`
7. Place it in the project root directory

On first run, the script will open a browser for OAuth consent. A `token.json` file will be created automatically for subsequent runs.

### 2. LLM Configuration (for `--analyze` mode)

Copy the example file and fill in your values:

```bash
cp .env.example .env
```

Edit `.env`:

```bash
# Required: Your OpenAI-compatible API key
OPENAI_API_KEY=your-key-here

# Optional: Custom base URL for providers like OpenRouter, Ollama, Azure
# OPENAI_BASE_URL=https://openrouter.ai/api/v1

# Optional: Model to use (defaults to gpt-4o)
# OPENAI_MODEL=gpt-4o
```

**Supported providers:**
- **OpenAI** (default): Set `OPENAI_API_KEY` only
- **OpenRouter**: Set `OPENAI_BASE_URL=https://openrouter.ai/api/v1` and use any model like `anthropic/claude-sonnet-4`
- **Ollama** (local): Set `OPENAI_BASE_URL=http://localhost:11434/v1` and model like `llama3.1`
- **Azure OpenAI**: Set `OPENAI_BASE_URL` to your deployment endpoint

## Usage

### Analyze your emails and discover categories (recommended first step)

```bash
source venv/bin/activate

# Analyze up to 1000 emails and let the LLM suggest categories
mailgenie --analyze --sample 1000
```

This will:
1. Fetch your emails from Gmail
2. Extract sender domains and sample subjects
3. Send batched prompts to the LLM (50 domains per batch)
4. Show discovered categories (e.g., "Receipts: 12 domains", "Newsletters: 8 domains")
5. Save rules to `generated_rules.json`
6. Ask if you want to apply them

If you approve, it labels existing emails and creates Gmail filters automatically.

### Run bulk cleanup with built-in rules

```bash
mailgenie --cleanup
```

Labels all unlabeled inbox emails using the hardcoded rules (Receipts, Newsletters, Social, Promotions). Unmatched emails get a "General" label.

### Use semantic embedding matching (instead of regex)

By default, the script uses regex keyword matching. For better accuracy with semantic understanding (e.g., "invoice" and "receipt" are treated as similar), use local embedding models:

```bash
# Install sentence-transformers first (one-time)
pip install sentence-transformers

# Use embedding matching with default model (all-MiniLM-L6-v2, ~80MB)
mailgenie --cleanup --method embedding

# Use a multilingual model for Chinese/mixed-language email
mailgenie --cleanup --method embedding --embedding-model paraphrase-multilingual-MiniLM-L12-v2

# Use a better English model
mailgenie --cleanup --method embedding --embedding-model BAAI/bge-small-en

# Adjust similarity threshold (default 0.4). Lower = more lenient, higher = stricter.
mailgenie --cleanup --method embedding --embedding-threshold 0.5
```

**How it works:** The script embeds each email's `sender_domain + subject` and compares it to pre-computed embeddings for each category. The email is assigned to the closest category if the similarity exceeds the threshold. Otherwise it gets the "General" label.

**Recommended models:**
- `all-MiniLM-L6-v2` — Fast, small (~80MB), English only (default)
- `paraphrase-multilingual-MiniLM-L12-v2` — **Multilingual** (50+ languages including Chinese), ~120MB
- `BAAI/bge-small-en` — Better accuracy for English (~130MB)

If your email contains non-English content (Chinese, Japanese, etc.), you **must** use a multilingual model. English-only models will produce random results for other languages.

Models are downloaded automatically on first use and cached locally.

### Use LLM classification for best accuracy

```bash
# Use OpenAI API to classify emails (requires OPENAI_API_KEY in .env)
mailgenie --cleanup --method llm

# Use a cheaper/faster model
mailgenie --cleanup --method llm --llm-model gpt-4o-mini

# Combine with other operations
mailgenie --relabel --method llm
```

**How it works:** Emails are batched (50 per API call) and sent to the LLM with category descriptions. The LLM classifies each email and returns labels in JSON format. Uses the same `.env` configuration as `--analyze`.

**Cost note:** Each API call costs tokens based on the model used. `gpt-4o-mini` is much cheaper than `gpt-4o` and works well for classification. For large inboxes, consider using `--sample` to limit the number of emails processed.

### Create Gmail filters for future emails

```bash
mailgenie --setup-filters
```

Creates native Gmail filters so incoming emails matching your rules are auto-labeled by Gmail's servers.

### Re-label mislabeled emails

```bash
# Re-evaluate ALL labeled emails against current rules
mailgenie --relabel

# Only re-evaluate emails with a specific label
mailgenie --relabel --relabel-label Security

# Preview without making changes
mailgenie --relabel --relabel-label Security --dry-run
```

Use this after editing your rules or `generated_rules.json` to fix emails that were labeled under old rules.

### Combine operations

```bash
# Full setup: cleanup + create filters
mailgenie --cleanup --setup-filters

# Preview without making changes
mailgenie --cleanup --dry-run

# Re-run cleanup to catch new emails (only processes unlabeled ones)
mailgenie --cleanup

# Apply previously-generated rules (e.g., after re-authenticating)
mailgenie --setup-filters --rules-file generated_rules.json
mailgenie --cleanup --rules-file generated_rules.json
```

### Count emails by sender

```bash
# See who sends you the most email
mailgenie --count

# Analyze more emails (default: 1000)
mailgenie --count --sample 5000
```

This fetches your most recent emails and prints a sorted table showing the sender domain and count.

### Delete all emails from a sender

```bash
# Preview first (always recommended)
mailgenie --delete-sender spammer.com --dry-run

# Trash all emails from a sender (interactive confirmation required)
mailgenie --delete-sender spammer.com

# Limit how many to delete
mailgenie --delete-sender spammer.com --sample 100
```

Emails are moved to Trash (recoverable for 30 days), not permanently deleted.

### All CLI options

```
--cleanup              Run bulk cleanup
--setup-filters        Create Gmail filters
--analyze              Analyze emails and discover categories using LLM
--relabel              Re-evaluate labeled emails and fix mismatches
--relabel-label LABEL  Only re-evaluate emails with a specific label
--sample N             Max emails to process (default: 0 = all).
                       --analyze uses 1000 if --sample is not set.
--rules-file PATH      Load rules from JSON file instead of hardcoded RULES
                       (e.g., generated_rules.json from a previous --analyze run)
--method METHOD        Matching method: regex (default), embedding, or llm
--embedding-model      Sentence-transformers model for embedding method
--embedding-threshold  Minimum cosine similarity for embedding (default: 0.4)
--llm-model MODEL      Model for --method llm (default: OPENAI_MODEL env or gpt-4o)
                       (default: all-MiniLM-L6-v2)
--embedding-threshold  Minimum cosine similarity for embedding (default: 0.4)
--count                Count emails grouped by sender domain
--delete-sender DOMAIN Trash all emails from the given sender domain or email
                       address (requires interactive confirmation)
--dry-run              Preview without making changes
--credentials PATH     Path to credentials.json (default: credentials.json)
--token PATH           Path to token.json (default: token.json)
--state PATH           Path to state file (default: processed_state.json)
```

## How It Works

### Built-in Rules

The script comes with a default set of rules:

| Category | Domains | Subject Keywords |
|----------|---------|------------------|
| Receipts | amazon.com, stripe.com, paypal.com | invoice, receipt, order confirmed, payment |
| Newsletters | substack.com, mailchimp.com | newsletter, weekly, digest |
| Social | twitter.com, facebook.com, linkedin.com | notification, alert, update |
| Promotions | (any) | sale, discount, offer, deal, promo |

Emails that don't match any rule are labeled "General".

### LLM Analysis

When you run `--analyze`, the script:

1. Fetches emails from your Gmail account
2. Groups them by sender domain and collects sample subjects
3. Sends batches of ~50 domains to the LLM with a prompt like:
   > "Categorize these sender domains into logical groups. Here are sample subjects..."
4. The LLM returns JSON with category names, domains, and keywords
5. Similar categories are merged (e.g., "Newsletter" + "Newsletters")
6. Rules are generated and saved to `generated_rules.json`

This is much more accurate than hardcoded rules because it discovers categories based on your actual email patterns.

## Files

| File | Purpose |
|------|---------|
| `organize_gmail.py` | Main script |
| `credentials.json` | Gmail OAuth credentials (you provide) |
| `token.json` | Gmail OAuth token (auto-generated) |
| `processed_state.json` | Tracks processed message IDs (auto-generated) |
| `generated_rules.json` | LLM-discovered rules (auto-generated) |
| `.env` | LLM API configuration (you create from `.env.example`) |

## Safety

- **`--delete-sender` moves to Trash** — not permanently deleted, recoverable for 30 days
- **All other operations only add labels** — never modify email content or remove emails
- **Never archives emails** — labeled emails stay in the inbox
- **Dry-run mode** available to preview changes
- Uses OAuth scopes:
  - `gmail.modify` — for reading, labeling, and trashing emails
  - `gmail.settings.basic` — for creating Gmail filters
- `.env` file is gitignored to prevent committing your API key
- `token.json` has restricted file permissions (`0o600`)

## Troubleshooting

**"Error: Set OPENAI_API_KEY in your .env file"**
- Create a `.env` file and add `OPENAI_API_KEY=your-key`
- The `.env` file overrides existing environment variables (e.g., from `.zshrc`)

**".env not being read / wrong API key used"**
- Check that `.env` is in the project root directory (same folder as `organize_gmail.py`)
- The script uses `load_dotenv(override=True)` so `.env` values take precedence over shell env vars

**"ModuleNotFoundError: No module named 'openai'"**
- Make sure your virtual environment is activated: `source venv/bin/activate`
- Re-install dependencies: `pip install -r requirements-dev.txt`

**Labels were created but no filters appear in Gmail Settings**
- This usually means your `token.json` was issued before `gmail.settings.basic` scope was added
- Fix: delete `token.json` and re-authenticate:
  ```bash
  rm token.json
  mailgenie --setup-filters --rules-file generated_rules.json
  ```
- The OAuth consent screen will show the new scope; approve it

**"Authorized user info was not in the expected format"**
- Your `token.json` is malformed (likely from an interrupted first run)
- The script will auto-delete it and start fresh on the next run

**"sentence-transformers is required for embedding matching"**
- Install it: `pip install sentence-transformers`
- This is only needed if you use `--method embedding`. Regex mode works without it.

**"Cannot install sentence-transformers" / "No matching distribution found for torch"**
- This happens on **Intel Macs (x86_64) running Python 3.13+**. PyTorch (required by sentence-transformers) no longer provides prebuilt wheels for macOS Intel.
- **Options:**
  1. Use Python 3.12 instead (create a new venv with `python3.12 -m venv venv`)
  2. Use an Apple Silicon Mac (M1/M2/M3)
  3. Use regex mode instead (`--method regex`, the default) — it doesn't need sentence-transformers
  4. Install PyTorch from conda: `conda install pytorch` then `pip install sentence-transformers`

**OAuth consent screen appears every time**
- Check that `token.json` exists in the project directory
- Ensure the file has write permissions

**Rate limit errors**
- The script adds delays between API calls (0.1s for labeling, 0.5s for filters)
- For very large inboxes, reduce `--sample` or run in multiple sessions

**Embedding model download is slow on first run**
- Models download once and are cached in `~/.cache/torch/sentence_transformers/`
- `all-MiniLM-L6-v2` is ~80MB, `BAAI/bge-small-en` is ~130MB

## Development

```bash
# Install with dev dependencies
source venv/bin/activate
pip install -e ".[embedding]"
pip install pytest

# Run tests
pytest tests/ -v

# Run specific test
pytest tests/test_organize_gmail.py::TestMatchMessage -v
```
