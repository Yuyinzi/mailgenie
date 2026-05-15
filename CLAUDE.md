# CLAUDE.md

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
