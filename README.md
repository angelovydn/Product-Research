# product-research

A terminal application for discovering and comparing product listings from untrusted commerce pages.

The project is being built for a structured web-extraction assessment. Its core path is deterministic: candidate pages are discovered from configured storefront searches, scored before visiting, safely fetched, validated against a common product schema and stored with evidence and decision metadata.

## Development setup

```bash
python -m venv .venv
```

Activate the environment, then install the project:

```bash
pip install -e ".[dev]"
```

Run the starter CLI:

```bash
product-research --help
```

Run tests:

```bash
pytest
```

The README will gain concrete run examples and implementation limitations as those capabilities are added.
