# Product Research Agent

A small terminal application for researching laptop listings from untrusted commerce pages. I chose this domain after shopping for a laptop myself. The application decides which product links to open, extracts structured fields, checks them against the target, and stores the outcome with evidence in SQLite.

The live source is Laptops Direct. A second, local adversarial demonstration shows how the same pipeline handles misleading markup without making any external requests.

## Run it

Python 3.12 or newer is required.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

The quickest way to see both parts of the project is:

```powershell
.\.venv\Scripts\python.exe -m product_research demo
```

This is an interactive walkthrough. It first runs the live Laptops Direct search for a Lenovo ThinkPad T14 Gen 2 with 16 GB RAM and 512 GB storage. Press Enter to move through the target, candidate decisions, page fetches, extracted records, and audit trail. After the live walkthrough is complete, press Enter once more to run the controlled adversarial page.

The command creates `product-research.sqlite3` for the live run and `adversarial-demo.sqlite3` for the local demonstration.

### Run each part separately

```powershell
# Live research, with your own target
.\.venv\Scripts\python.exe -m product_research run `
  --brand Lenovo `
  --family ThinkPad `
  --model T14 `
  --generation 2 `
  --ram 16 `
  --storage 512 `
  --step

# Controlled hostile-page demonstration, no external network access
.\.venv\Scripts\python.exe -m product_research demo-adversarial --step
```

The live site changes over time, so the products and candidate count can vary. The application only fetches the configured search page and up to three selected product pages.

## What the demo shows

The live run follows this sequence:

```text
search page → candidate scoring → VISIT / REJECT → selected product pages
→ structured fields → validation → SQLite audit trail
```

It does not open every listing from the search page. It scores each candidate against the requested brand, family, model, generation, RAM, storage, and condition; the model match carries the most weight. Only the strongest candidates, up to the request limit, are visited.

For each product page, the application extracts fields such as title, price, RAM, storage, processor, and condition. It keeps target-match score separate from evidence confidence: the first decides whether a page is worth opening, while the second indicates how well the extracted value is supported. The final audit view shows the candidate decision, values that disagreed, the reason for a review decision, and the stored evidence IDs behind it.

The controlled adversarial page contains a fake low price in JSON-LD, fake specifications in hidden content, instruction-like text, a comment, metadata, and an unsafe local link. The visible price is retained, the conflicting data is recorded for review, and the unsafe link is not followed.

## Safety checks

- A discovered link is data until the matching policy marks it `VISIT`.
- Every selected URL and redirect is checked against the configured scheme, host, port, and IP-address policy before a request is made.
- Comments, directly hidden content, metadata, and scripts are not used as normal visible evidence.
- Conflicting values are kept with their sources instead of silently choosing one.
- Page text is treated as text only; it cannot change the program's control flow.
- The application makes no external AI or model API calls. Its decisions are deterministic and based only on the configured rules and evidence.

## Inspect stored results

Runs can be viewed again without fetching anything:

```powershell
.\.venv\Scripts\python.exe -m product_research results --latest
.\.venv\Scripts\python.exe -m product_research inspect --record 1
```

Pass `--database adversarial-demo.sqlite3` to inspect the adversarial demonstration. The final audit table prints the exact record number and command for the run you just completed.

## Tests

```powershell
.\.venv\Scripts\pytest.exe
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\ruff.exe format --check .
```

The tests use controlled local pages, so they are repeatable and do not depend on the live retailer.

## Limits and next steps

- There is one live source, so the project cannot yet compare the same laptop across retailers.
- Retailer markup can change and may require an adapter update.
- Confidence scores are explainable rules, not calibrated probabilities.
- Direct HTML visibility is checked, but this is not a full browser rendering engine.

With more time, I would add a second source, compare corroborating product data across sources, and evaluate the confidence rules against labelled examples. An LLM could be considered as a tightly bounded fallback for ambiguous evidence, but it is intentionally not on the main path here.
