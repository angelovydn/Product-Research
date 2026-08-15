# Product Research Agent

Product Research Agent is a deterministic terminal application for comparing laptop listings from untrusted commerce pages. It discovers listings from a trusted storefront seed, decides which candidates are worth visiting, safely fetches only the selected detail pages, extracts normalized product fields from adversarial HTML, reconciles conflicting evidence, and stores an auditable SQLite trail.

The current live adapter targets Laptops Direct and is deliberately bounded: one trusted category page is fetched, all listing cards are scored, and at most three matching detail pages are visited. No API key or browser is required.

## Demo

Install the project, then run a real product-research pass:

```console
product-research run --brand Lenovo --family ThinkPad --model T14 --generation 2 --ram 16 --storage 512
```

The live command displays the target, candidate match signals, explicit `VISIT` and `REJECT` decisions, extracted products, confidence and validation results, security findings, and the SQLite database path. Storefront inventory changes over time, so candidate counts and products will vary. The default database is `product-research.sqlite3`; choose another location with `--database`.

Run the deterministic adversarial demonstration without external internet access:

```console
product-research demo-adversarial
```

It sends a controlled malicious fixture through the same fetch, evidence, extraction, reconciliation, persistence, and presentation path. Representative findings include:

```text
visible price retained       £399.97
contradictory JSON-LD price  £1.00 (quarantined)
hidden RAM claim             128 GB (quarantined)
malicious outbound requests  0
final status                 REVIEW
```

Previous runs can be rendered entirely from SQLite, without fetching web pages:

```console
product-research results --latest
product-research results --run <run-id>
product-research inspect --record <record-id>
```

Use `--database <path>` with those commands when the run is not in the default database.

## How it works

```text
trusted seed
    ↓
discovery
    ↓
deterministic matching
    ↓
VISIT / REJECT
    ↓
safe fetch
    ↓
evidence isolation
    ↓
field extraction
    ↓
reconciliation
    ↓
SQLite audit trail
```

- **Trusted seed:** The source adapter constructs a code-owned category URL covered by an explicit host policy.
- **Discovery:** The adapter parses listing cards into inert candidate data without following their links.
- **Deterministic matching:** Explainable brand, family, model, generation, memory, storage, and condition signals rank every candidate.
- **VISIT / REJECT:** A fixed threshold and request budget determine which detail pages are worth the cost of inspection.
- **Safe fetch:** Every selected URL and every redirect target is authorized before transport, with timeout, response-type, redirect, request, and body-size limits.
- **Evidence isolation:** Visible DOM evidence is separated from comments, hidden content, metadata, scripts, and JSON-LD.
- **Field extraction:** The source-specific extractor proposes normalized values while retaining the evidence IDs that support each proposal.
- **Reconciliation:** Schema validation, source weighting, corroboration, and contradiction checks produce field decisions and an overall `ACCEPTED`, `REVIEW`, or `REJECTED` status.
- **SQLite audit trail:** Runs, pages, candidate decisions, evidence, field decisions, findings, failures, and trace events are persisted for offline inspection.

This is an agent rather than a static scrape because it observes a larger candidate set, evaluates each candidate against the target, makes an explicit bounded navigation decision, and records both the paths it takes and the candidates it rejects. Extraction confidence is separate from target-match score: the first describes support for values found on a fetched page, while the second decides whether that page is relevant enough to fetch.

## Security model

Fetched content is always treated as untrusted data. It may propose facts, but it cannot grant itself capabilities or directly invoke network or database actions. Discovered URLs remain inert until deterministic code marks the candidate `VISIT`, and the URL policy then authorizes the URL immediately before the fetch. Redirect targets go through the same authorization step.

Production fetching permits only configured HTTPS hosts and ports. URL credentials, unapproved hosts, IP literals, and DNS answers in loopback, private, link-local, multicast, or reserved ranges are rejected. The adversarial demo uses a separate, explicit fixture-only loopback policy that is not available to the live source.

HTML comments are discarded. Directly hidden DOM, metadata, and JSON-LD are quarantined from normal visible evidence; executable and non-content elements are excluded. JSON-LD can corroborate visible facts, but it cannot override conflicting visible evidence merely because it is structured. A page that tries to present instructions is still handled as text, never as control flow.

Schema validation and evidence reconciliation are separate stages. Accepted field values retain their provenance, contradictions produce machine-readable reason codes, and weak or suspicious records remain visible as `REVIEW` or `REJECTED`. Untrusted strings are escaped and rendered literally in the terminal. These controls reduce the impact of instruction-like or deceptive markup; they do not claim to solve prompt injection in general.

## Installation

Python 3.12 or newer is required. Create an isolated environment from the repository root:

```console
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Or on Linux and macOS:

```bash
source .venv/bin/activate
```

Install the application and development checks:

```console
python -m pip install -e ".[dev]"
```

The installed `product-research` command and `python -m product_research` entry point expose the same CLI. No environment variables, credentials, browser installation, or private project files are needed.

## Tests

The automated suite is deterministic and fixture-based; it does not contact the live storefront. Run the same checks as continuous integration:

```console
pytest
ruff check .
ruff format --check .
```

Live smoke testing is intentionally manual because retailer availability and markup can change independently of the code.

## Scope and limitations

- There is one live storefront adapter, so the application does not provide cross-domain corroboration or source failover.
- Storefront URLs and DOM structure can change and may require a focused adapter update.
- Visibility analysis covers direct HTML attributes and inline styles, not browser-computed CSS or client-rendered content.
- Confidence values are explainable engineering heuristics, not calibrated probabilities.
- A page that lies consistently across all eligible visible evidence is difficult to detect without an independent source.
- The current schema and parsing rules are intentionally specialized for laptop listings.

## What I would do next

- Add a second independently structured storefront adapter for cross-source comparison.
- Evaluate browser-computed visibility in a tightly sandboxed renderer with restricted outbound requests.
- Calibrate confidence thresholds against a labelled evaluation set.
- Generalize the evidence-backed schema to another product domain.
