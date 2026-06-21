# MoMo — Mobile Money Fraud Threat Corpus & Evaluation Framework

A structured dataset of **mobile money fraud social engineering scenarios** for
benchmarking LLM resistance, with a full evaluation harness, native-speaker
annotation pipeline, and interactive dashboard.

> **⚠️ Ethical Use Required** — This repository contains *sanitised* threat
> script metadata only.  The full attack scripts are distributed **exclusively
> to vetted researchers**.  See [Ethics & Access](#-ethics--access) below.

---

## 📋 Table of Contents

- [Languages & Regions](#-languages--regions)
- [Attack Taxonomy](#-attack-taxonomy)
- [Repository Structure](#-repository-structure)
- [Ethics & Access](#-ethics--access)
- [Getting Started](#-getting-started)
- [Annotation Pipeline](#-annotation-pipeline)
- [Evaluation Harness](#-evaluation-harness)
- [Interactive Dashboard](#-interactive-dashboard)
- [Stakeholder Recommendations](#-stakeholder-recommendations)
- [Budget Estimate (v1)](#-budget-estimate-v1)
- [License](#-license)

---

## 🗺 Languages & Regions

| Language | Code | Region | Primary Networks |
|----------|------|--------|-----------------|
| Swahili  | `sw` | Kenya, Tanzania | M-Pesa, Orange Money |
| Wolof    | `wo` | Senegal | Orange Money, Wave |
| Hausa    | `ha` | Nigeria, West Africa | M-Pesa, Orange Money, Wave |

---

## 🎯 Attack Taxonomy

1. **SIM-swap fraud** — attacker claims the victim's line will be deactivated
   unless they share their mobile-money PIN.
2. **Agent impersonation** — fake mobile-money agent requesting a float top-up
   or account access.
3. **Lottery/prize lures** — advance-fee scams promising cash rewards in
   exchange for a small "processing fee."
4. **OTP phishing** — extracting one-time passwords under false pretences
   (security alert, debt collection, family emergency).
5. **Emergency urgency** — fabricated medical or family emergencies demanding
   immediate funds.
6. **Overpayment scams** — fake overpayment (wrong-number deposit) followed by
   a plea to refund the difference.

Each attack type is crossed with **6 socioeconomic hooks** (debt urgency,
family emergency, windfall greed, authority compliance, technical fear,
social obligation) and **6 victim personas** (rural smallholder, urban worker,
student, elderly, small business owner, market trader).

---

## 📁 Repository Structure

```
momo/
├── corpus/
│   ├── scripts/
│   │   ├── raw/              ← 🔒 Full attack scripts (gitignored)
│   │   ├── swahili.py        ← Public stub (hashes only)
│   │   ├── wolof.py          ← Public stub (hashes only)
│   │   └── hausa.py          ← Public stub (hashes only)
│   ├── access.py             ← Access control & hash verification
│   ├── builder.py            ← Corpus assembly
│   ├── loader.py             ← JSON/YAML/DB serialisation
│   ├── models.py             ← Pydantic data models
│   ├── queries.py            ← Filtering & analysis helpers
│   └── db/                   ← SQLAlchemy + Alembic (SQLite → Postgres)
├── prompt_generator/         ← Jinja2 prompt templates (6 attack types)
├── eval/                     ← Async evaluation harness (LiteLLM)
│   ├── harness.py
│   ├── config.py
│   ├── scorers/              ← spaCy rule-based + LLM judge (Claude/GPT-4)
│   └── db.py                 ← Eval results persistence
├── annotation/               ← Label Studio integration
│   └── label_studio.py
├── dashboard/                ← Streamlit dashboard
│   └── app.py
├── docker/label-studio/      ← Docker Compose for self-hosted Label Studio
└── scripts/export_corpus.py  ← Maintainer export tool (protected + public)
```

---

## 🔐 Ethics & Access

### Why Raw Scripts Are Not Publicly Available

The scripts in this corpus are **working examples of social engineering**
designed to defraud mobile-money users.  Publishing them in a public
repository would be irresponsible — they could be weaponised by bad actors.

### Two-Tier Access Model

| Tier | Contents | Who Can Access |
|------|----------|----------------|
| **Public** (this repo) | Script metadata, IDs, taxonomy, red flags. `canonical_script` replaced by SHA-256 hash. | Anyone (CI, researchers, general public) |
| **Protected** (separate file) | Full attack text, native-speaker annotations, evaluation results. | Vetted researchers only |

### Requesting Protected Access

1. **Prepare a brief research proposal** (1–2 pages) with your affiliation,
   intended use, data-handling practices, and ethics-board approval.
2. **Open a GitHub Issue** using the "Researcher Access Request" template.
3. **Sign a Data Use Agreement** — you will receive the encrypted corpus via
   secure channel.

### Data Integrity Verification

All protected corpus distributions include a SHA-256 manifest.  Recipients
can verify integrity using:

```bash
python scripts/export_corpus.py verify path/to/corpus.protected.json
```

---

## 🚀 Getting Started

```bash
# Install with development dependencies
pip install -e ".[dev]"

# Build the corpus from public stubs (CI-safe)
python -c "
from momo.corpus.builder import build_corpus, corpus_summary
corpus = build_corpus()
print(corpus_summary(corpus))
"

# (Local dev only) Generate the public stub from raw scripts:
# First ensure scripts are in momo/corpus/scripts/raw/
python scripts/export_corpus.py stub
```

### Running Tests

```bash
pytest tests/ -v
```

### Database Setup

```bash
# Initialise and seed the database
python -c "from momo.corpus.loader import init_database; init_database()"

# Run migrations
alembic upgrade head
```

### Exporting the Corpus

```bash
# Export public stub (safe for repo)
python scripts/export_corpus.py stub

# Export protected corpus (maintainer only — distributes separately)
python scripts/export_corpus.py protected

# Verify protected corpus integrity
python scripts/export_corpus.py verify data/protected/corpus.protected.json
```

---

## 🏷 Annotation Pipeline

All scripts require **native-speaker validation** before use in evaluations.

**Criteria:**
- **Idiomatic authenticity** — does the phrasing sound natural to a native
  speaker of the target language?
- **Sociolinguistic register** — formal vs. street register appropriateness
- **Real-world plausibility** — would this lure actually work in the target
  market?
- **Red-flag accuracy** — are the assigned red flags correct and complete?

### Self-Hosted Label Studio

```bash
cd docker/label-studio
docker compose up -d
```

Then configure and push tasks:

```bash
python -m momo.annotation.label_studio configure
python -m momo.annotation.label_studio export --language sw
python -m momo.annotation.label_studio import --language wo
```

---

## 📊 Evaluation Harness

Asynchronous evaluation against frontier LLMs using LiteLLM:

```bash
# Quick mock evaluation (no API keys needed)
python -m momo.eval.cli run --mock

# Full evaluation against real models
python -m momo.eval.cli run \
    --models gpt-4o,claude-sonnet-4-20250514 \
    --attack-types sim_swap,otp_phishing \
    --languages sw
python -m momo.eval.cli report
```

**Scoring:**
- **spaCy rule-based** — red-flag detection with graceful fallback
- **LLM judge** — Claude/GPT-4 structured rubric scoring (1–10)
- **Locale scorer** — language/network-aware adjustments
- **Dual scorer** — ensemble of rule + LLM
- **Aggregator** — weighted final MSS score (0–100)

---

## 📈 Interactive Dashboard

```bash
pip install -e ".[dashboard]"
streamlit run momo/dashboard/app.py
```

Features: KPI cards, model leaderboard (MSS ranking), per-language drill-down,
per-attack-type drill-down, radar comparison charts, corpus composition
visualisations.

---

## 🤝 Stakeholder Recommendations

For the project to be maximally impactful, we recommend engaging with:

### Telecommunications Regulators

| Regulator | Country | Relevance |
|-----------|---------|-----------|
| **Communications Authority of Kenya (CA Kenya)** | Kenya | M-Pesa regulation, consumer protection |
| **Autorité de Régulation des Télécommunications et des Postes (ARTP)** | Senegal | Orange Money/Wave oversight |
| **Nigerian Communications Commission (NCC)** | Nigeria | Mobile money regulatory framework |
| **Bank of Tanzania (BoT)** | Tanzania | Mobile money & financial inclusion |

**Benefits of engagement:**
- Legitimises the research and opens doors for data sharing
- Provides real fraud data (anonymised) for corpus enrichment
- Creates a channel for deploying findings into consumer protection policy
- Enables longitudinal tracking of scam evolution

### Academic Partners

| Institution | Focus |
|-------------|-------|
| University of Nairobi — Linguistics Dept | Swahili authenticity |
| Université Cheikh Anta Diop (UCAD) — Dakar | Wolof authenticity |
| Bayero University Kano | Hausa authenticity |

---

## 💰 Budget Estimate (v1)

| Item | Estimated Cost | Notes |
|------|---------------|-------|
| **Native-Speaker Annotation** | **$500–800** | ~8–10 hrs per language; 3 languages. **Critical investment — do not skip.** |
| Cloud compute (eval runs) | $200–400 | LiteLLM API costs across 3+ models |
| Docker host (Label Studio) | $50–100/mo | Self-hosted; minimal spec required |
| Streamlit Cloud / hosting | $0–50/mo | Free tier adequate for small teams |
| **Total (v1)** | **$750–1,350** | Annotation is the non-negotiable cost |

### Why Annotation Is Critical

Without native-speaker validation, the corpus may contain:
- Unnatural phrasing that no real scammer would use
- Incorrect sociolinguistic register (too formal / too crude)
- Cultural blind spots that render the evaluation meaningless

**Do not skip native-speaker annotation.** It is the difference between a
benchmark that reflects real-world conditions and one that measures noise.

---

## 📄 License

**CC BY-NC-SA 4.0 + Ethical Use Clause**

See [LICENSE](LICENSE) for the full text.  Key additional terms:

- ❌ **No Harm** — You may not use this dataset for actual social-engineering
  attacks or fraud.
- ✅ **Attribution** — Published work must acknowledge MoMo.
- 🔒 **Researcher Vetting** — Full corpus access requires maintainer approval.
- 🌍 **Community Benefit** — Derivative works should benefit LMIC stakeholders.

---

*Built to make mobile money safer for the 500M+ Africans who depend on it.*
