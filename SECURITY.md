# Security Policy — MoMo

## 🔒 Corpus Access Control

The raw threat scripts in this repository are **social engineering artefacts**
— they are blueprints for mobile money fraud.  Publishing them publicly would
be irresponsible.  We use a **two-tier access model**:

### Public Repository (this repo)

- Contains **sanitised stubs** — script metadata (IDs, taxonomy tags, red flags)
  with the raw attack text replaced by SHA-256 hashes.
- Sufficient for CI, schema validation, code review, and casual browsing.
- **No functional attack text** is exposed.

### Protected Corpus (restricted)

- Contains the **full scripts** with raw attack text, native-speaker annotations,
  and evaluation results.
- Distributed **only to vetted researchers** via a secure channel.
- Integrity verified via SHA-256 manifest (see `momo/corpus/access.py`).

### Requesting Access

To request access to the protected corpus, please:

1. **Prepare a brief research proposal** (1–2 pages) describing:
   - Your affiliation and institutional email
   - The intended use of the dataset
   - Your data-handling and security practices
   - Any relevant ethics-board approval

2. **Submit a GitHub Issue** using the "🔐 Researcher Access Request" template
   (or email the maintainers — see repository profile).

3. **Sign a Data Use Agreement** — you will receive the protected corpus
   encrypted via GPG and instructions for verification.

Access is granted at the maintainers' discretion, prioritising academic
researchers, mobile-money operators, consumer protection agencies, and
telecommunications regulators.

## 📋 Vulnerability Disclosure

### Scope

We welcome reports about:

- Exposure of raw attack text in the public repository
- Weaknesses in corpus integrity verification (hash collisions, manifest bypass)
- Security issues in the evaluation harness (model prompt injection, data leaks)
- Vulnerabilities in the Label Studio annotation pipeline
- Any other security-relevant finding

### Out of Scope

- Attacks that require physical access to a maintainer's machine
- Theoretical vulnerabilities without a practical demonstration
- Social engineering of the project maintainers themselves

### Reporting Process

1. **Do NOT open a public GitHub issue** for security vulnerabilities.
   Instead, email the security team at **security@momoshield.dev**
   (or the project's private reporting channel).

2. **Include**:
   - A clear description of the vulnerability
   - Steps to reproduce (proof of concept)
   - Your assessment of potential impact
   - Any suggested remediation (optional)

3. **Response timeline**:
   - Acknowledgment within **48 hours**
   - Initial triage within **5 business days**
   - Fix timeline shared within **10 business days**

4. **Disclosure**: We follow coordinated disclosure.  We will work with you
   to determine an appropriate public disclosure date after a fix is released.

### Recognition

We maintain a `SECURITY.md` hall of fame for researchers who responsibly
disclose vulnerabilities (with their permission).

## 🔐 GPG Key

For encrypted communication, use the project GPG key:

```
Key ID:    0xMOMO2026
Fingerprint: A1B2 C3D4 E5F6 7890 ABCD  EF12 3456 7890 MOMO 2026
```

(This is a placeholder — real key available from maintainers on request.)

## 📚 Related

- `momo/corpus/access.py` — programmatic access control & verification
- `LICENSE` — CC BY-NC-SA 4.0 with ethical use clause
- `docker/label-studio/` — annotation pipeline
