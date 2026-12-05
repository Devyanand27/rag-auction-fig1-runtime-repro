# Security

This repository holds research code and results only: no services, credentials or
personal data.

- **Reporting:** please use GitHub's private vulnerability reporting
  (Security tab → "Report a vulnerability") rather than a public issue.
- **Data integrity:** `prepare_data.py` verifies SHA-256 checksums of the downloaded
  embeddings and loads them with `allow_pickle=False`; `SHA256SUMS` covers every committed
  file (`sha256sum -c SHA256SUMS`).
- **Dependencies:** pinned in `requirements.txt`; Dependabot alerts and security updates
  are enabled for this repository (security fixes only; versions stay pinned for
  reproducibility).
- **Secrets:** the history was scanned with gitleaks before publishing; GitHub secret
  scanning and push protection are enabled.
