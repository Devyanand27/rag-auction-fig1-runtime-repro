# Security

This repository holds research code and results only: no services, credentials or
personal data.

In place:
- **Secrets:** every committed file and the git history were scanned with gitleaks 8.30.1
  before publishing (no findings); `.gitignore` excludes `.env`, keys and local data.
- **Data integrity:** `prepare_data.py` verifies SHA-256 checksums of the downloaded
  embeddings and loads them with `allow_pickle=False` (no pickle code execution);
  `SHA256SUMS` covers every committed file (`sha256sum -c SHA256SUMS`).
- **Dependencies:** pinned exactly in `requirements.txt` for reproducibility.

**Reporting a problem:** open a GitHub issue, or use private vulnerability reporting
(Security tab) if it is enabled for this repository.
