# Cross-Lingual Embedding Alignment (Linear + Orthogonal Mapping)

This project demonstrates aligning two embedding spaces using:
- a linear mapping (least squares),
- an orthogonal Procrustes-style transform (SVD),
and evaluating translation quality via Precision@K with nearest-neighbor retrieval.

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt