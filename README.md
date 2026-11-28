# Trust-UDAPO

Reference implementation for the manuscript **"Trust-UDAPO: Trust-Aware
Utility-Driven Adaptive Privacy Budget Orchestration for Federated Tabular
Synthesis"** by Sanjay Agal (Parul University, Vadodara, Gujarat, India).

Trust-UDAPO allocates per-client, per-round differential-privacy budgets in
federated tabular synthesis by combining two signals: the downstream utility
of the current synthetic data on a public validation set, and a server-side
trust proxy computed only from observable update statistics. The orchestrator
is backbone-agnostic and works with AIM-style marginal synthesis or federated
diffusion.

## Repository layout
trust_udapo/
├── main.tex # IET two-column manuscript
├── references.bib # 24 BibTeX entries
├── requirements.txt # pinned dependencies (Python 3.10–3.12)
├── run_experiments.py # single entry point
├── configs/ # YAML configuration per dataset
├── src/ # implementation modules
├── figures/ # PNG figures at 300 DPI
└── results/ # exported CSV/JSON from the last run


## Requirements

- Python **3.10–3.12** (pinned dependencies have `cp310`–`cp312` wheels).
  Python 3.13+ requires unpinned installs — see the troubleshooting section.
- A LaTeX distribution (`pdflatex`, `bibtex`) if you want to rebuild the PDF.

## Setup (Windows PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

python run_experiments.py --config configs/adult.yaml --mode all