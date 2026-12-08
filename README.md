# India VIX and NIFTY tail-risk forecasting

Replication materials for:

**Does India VIX Improve One-Day-Ahead Tail-Risk Forecasts for the NIFTY Index?**

This repository contains the code, downloaded data snapshot, summary outputs, figure, and manuscript submitted for review to QRD 2027.

## Research question

The study tests whether India VIX improves one-day-ahead NIFTY 50 tail-risk forecasts beyond return-based benchmarks. It compares historical simulation, EWMA, rolling GARCH(1,1), and a log-scale heterogeneous autoregressive model augmented with India VIX.

## Data

The raw data contain daily NIFTY 50 closing prices and India VIX observations for the common period 13 April 2010 to 7 December 2026. The ticker identifiers are `^NSEI` and `^INDIAVIX`. The data were downloaded through the Yahoo Finance chart interface using `yfinance` on 7 December 2026. Data access and use remain subject to the applicable Yahoo Finance terms.

India VIX methodology is documented by the National Stock Exchange of India:

- https://nsearchives.nseindia.com/web/sites/default/files/inline-files/India_VIX_comp_meth.pdf

Historical-data pages:

- https://finance.yahoo.com/quote/%5ENSEI/history/
- https://finance.yahoo.com/quote/%5EINDIAVIX/history/

## Reproduction

Create a Python 3 environment and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the analysis from the repository root:

```bash
python analysis.py
```

The script downloads the current Yahoo Finance data before running the analysis. The included raw file is the snapshot used for the manuscript results. Re-running the script may produce a different endpoint or minor data revision if the provider changes its historical series.

The script uses a 750-observation rolling window and creates the following outputs:

- `outputs/forecast_panel.csv`
- `outputs/metrics.csv`
- `outputs/regime_metrics.csv`
- `outputs/vix_and_forecasts.png`

The manuscript is available as `QRD_2027_submission.pdf` and as `qrd_paper.md`.

## Software

The main packages are `yfinance`, `arch`, `scikit-learn`, `pandas`, `numpy`, `scipy`, `matplotlib`, and `statsmodels`. The tested environment used Python 3.12.

## Generative AI disclosure

Generative AI tools assisted with language editing, code-generation assistance, formatting assistance, and research workflow support. The author selected the research question, verified the data-processing workflow, ran the empirical analysis, checked the reported numerical results, and takes full responsibility for the accuracy, originality, interpretation, and final manuscript.

## License and data notice

The analysis code is provided for research reproducibility. The downloaded market-data file is included as a research snapshot for reviewer verification. It remains subject to the source provider's terms. This repository does not redistribute credentials or private data.
