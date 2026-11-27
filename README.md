# IV Surface Explorer

A Streamlit app over three trained implied-volatility surrogate networks
(Black-Scholes term structure, Heston, and a Markovian-lifted rough Heston).

- **Calibrate to market** - fetch a real ticker's live option chain and fit
  each pricer's parameters to it.
- **Manual parameter explorer** - set a pricer's parameters by hand and see
  its predicted surface instantly.
- **Horizon calibration test** - fit a pricer to today's near-dated real
  quotes only, then grade that fit against the market's own real quotes for
  the days right after, as an out-of-sample check.

This folder is self-contained: `ivcore/` vendors the pricing, surrogate, and
calibration code it depends on, and `artifacts/` bundles the three trained
model checkpoints. No other project folder is required at runtime.

## Run locally

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Deploy to Streamlit Community Cloud

1. Push this folder to its own GitHub repository (see below).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with
   GitHub.
3. Click **New app**, pick the repository/branch, and set the main file
   path to `streamlit_app.py`.
4. Deploy. Streamlit Cloud installs `requirements.txt` automatically.

Live option-chain data comes from Alpaca's market-data API. Set
`ALPACA_API_KEY_ID` / `ALPACA_API_SECRET_KEY` in the environment (paper-
account keys are fine, this only reads data); if unset, it falls back to
the keys in `../hmm_neural_network_strategy/.streamlit/secrets.toml`.
