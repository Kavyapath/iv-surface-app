"""Live option-chain and spot-price data via Alpaca's market-data API.

Replaces this app's old Yahoo Finance (`yfinance`) data source, which kept
returning sparse/rate-limited chains (e.g. "no real contracts expire between
35 and 40 days for SPY"). Alpaca's `/v1beta1/options/snapshots/{underlying}`
endpoint returns every listed contract for an underlying in one paginated,
filterable call (by expiration-date range and strike range), so the horizon
feature's test window is populated from the full real chain rather than a
handful of hand-picked expirations.

Alpaca's snapshots carry a bid/ask quote but not implied vol itself (that
needs an OPRA real-time agreement this paper account doesn't have signed -
see the 403 this module's `feed="indicative"` choice avoids). So every quote
here is turned into implied vol locally via `ivcore.implied_vol.implied_vol`,
inverted from the quote's mid price, exactly the way `horizon.py` already
inverts model prices to IV.

Credentials: reads ALPACA_API_KEY_ID / ALPACA_API_SECRET_KEY from the
environment first; if unset, falls back to the paper-trading keys bundled in
this project's `hmm_neural_network_strategy/.streamlit/secrets.toml` (same
account `real_data.py` there already uses for OHLC bars). Paper-account keys
are fine - this only ever reads market data, never trades.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

TRADING_BASE = "https://paper-api.alpaca.markets"
DATA_BASE = "https://data.alpaca.markets"
OPTIONS_FEED = "indicative"  # the free feed this account is entitled to; "opra" needs a signed agreement

_SECRETS_FALLBACK = (
    Path(__file__).resolve().parent.parent
    / "hmm_neural_network_strategy" / ".streamlit" / "secrets.toml"
)

_OCC_SYMBOL_RE = re.compile(r"^[A-Z]+(?P<date>\d{6})(?P<cp>[CP])(?P<strike>\d{8})$")


def _load_alpaca_env() -> tuple[str, str]:
    key = os.environ.get("ALPACA_API_KEY_ID")
    secret = os.environ.get("ALPACA_API_SECRET_KEY")
    if key and secret:
        return key, secret

    if _SECRETS_FALLBACK.exists():
        for line in _SECRETS_FALLBACK.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if k in ("ALPACA_API_KEY_ID", "ALPACA_API_SECRET_KEY"):
                os.environ.setdefault(k, v)
        key = os.environ.get("ALPACA_API_KEY_ID")
        secret = os.environ.get("ALPACA_API_SECRET_KEY")

    if not key or not secret:
        raise RuntimeError(
            "ALPACA_API_KEY_ID / ALPACA_API_SECRET_KEY not available - set them in the "
            f"environment, or make sure they're in {_SECRETS_FALLBACK}."
        )
    return key, secret


def _alpaca_get(base: str, path: str, params: dict, attempts: int = 6, delay: float = 5.0) -> dict:
    key, secret = _load_alpaca_env()
    url = f"{base}{path}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={
        "APCA-API-KEY-ID": key,
        "APCA-API-SECRET-KEY": secret,
    })
    last_err: Exception | None = None
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            if e.code == 429:  # rate limited - back off and retry
                last_err = e
                time.sleep(min(delay * (attempt + 1), 30))
                continue
            raise RuntimeError(f"Alpaca API error {e.code} for {path}: "
                                f"{e.read().decode()[:300]}") from e
        except urllib.error.URLError as e:
            last_err = e
            time.sleep(min(delay * (attempt + 1), 30))
    assert last_err is not None
    raise RuntimeError(f"Alpaca API request to {path} failed after retries: {last_err}")


def get_spot(ticker: str) -> float:
    """Latest trade price for `ticker` from Alpaca's free IEX stock feed."""
    data = _alpaca_get(DATA_BASE, f"/v2/stocks/{ticker}/trades/latest", {"feed": "iex"})
    trade = data.get("trade")
    if not trade or not trade.get("p"):
        raise RuntimeError(f"get_spot({ticker!r}): Alpaca returned no latest trade.")
    return float(trade["p"])


def _parse_occ_symbol(symbol: str) -> tuple[date, str, float]:
    """Decodes an OCC option symbol (e.g. "SPY261127C00520000") into
    (expiration_date, call/put, strike)."""
    m = _OCC_SYMBOL_RE.match(symbol)
    if not m:
        raise ValueError(f"unrecognized option symbol format: {symbol!r}")
    exp = datetime.strptime(m.group("date"), "%y%m%d").date()
    strike = int(m.group("strike")) / 1000.0
    return exp, m.group("cp"), strike


def _quote_mid_price(snapshot: dict, max_relative_spread: float, min_daily_volume: int) -> float | None:
    """Mid of the latest bid/ask, or None if this contract isn't liquid
    enough to trust.

    Alpaca's free "indicative" options feed (this account's entitlement -
    see the module docstring on `OPTIONS_FEED`) quotes a two-sided market on
    every listed contract, including ones nobody is actually trading. On a
    single name like NVDA that produced wild, incoherent "implied vol" -
    spreads of 70-90% of the mid price on deep-ITM/short-dated calls,
    inverting to IV swings of 50-200+ vol points between adjacent strikes
    with no smile shape at all - because a few cents of bid/ask noise on a
    sliver of time value gets amplified hugely once that price is inverted
    to vol (tiny vega there). Requiring BOTH a tight relative spread and a
    nonzero *traded* daily volume (not just a quoted market) reproduces
    `yfinance`'s old `volume >= 1` liquidity filter, which this app lost
    when it switched data sources - restoring it is what turns this mess
    back into a real, coherent market smile."""
    quote = snapshot.get("latestQuote") or {}
    bp, ap = quote.get("bp"), quote.get("ap")
    if not (bp and ap and bp > 0 and ap > 0 and ap >= bp):
        return None
    mid = (float(bp) + float(ap)) / 2.0
    if (ap - bp) / mid > max_relative_spread:
        return None
    daily_volume = (snapshot.get("dailyBar") or {}).get("v") or 0
    if daily_volume < min_daily_volume:
        return None
    return mid


def fetch_call_snapshots(ticker: str, min_days: int, max_days: int,
                          strike_low: float, strike_high: float,
                          max_relative_spread: float = 0.35, min_daily_volume: int = 1) -> pd.DataFrame:
    """Downloads every listed call contract for `ticker` expiring between
    `min_days` and `max_days` days from today, with strikes in
    [`strike_low`, `strike_high`], via Alpaca's options chain-snapshot
    endpoint (paginated via `next_page_token`).

    Keeps only contracts with a two-sided quote whose bid/ask spread is at
    most `max_relative_spread` of the mid price AND at least
    `min_daily_volume` contracts actually traded today - see
    `_quote_mid_price` for why both checks matter, not just one.

    Returns a DataFrame with columns `strike`, `maturity_days`,
    `maturity_years`, `expiry` (ISO date string), `mid_price` - one row per
    contract that passed both liquidity checks. Raises `ValueError` if
    nothing comes back (empty chain for this ticker/window).
    """
    today = datetime.now(timezone.utc).date()
    exp_gte = today + timedelta(days=max(min_days, 0))
    exp_lte = today + timedelta(days=max_days)

    rows: list[dict] = []
    page_token = None
    while True:
        params = {
            "feed": OPTIONS_FEED,
            "type": "call",
            "expiration_date_gte": exp_gte.isoformat(),
            "expiration_date_lte": exp_lte.isoformat(),
            "strike_price_gte": f"{strike_low:.4f}",
            "strike_price_lte": f"{strike_high:.4f}",
            "limit": 1000,
        }
        if page_token:
            params["page_token"] = page_token
        data = _alpaca_get(DATA_BASE, f"/v1beta1/options/snapshots/{ticker}", params)
        for symbol, snapshot in (data.get("snapshots") or {}).items():
            try:
                exp, cp, strike = _parse_occ_symbol(symbol)
            except ValueError:
                continue
            if cp != "C":
                continue
            mid = _quote_mid_price(snapshot, max_relative_spread, min_daily_volume)
            if mid is None or mid <= 0:
                continue
            days = (exp - today).days
            rows.append({
                "strike": strike, "maturity_days": days,
                "maturity_years": max(days, 1) / 365.0,
                "expiry": exp.isoformat(), "mid_price": mid,
            })
        page_token = data.get("next_page_token")
        if not page_token:
            break

    if not rows:
        raise ValueError(
            f"fetch_call_snapshots({ticker!r}): Alpaca returned no liquid call contracts "
            f"(spread <= {max_relative_spread:.0%}, daily volume >= {min_daily_volume}) "
            f"for {exp_gte}..{exp_lte} at strikes {strike_low:.2f}-{strike_high:.2f}."
        )
    df = pd.DataFrame(rows).drop_duplicates(subset=["strike", "expiry"])
    return df.sort_values(["maturity_days", "strike"]).reset_index(drop=True)


def mid_prices_to_iv(df: pd.DataFrame, spot: float, rate: float = 0.0, div: float = 0.0) -> pd.DataFrame:
    """Adds an `iv` column to `df` (from `fetch_call_snapshots`) by inverting
    each row's `mid_price` to Black-Scholes implied vol. Drops rows whose
    price falls outside no-arbitrage bounds (where inversion returns NaN) -
    these are exactly the quotes `horizon.py`'s own model-price inversions
    would also reject, so this keeps both sides of any comparison honest."""
    from ivcore.implied_vol import implied_vol

    iv = implied_vol(
        df["mid_price"].to_numpy(), spot, df["strike"].to_numpy(),
        df["maturity_years"].to_numpy(), rate, div,
    )
    out = df.copy()
    out["iv"] = iv
    return out[np.isfinite(out["iv"]) & (out["iv"] > 0)].reset_index(drop=True)


__all__ = [
    "get_spot", "fetch_call_snapshots", "mid_prices_to_iv",
]
