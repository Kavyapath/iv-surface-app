"""IV Surface Explorer - a Streamlit app over three trained implied-vol
surrogate networks (Black-Scholes term structure, Heston, and a
Markovian-lifted rough Heston), each of which predicts a full implied-vol
surface from its own small parameter vector.

Three modes, selected by the segmented control below:
- "Calibrate to market": fetch a real ticker's live option chain, fit each
  selected pricer's parameters to it, and compare the predicted surface
  against the real market smile.
- "Manual parameter explorer": set a pricer's parameters directly with
  sliders and see its predicted surface update instantly, with no network
  call.
- "Horizon calibration test": fit a pricer directly to today's near-dated
  real quotes only, then check how well that fit predicts the market's own
  real quotes for the days right after - an out-of-sample generalization
  check using only real, same-day market data.

Business logic lives in `pricing.py` (modes 1-2) and `horizon.py` (mode 3);
this file is purely the UI layer.
"""
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from pricing import (
    MATURITIES, MODELS, calibrate_to_market, fetch_option_chain, load_surrogate,
    market_iv_grid, predict_surface, strikes_for,
)
from horizon import default_moneyness_grid, fetch_chain_window, fit_direct, market_surface, predict_direct, \
    predict_surface_at_maturities, rmse, split_by_horizon, valid_fraction

HORIZON_LABELS = {"bs": "Flat BS (baseline)", "heston": "Heston", "markovian": "Markovian-lifted rough Heston"}

st.set_page_config(page_title="IV surface explorer", page_icon=":material/show_chart:", layout="wide")

st.title("IV surface explorer", icon=":material/show_chart:")
st.caption(
    "Predicted implied-volatility surfaces from three trained surrogate networks - "
    "Black-Scholes, Heston, and a Markovian-lifted rough Heston - calibrated to a real "
    "ticker's option chain, or explored directly by hand."
)


def surface_figure(strikes: np.ndarray, maturities: np.ndarray, iv_pct: np.ndarray, title: str,
                    market_points: pd.DataFrame | None = None) -> go.Figure:
    """Builds a 3D implied-vol surface plot over (strike, maturity), with
    `iv_pct` (implied vol in percent) as the surface height. If
    `market_points` is given, overlays its raw (strike, maturity, iv) rows
    as black scatter points - the real quotes the surface is being compared
    against."""
    fig = go.Figure(data=[go.Surface(
        x=strikes, y=maturities, z=iv_pct, colorscale="Viridis", colorbar=dict(title="IV (%)"),
    )])
    if market_points is not None:
        fig.add_trace(go.Scatter3d(
            x=market_points["strike"], y=market_points["maturity_years"], z=market_points["iv"] * 100,
            mode="markers", marker=dict(size=3, color="black"), name="live quotes",
        ))
    fig.update_layout(
        title=title, height=480, margin=dict(l=0, r=0, t=40, b=0),
        scene=dict(xaxis_title="strike", yaxis_title="maturity (years)", zaxis_title="IV (%)"),
    )
    return fig


_HOVERTEMPLATE = "Strike %{x:.2f}<br>Maturity %{y:.0f}d<br>IV %{z:.1f}%<extra>%{text}</extra>"
_HIGH_IV_QUANTILE = 0.85  # top ~15% of a point set's IV gets an on-chart label, not just a hover


def _add_point_trace(fig: go.Figure, points: pd.DataFrame, color: str, name: str) -> None:
    """Adds one real-quote scatter trace to `fig`, with a hover label on
    every point and a permanent on-chart text label on the highest-IV
    points in `points` (>= the `_HIGH_IV_QUANTILE` quantile of its own IV
    column) - e.g. the steep-skew wing of a smile - so those stand out
    without having to hover each point to find them."""
    iv_pct = points["iv"] * 100
    fig.add_trace(go.Scatter3d(
        x=points["strike"], y=points["maturity_days"], z=iv_pct,
        mode="markers", marker=dict(size=4, color=color), name=name,
        text=[name] * len(points), hovertemplate=_HOVERTEMPLATE,
    ))
    if len(points) >= 4:
        threshold = iv_pct.quantile(_HIGH_IV_QUANTILE)
        high = points[iv_pct >= threshold]
        if len(high):
            fig.add_trace(go.Scatter3d(
                x=high["strike"], y=high["maturity_days"], z=high["iv"] * 100 + 1.5,
                mode="text", text=[f"{v:.0f}%" for v in high["iv"] * 100],
                textfont=dict(size=11, color=color), showlegend=False,
                hoverinfo="skip",
            ))


def surface_figure_points(strikes: np.ndarray, maturities: np.ndarray, iv_pct: np.ndarray, title: str,
                           train_points: pd.DataFrame | None = None,
                           test_points: pd.DataFrame | None = None) -> go.Figure:
    """Like `surface_figure`, but overlays two real point sets in different
    colors: the contracts a fit was calibrated on (`train_points`, blue)
    versus the real, held-out contracts it is graded against (`test_points`,
    orange) - so it is visually clear which points the surface was allowed
    to see during fitting. Each set's highest-IV points (the steep end of
    the skew) also get a permanent "xx%" text label floating just above the
    marker, not just a hover tooltip - see `_add_point_trace`."""
    fig = go.Figure(data=[go.Surface(
        x=strikes, y=maturities, z=iv_pct, colorscale="Viridis", opacity=0.85,
        colorbar=dict(title="IV (%)"),
    )])
    if train_points is not None and len(train_points):
        _add_point_trace(fig, train_points, "#2563EB", "train (calibrated on)")
    if test_points is not None and len(test_points):
        _add_point_trace(fig, test_points, "#F97316", "test (held out)")
    fig.update_layout(
        title=title, height=480, margin=dict(l=0, r=0, t=40, b=0),
        scene=dict(xaxis_title="strike", yaxis_title="maturity (days)", zaxis_title="IV (%)"),
        legend=dict(orientation="h", y=0),
    )
    return fig


mode = st.segmented_control(
    "Mode", options=["Calibrate to market", "Manual parameter explorer", "Horizon calibration test"],
    default="Calibrate to market", required=True, label_visibility="collapsed",
)

if mode == "Calibrate to market":
    with st.sidebar:
        st.subheader("Live chain settings", icon=":material/tune:")
        with st.form("fetch_form"):
            ticker = st.text_input("Ticker", value="SPY")
            n_expirations = st.slider("Number of expirations (horizon coverage)", 1, 6, 3)
            min_days = st.slider("Minimum days to expiry (horizon window)", 1, 120, 25)
            n_strikes = st.slider("Strikes per expiration", 5, 20, 10)
            n_starts = st.slider("Calibration restarts", 1, 20, 8)
            model_keys = st.multiselect(
                "Pricers to calibrate", options=list(MODELS), default=list(MODELS),
                format_func=lambda k: MODELS[k]["label"],
            )
            submitted = st.form_submit_button("Fetch & calibrate", width="stretch")

        if submitted:
            if not model_keys:
                st.warning("Pick at least one pricer.")
            else:
                with st.spinner(f"Fetching {ticker}'s live option chain..."):
                    try:
                        spot, points_df = fetch_option_chain(ticker, n_expirations, n_strikes, min_days)
                    except Exception as e:
                        st.error(f"Could not fetch a usable chain for {ticker!r}: {e}")
                        st.stop()
                st.session_state["chain"] = dict(
                    ticker=ticker, spot=spot, points_df=points_df, model_keys=model_keys, n_starts=n_starts,
                )

    chain = st.session_state.get("chain")
    if chain is None:
        st.info("Set a ticker and horizon window in the sidebar, then select **Fetch & calibrate**.",
                 icon=":material/info:")
    else:
        ticker, spot, points_df = chain["ticker"], chain["spot"], chain["points_df"]
        model_keys, n_starts = chain["model_keys"], chain["n_starts"]
        market_iv = market_iv_grid(points_df, spot)
        strikes = strikes_for(spot)

        st.subheader(
            f"{ticker} - spot {spot:.2f}, {len(points_df)} live quotes across "
            f"{points_df['maturity_years'].nunique()} expirations",
            icon=":material/query_stats:",
        )

        # Lazy tabs: calibration is compute-heavy, so only the currently-open tab's pricer is
        # (re)calibrated on a given rerun, not every selected pricer every time.
        tabs = st.tabs([MODELS[k]["label"] for k in model_keys], key="pricer_tabs", on_change="rerun")
        for key, tab in zip(model_keys, tabs):
            with tab:
                if not tab.open:
                    continue
                try:
                    surrogate = load_surrogate(key)
                except FileNotFoundError as e:
                    st.error(str(e))
                    continue

                with st.spinner(f"Calibrating {MODELS[key]['label']}..."):
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        result = calibrate_to_market(key, surrogate, market_iv, n_starts=n_starts)

                for w in caught:
                    st.warning(str(w.message), icon=":material/warning:")

                with st.container(horizontal=True):
                    st.metric("Calibration RMSE", f"{result.rmse * 100:.2f} vol-pts", border=True)
                    st.metric("Parameters", str(len(MODELS[key]["param_names"])), border=True)

                theta_df = pd.DataFrame({
                    "parameter": MODELS[key]["param_names"],
                    "theta_hat": result.theta_hat,
                })
                st.dataframe(theta_df, hide_index=True, alt=f"{MODELS[key]['label']} calibrated parameters")

                col1, col2 = st.columns(2)
                with col1:
                    st.plotly_chart(
                        surface_figure(strikes, MATURITIES, result.fitted_surface * 100,
                                       f"{MODELS[key]['label']}: calibrated IV surface",
                                       market_points=points_df),
                        alt=f"{MODELS[key]['label']} calibrated IV surface vs live quotes",
                    )
                with col2:
                    diff = (result.fitted_surface - market_iv) * 100
                    st.plotly_chart(
                        surface_figure(strikes, MATURITIES, diff,
                                       f"{MODELS[key]['label']}: model minus market (vol-pts)"),
                        alt=f"{MODELS[key]['label']} model-minus-market difference surface",
                    )

elif mode == "Manual parameter explorer":
    with st.sidebar:
        st.subheader("Pricer", icon=":material/tune:")
        model_key = st.selectbox(
            "Pricer", options=list(MODELS), format_func=lambda k: MODELS[k]["label"],
            label_visibility="collapsed",
        )
        info = MODELS[model_key]
        st.caption("Drag each parameter to see the surrogate's predicted surface update instantly.")
        theta = np.empty(len(info["param_names"]))
        for i, name in enumerate(info["param_names"]):
            lo, hi = float(info["low"][i]), float(info["high"][i])
            theta[i] = st.slider(name, min_value=lo, max_value=hi, value=float((lo + hi) / 2),
                                  key=f"manual_{model_key}_{name}")

    try:
        surrogate = load_surrogate(model_key)
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()

    iv = predict_surface(surrogate, theta)
    strikes = strikes_for(100.0)  # the project's canonical spot - this mode has no live ticker

    st.subheader(f"{MODELS[model_key]['label']}: predicted surface for the chosen parameters",
                 icon=":material/query_stats:")
    st.plotly_chart(
        surface_figure(strikes, MATURITIES, iv * 100, MODELS[model_key]["label"]),
        alt=f"{MODELS[model_key]['label']} predicted IV surface for hand-chosen parameters",
    )

else:  # mode == "Horizon calibration test"
    st.caption(
        "There is no historical option-chain data source, so this always runs against TODAY's "
        "real, live market. \"Predicting the next few days\" means evaluating each model at real "
        "expirations the live chain already quotes today, not forecasting a future that hasn't "
        "happened yet."
    )
    with st.sidebar:
        st.subheader("Horizon test settings", icon=":material/tune:")
        with st.form("horizon_form"):
            ticker = st.text_input("Ticker", value="SPY", key="horizon_ticker")
            st.caption(
                "Which stock/ETF's real, live option chain to use. There's no way to pick a past "
                "date and recover what the chain really looked like then - see the note above."
            )

            x_days = st.slider("Calibration horizon X (days)", 3, 90, 15, key="horizon_x")
            st.caption(
                "Only real contracts expiring within X days from today are used to FIT each "
                "model's parameters. A smaller X means calibrating from fewer, shorter-dated "
                "contracts only - whether that's enough to also predict what comes right after "
                "is exactly what's being tested below."
            )

            test_window_days = st.slider("Test window (days after X)", 1, 30, 5, key="horizon_window")
            st.caption(
                "After fitting on the X-day window, each model is graded against the REAL market "
                "IV the SAME live chain already quotes for contracts expiring between X and "
                "X + this many days - real, held-out data the fit never saw. That score (test "
                "RMSE below) is the actual result; the in-sample fit quality is not."
            )

            n_strikes = st.slider("Strikes per expiration", 5, 20, 10, key="horizon_strikes")
            st.caption(
                "How many liquid call strikes to pull per real expiration in the window above. "
                "More strikes give a fuller smile per date, at the cost of fetch time."
            )

            moneyness_band = st.slider("Moneyness band (+/- % from spot)", 3, 20, 10, key="horizon_band")
            st.caption(
                "How far from spot to pull strikes from. Kept narrower than the main app's "
                "long-dated +/-20% band on purpose: at the short maturities this test uses (a "
                "few days to a few weeks), a strike 20% away is either so deep in the money that "
                "its quoted \"implied vol\" is just bid/ask noise on a sliver of time value, or so "
                "deep out of the money it's a near-worthless, unreliable quote. A real check on "
                "SPY found a -20%-moneyness, 5-day call quoting an \"IV\" of 80% - narrowing this "
                "band to where short-dated options are actually liquid cut that baseline's RMSE "
                "from 17 to 5 vol-pts on the same chain."
            )

            model_key = st.selectbox(
                "Pricer to test", options=list(HORIZON_LABELS), format_func=lambda k: HORIZON_LABELS[k],
                index=1, key="horizon_model",
            )
            st.caption(
                "Runs ONE pricer at a time (Markovian in particular is Monte Carlo and can take a "
                "while) - change this and select **Run horizon test** again to try another. "
                "\"Flat BS\" is a deliberate no-term-structure baseline: one flat vol number, "
                "literally the training window's own average IV, with zero ability to extrapolate. "
                "It's the honest floor Heston and the Markovian rough-Heston model should beat if "
                "their extra structure earns its keep on this real instrument today."
            )

            if model_key == "heston":
                n_starts = st.slider("Heston calibration restarts", 1, 20, 8, key="horizon_heston_starts")
                st.caption(
                    "Random restarts for Heston's optimizer. More restarts lower the chance of a bad "
                    "local fit; Heston prices in closed form, so even many restarts stay fast."
                )
            elif model_key == "markovian":
                mk_n_starts = st.slider("Restarts", 1, 8, 3, key="horizon_mk_starts")
                st.caption(
                    "Same idea as Heston's restarts, but each one re-runs a Monte Carlo "
                    "simulation at every optimizer step, so keep this low to stay interactive."
                )
                mk_n_paths = st.slider("Simulated paths", 500, 10_000, 3000, step=500, key="horizon_mk_paths")
                st.caption(
                    "How many Monte Carlo price paths the rough-Heston simulator uses per "
                    "evaluation. More paths means less random noise in the fitted price, but slower."
                )
                mk_steps = st.slider("Steps per year", 20, 300, 60, step=10, key="horizon_mk_steps")
                st.caption(
                    "Time-discretization fineness of that simulation. More steps means a more "
                    "accurate simulation of the underlying equation, but slower."
                )
                mk_max_nfev = st.slider("Max optimizer evaluations", 10, 200, 60, step=10, key="horizon_mk_nfev")
                st.caption(
                    "Hard cap on how many times the optimizer may re-price during calibration. "
                    "Monte Carlo pricing is far slower than Heston's closed form, so this bounds "
                    "worst-case run time instead of letting it run unbounded."
                )

            submitted = st.form_submit_button("Run horizon test", width="stretch")

        if submitted:
            # Real listed expirations have gaps (e.g. SPY may jump from 34 days straight to 48,
            # skipping the nominal x_days..x_days+test_window_days window entirely) - that gap, not
            # a fetch bug, is why "no contracts expire in this window" kept showing up. Rather than
            # just erroring, widen the fetch past the nominal end as far as it takes to reach the
            # next real expiration actually listed beyond x_days, and use THAT as the test window.
            max_days = x_days + test_window_days
            widened_cap = max(x_days + test_window_days, 760)  # 760d comfortably covers real LEAPS
            spot, points_df, train_points, test_points = None, None, None, None
            while True:
                with st.spinner(f"Fetching {ticker}'s live chain out to {max_days} days..."):
                    try:
                        spot, points_df = fetch_chain_window(
                            ticker, max_days=max_days, n_strikes_per_expiry=n_strikes,
                            moneyness_band_pct=float(moneyness_band),
                        )
                    except Exception as e:
                        st.error(f"Could not fetch a usable chain for {ticker!r}: {e}")
                        st.stop()

                train_points, test_points = split_by_horizon(points_df, x_days, max_days - x_days)
                if not test_points.empty or max_days >= widened_cap:
                    break
                max_days = min(int(max_days * 1.5) + 5, widened_cap)

            effective_test_window_days = max_days - x_days
            if train_points.empty:
                st.error(f"No real contracts expire within {x_days} days for {ticker!r} - raise X.")
                st.stop()
            if test_points.empty:
                st.warning(
                    f"No real contracts expire between {x_days} and {max_days} days for {ticker!r} "
                    f"(checked out to {widened_cap}d) - there's nothing to grade the fit against. "
                    f"Try a different X."
                )
            elif effective_test_window_days != test_window_days:
                st.info(
                    f"Nothing was listed in the requested {x_days}-{x_days + test_window_days}d test "
                    f"window, so it was widened to the next real expiration(s) actually on the chain: "
                    f"{x_days}-{max_days}d.", icon=":material/info:",
                )
            test_window_days = effective_test_window_days

            if model_key == "bs":
                fit_kwargs: dict = {}
            elif model_key == "heston":
                fit_kwargs = dict(n_starts=n_starts, seed=0)
            else:
                fit_kwargs = dict(n_starts=mk_n_starts, n_factors=4, n_paths=mk_n_paths,
                                   steps_per_year=mk_steps, max_nfev=mk_max_nfev, seed=0)
            # "seed" is deliberately dropped here for the markovian model: predict_direct's
            # markovian branch defaults to whichever restart's seed actually won the fit
            # (fit_result.seed) when no seed is given, and forwarding the base seed=0 used to
            # override that with an unrelated Monte Carlo draw, making even the in-sample RMSE
            # noisy from run to run.
            predict_kwargs = {k: v for k, v in fit_kwargs.items() if k not in ("n_starts", "max_nfev", "seed")}

            with st.spinner(f"Fitting {HORIZON_LABELS[model_key]}..."):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    fit = fit_direct(model_key, train_points, spot, **fit_kwargs)
                train_pred = predict_direct(model_key, fit, train_points, spot, **predict_kwargs)
                train_rmse_val = rmse(train_pred, train_points["iv"].to_numpy())
                train_valid_frac = valid_fraction(train_pred)
                if not test_points.empty:
                    test_pred = predict_direct(model_key, fit, test_points, spot, **predict_kwargs)
                    test_rmse_val = rmse(test_pred, test_points["iv"].to_numpy())
                    test_valid_frac = valid_fraction(test_pred)
                else:
                    test_pred, test_rmse_val, test_valid_frac = np.array([]), float("nan"), float("nan")

            st.session_state["horizon"] = dict(
                ticker=ticker, spot=spot, train_points=train_points, test_points=test_points,
                x_days=x_days, test_window_days=test_window_days, model_key=model_key,
                moneyness_band=moneyness_band, predict_kwargs=predict_kwargs,
                result=dict(
                    fit=fit, train_rmse=train_rmse_val, test_rmse=test_rmse_val, test_pred=test_pred,
                    train_valid_frac=train_valid_frac, test_valid_frac=test_valid_frac,
                    warnings=[str(w.message) for w in caught],
                ),
            )

    data = st.session_state.get("horizon")
    if data is None:
        st.info(
            "Set a ticker and horizon window in the sidebar, then select **Run horizon test**.",
            icon=":material/info:",
        )
    else:
        ticker, spot = data["ticker"], data["spot"]
        train_points, test_points = data["train_points"], data["test_points"]
        x_days, test_window_days = data["x_days"], data["test_window_days"]
        model_key, res = data["model_key"], data["result"]

        st.subheader(
            f"{ticker} - spot {spot:.2f} - {HORIZON_LABELS[model_key]}: fit on {len(train_points)} real "
            f"contracts (<= {x_days}d), tested on {len(test_points)} real contracts "
            f"({x_days}-{x_days + test_window_days}d)",
            icon=":material/query_stats:",
        )
        st.caption(
            "Test RMSE is the actual out-of-sample score: the model is fit ONLY on the train "
            "contracts, then graded against the test contracts' real market IV, which the fit "
            "never saw. Lower is better - switch the pricer in the sidebar and re-run to compare "
            "this model's test RMSE against the flat-BS baseline's."
        )

        for w in res["warnings"]:
            st.warning(w, icon=":material/warning:")
        if res["train_valid_frac"] < 1.0:
            st.warning(
                f"{(1 - res['train_valid_frac']) * 100:.0f}% of train contracts had no valid implied "
                f"vol at this fit (the model's price landed outside no-arbitrage bounds - common "
                f"Monte Carlo noise at low path counts for the Markovian model). RMSE below ignores "
                f"those points rather than silently failing.", icon=":material/warning:",
            )
        if not test_points.empty and res["test_valid_frac"] < 1.0:
            st.warning(
                f"{(1 - res['test_valid_frac']) * 100:.0f}% of test contracts had no valid implied "
                f"vol at this fit - same cause as above.", icon=":material/warning:",
            )

        with st.container(horizontal=True):
            st.metric("Train RMSE", f"{res['train_rmse'] * 100:.2f} vol-pts", border=True)
            st.metric("Test RMSE (out-of-sample)",
                      f"{res['test_rmse'] * 100:.2f} vol-pts" if not test_points.empty else "n/a",
                      border=True)

        all_points = pd.concat([train_points, test_points])
        all_days = np.array(sorted(all_points["maturity_days"].unique()))
        log_moneyness = default_moneyness_grid(data["moneyness_band"])
        predicted_grid = predict_surface_at_maturities(model_key, res["fit"], all_days, spot,
                                                        log_moneyness=log_moneyness, **data["predict_kwargs"])
        real_days, real_grid = market_surface(all_points, spot, log_moneyness=log_moneyness)
        strikes = spot * np.exp(log_moneyness)

        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(
                surface_figure_points(strikes, all_days, predicted_grid * 100,
                                       f"{HORIZON_LABELS[model_key]}: predicted surface (fit on train only)",
                                       train_points=train_points, test_points=test_points),
                alt=f"{HORIZON_LABELS[model_key]} predicted surface vs real train/test points",
            )
        with col2:
            st.plotly_chart(
                surface_figure_points(strikes, real_days, real_grid * 100,
                                       "Real market surface (for reference)",
                                       train_points=train_points, test_points=test_points),
                alt="Real market IV surface with train/test points marked",
            )

        if not test_points.empty:
            st.subheader(
                f"Test window only ({x_days}-{x_days + test_window_days}d): predicted vs. real",
                icon=":material/difference:",
            )
            st.caption(
                "Same model fit as above, but zoomed to just the held-out test maturities so the "
                "out-of-sample prediction is easy to compare against the real market surface for "
                "that window specifically."
            )
            test_days = np.array(sorted(test_points["maturity_days"].unique()))
            predicted_test_grid = predict_surface_at_maturities(
                model_key, res["fit"], test_days, spot,
                log_moneyness=log_moneyness, **data["predict_kwargs"],
            )
            real_test_days, real_test_grid = market_surface(test_points, spot, log_moneyness=log_moneyness)

            tcol1, tcol2 = st.columns(2)
            with tcol1:
                st.plotly_chart(
                    surface_figure_points(
                        strikes, test_days, predicted_test_grid * 100,
                        f"{HORIZON_LABELS[model_key]}: predicted (test window)",
                        test_points=test_points,
                    ),
                    alt=f"{HORIZON_LABELS[model_key]} predicted surface over the test window only",
                )
            with tcol2:
                st.plotly_chart(
                    surface_figure_points(
                        strikes, real_test_days, real_test_grid * 100,
                        "Real market surface (test window)",
                        test_points=test_points,
                    ),
                    alt="Real market IV surface over the test window only",
                )

        if not test_points.empty:
            test_table = test_points.copy()
            test_table["predicted_iv_pct"] = res["test_pred"] * 100
            test_table["market_iv_pct"] = test_table["iv"] * 100
            test_table["abs_error_vol_pts"] = (
                test_table["predicted_iv_pct"] - test_table["market_iv_pct"]
            ).abs()
            st.subheader("Test-window contracts: real vs. predicted", icon=":material/table_chart:")
            st.dataframe(
                test_table[["expiry", "maturity_days", "strike", "market_iv_pct",
                            "predicted_iv_pct", "abs_error_vol_pts"]],
                hide_index=True,
                alt=f"{HORIZON_LABELS[model_key]} real vs predicted IV for each held-out contract",
            )
