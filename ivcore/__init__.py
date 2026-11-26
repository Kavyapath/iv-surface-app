"""Pricing and calibration core vendored from the Horvath research project.

This package holds exactly the modules the IV Surface Explorer app needs at
runtime: the fixed contract grid, the Black-Scholes/Heston closed-form
pricers, the Monte Carlo Markovian-lifted rough Heston pricer, the trained
surrogate-network loader, and the calibration routines that fit each
pricer's parameters to a quoted implied-vol surface. It is a self-contained
copy (not a path hack into a sibling project) so this app can be deployed on
its own, e.g. to Streamlit Community Cloud, without needing the rest of the
Horvath repository present.
"""
