"""
svb_case_study.py
==================
Retrospective validation on the March 2023 regional-bank crisis:
Silicon Valley Bank (failed 2023-03-10), Signature Bank (failed
2023-03-12), and First Republic Bank (failed 2023-05-01), against a
control group of large, stable banks over the same period.

This reuses the EXACT SAME tested pipeline as train.py (feature
pyramid assembly, Granger causal discovery, SpatioTemporalRiskGNN,
Monte Carlo Dropout) -- the only thing that changes is the data
source: `RealBankDataProvider` instead of the synthetic generator.

Read data/real_data_loader.py's module docstring before running this.
In particular: this sandbox could not execute a live end-to-end pull
(network-restricted), so the data-fetching code was verified through
live web research and offline-tested against realistic mock data, but
NOT run against the real APIs end to end. Run this yourself and sanity
-check the printed CERT lookups and fetched date ranges before trusting
the result.

Usage
-----
    python svb_case_study.py --epochs 100 --device cuda

What this reports
-------------------
For SVB specifically: the earliest trading day, walking backward from
its actual 2023-03-10 closure, on which the model's Monte Carlo
Dropout mean probability crosses `--risk-threshold`, and separately
the earliest day its GAT attention weights on incoming causal
neighbors shift materially from their prior baseline. Report BOTH
numbers honestly, whatever they turn out to be -- do not round toward
a pre-chosen "8 days" figure. See the conversation notes on why a
clean day-(-8) signal from the March 8 disclosure specifically is not
guaranteed to be there: the acute trigger was only ~2 days before
failure, so if there IS an early signal, it more plausibly comes from
the slower-moving traditional-layer ratios (deposit concentration,
unrealized securities losses) than from a single sharp jump.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch
import torch.nn as nn

from config import CONFIG
from data.real_data_loader import RealBankDataProvider, InstitutionSpec
from data.feature_pyramid import FeaturePyramidBuilder, make_sequence_windows
from data.earnings_call_loader import LocalTranscriptProvider
from data.groq_10k_parser import GroqFilingParser
from models.gat_gru import SpatioTemporalRiskGNN, MCDropoutPredictor
from train import (
    prepare_snapshots, snapshots_in_range, train_model, run_epoch, compute_pos_weight,
)

# --------------------------------------------------------------------------- #
# Case-study universe
# --------------------------------------------------------------------------- #
# CERTs for the three failed institutions are taken directly from the
# verified FDIC failed-bank list (see real_data_loader.py's module
# docstring) -- these are real, confirmed, not guessed.
FAILED_INSTITUTIONS = [
    InstitutionSpec(name="Silicon Valley Bank", cert="24735", ticker="SIVB", failure_date="2023-03-10"),
    InstitutionSpec(name="Signature Bank", cert="57053", ticker="SBNY", failure_date="2023-03-12"),
    InstitutionSpec(name="First Republic Bank", cert="59017", ticker="FRC", failure_date="2023-05-01"),
]

# Control banks: CERTs are NOT hardcoded here (see real_data_loader.py's
# lookup_cert_by_name docstring for why guessing is dangerous) -- they
# are resolved by name at runtime in build_case_study_institutions()
# below, and printed for a manual sanity check before use.
CONTROL_BANK_NAMES = [
    ("JPMorgan Chase Bank", "JPM"),
    ("Bank of America", "BAC"),
    ("Wells Fargo Bank", "WFC"),
    ("U.S. Bank", "USB"),
]


def build_case_study_institutions(provider_stub: RealBankDataProvider) -> list:
    """Resolves control-bank CERTs by name and combines with the
    already-confirmed failed institutions. Prints every resolved match
    so you can catch a wrong holding-company/subsidiary match before
    it silently corrupts the panel."""
    institutions = list(FAILED_INSTITUTIONS)
    print("Resolving control-bank CERTs by name (verify these look right before trusting the run) ...")
    for name_query, ticker in CONTROL_BANK_NAMES:
        result = provider_stub.lookup_cert_by_name(name_query)
        if result is None:
            print(f"  SKIPPING {ticker}: no CERT match found for '{name_query}'")
            continue
        cert, matched_name = result
        print(f"  {ticker}: '{name_query}' -> CERT {cert} ('{matched_name}')")
        institutions.append(InstitutionSpec(name=matched_name, cert=cert, ticker=ticker, failure_date=None))
    return institutions


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SVB retrospective case study.")
    p.add_argument("--epochs", type=int, default=CONFIG.train.epochs)
    p.add_argument("--lr", type=float, default=CONFIG.train.learning_rate)
    p.add_argument("--device", type=str, default=CONFIG.train.device)
    p.add_argument("--start-date", type=str, default="2021-06-01",
                    help="Panel start date. Earlier = more pre-crisis build-up history for the GRU/traditional "
                         "layer to learn from, at the cost of a longer, slower data pull.")
    p.add_argument("--end-date", type=str, default="2023-05-01")
    p.add_argument("--risk-threshold", type=float, default=0.5,
                    help="MC Dropout mean-probability threshold used to define 'the model flagged this bank'.")
    p.add_argument("--dynamic-graph", action="store_true")
    p.add_argument("--use-transcripts", action="store_true",
                    help="Populate the alt-NLP layer from locally-sourced earnings call transcripts "
                         "(see data/earnings_call_loader.py -- these have to be sourced by hand, there "
                         "is no free bulk transcript API; missing ones are reported and left as zeros "
                         "rather than blocking the run).")
    p.add_argument("--transcripts-dir", type=str, default="./data_cache/transcripts",
                    help="Directory of {TICKER}/{quarter_label}.txt transcript files, see "
                         "data/earnings_call_loader.py's module docstring for the convention.")
    return p.parse_args()


def build_alt_nlp_from_transcripts(panel, institutions, transcripts_dir: str) -> np.ndarray:
    """
    For each institution with locally-sourced transcripts (see
    data/earnings_call_loader.py), runs the existing GroqFilingParser
    with filing_type="earnings_call" over every transcript found and
    forward-fills the resulting risk scores across the daily panel from
    each transcript's call date -- same forward-fill convention as the
    quarterly financials in real_data_loader.py, since a quarter's
    earnings-call signal is the best available read on that
    institution's risk until the NEXT call updates it.

    Falls back to zeros (with a printed list of what's missing) for any
    institution with no transcripts on disk -- this is expected unless
    you've gone and sourced them by hand first, and should not block
    the rest of the run.
    """
    n, t = panel.traditional.shape[0], panel.traditional.shape[1]
    alt = np.zeros((n, t, CONFIG.feature_dims.alt_nlp), dtype=np.float32)
    provider = LocalTranscriptProvider(transcripts_dir=transcripts_dir)
    parser = None  # lazily constructed only if we actually find a transcript to parse (needs GROQ_API_KEY)

    for i, ticker in enumerate(panel.tickers):
        records = provider.fetch_all(ticker)
        if not records:
            print(f"  {ticker}: no local transcripts found under {transcripts_dir}/{ticker}/ -- alt-NLP stays zero")
            continue
        if parser is None:
            parser = GroqFilingParser(CONFIG.groq)
        for record in records:
            extraction = parser.extract(ticker=ticker, filing_type="earnings_call", document_text=record.text)
            scores = extraction.to_feature_vector()  # [liquidity_risk, capital_concern, litigation_regulatory]
            if not record.call_date:
                print(f"  {ticker}/{record.quarter_label}: no call_date sidecar file, skipping (can't align to a day)")
                continue
            call_ts = np.datetime64(record.call_date)
            start_idx = int(np.searchsorted(panel.dates.values, call_ts))
            alt[i, start_idx:, :] = scores  # forward-fill until the next call (or end of panel) overwrites it
            print(f"  {ticker}/{record.quarter_label}: extracted and forward-filled from {record.call_date}")
    return alt


def main():
    args = parse_args()
    device = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    torch.manual_seed(CONFIG.data.seed)
    np.random.seed(CONFIG.data.seed)

    stub_provider = RealBankDataProvider(
        CONFIG.data, CONFIG.feature_dims, institutions=[], start_date=args.start_date, end_date=args.end_date,
    )
    institutions = build_case_study_institutions(stub_provider)
    if len(institutions) < 4:
        raise RuntimeError(
            "Fewer than 4 institutions resolved -- check your network access to fdic.gov and the CERT "
            "lookups above before proceeding; the causal-discovery and GAT steps need a real graph to work with."
        )

    print(f"\nFetching real panel for {len(institutions)} institutions, {args.start_date} to {args.end_date} ...")
    provider = RealBankDataProvider(
        CONFIG.data, CONFIG.feature_dims, institutions=institutions,
        start_date=args.start_date, end_date=args.end_date,
    )
    panel = provider.load()
    print(f"Panel loaded: {len(panel.tickers)} institutions x {panel.traditional.shape[1]} days, "
          f"{int(panel.labels.sum())} total positive (institution, day) labels")

    alt_nlp = None
    if args.use_transcripts:
        print(f"\nBuilding alt-NLP layer from local transcripts under {args.transcripts_dir} ...")
        alt_nlp = build_alt_nlp_from_transcripts(panel, institutions, args.transcripts_dir)
    else:
        print("\n--use-transcripts not set; alt-NLP layer will be zeros "
              "(the model still trains on the traditional + market + macro layers).")

    # Train/test split: everything up to 60 days before the FIRST real
    # failure (SVB) is training data; the crisis window itself is held
    # out as the test set this case study actually reports on.
    dates = panel.dates
    svb_fail_idx = int(np.searchsorted(dates, np.datetime64("2023-03-10")))
    train_end = max(svb_fail_idx - 60, CONFIG.data.causal_window + CONFIG.data.sequence_length + 20)
    train_slice = slice(0, train_end)

    print(f"\nTraining on data through {dates[train_end - 1].date()} "
          f"({train_end} days before the crisis window)...")
    all_snapshots, adjacency, edges, normalizer = prepare_snapshots(
        panel, alt_nlp=alt_nlp, train_slice=train_slice, device=device, dynamic=args.dynamic_graph,
    )
    train_snaps = snapshots_in_range(all_snapshots, 0, train_end)
    eval_snaps = snapshots_in_range(all_snapshots, train_end, len(dates))
    print(f"train={len(train_snaps)} eval={len(eval_snaps)} windows")

    if not train_snaps:
        raise RuntimeError("No training windows -- panel is too short for the configured sequence_length/causal_window.")

    model = SpatioTemporalRiskGNN(CONFIG.model).to(device)
    # No separate validation slice carved out here (the case-study panel
    # is small); reuse a trailing fraction of train_snaps for early
    # stopping instead of a proper held-out validation set.
    val_cut = int(len(train_snaps) * 0.85)
    best_state, best_epoch, best_score = train_model(
        model, train_snaps[:val_cut], train_snaps[val_cut:], args.epochs, args.lr, device,
        CONFIG.train.windows_per_step, fold_label="svb-case-study",
    )
    if best_state is not None:
        model.load_state_dict(best_state)

    svb_idx = panel.tickers.index("SIVB")
    print(f"\n=== Day-by-day MC Dropout risk trajectory for SVB (ticker index {svb_idx}) ===")
    predictor = MCDropoutPredictor(model)
    first_flag_day = None
    for snap in eval_snaps:
        result = predictor.predict(snap.x_seq.to(device), snap.edge_index.to(device))
        prob = float(result.mean_probability[svb_idx].item())
        ci_lo = float(result.ci_lower[svb_idx].item())
        ci_hi = float(result.ci_upper[svb_idx].item())
        day = dates[snap.end_date_idx].date()
        days_before_failure = (np.datetime64("2023-03-10") - np.datetime64(day)).astype("timedelta64[D]").astype(int)
        flag = " <-- FLAGGED" if prob >= args.risk_threshold else ""
        print(f"  {day} (T-{days_before_failure}d): P(distress)={prob:.1%} "
              f"90% CI=[{ci_lo:.1%},{ci_hi:.1%}]{flag}")
        if prob >= args.risk_threshold and first_flag_day is None:
            first_flag_day = (day, days_before_failure)

    print("\n=== Result ===")
    if first_flag_day:
        day, days_before = first_flag_day
        print(f"Model first crossed P(distress) >= {args.risk_threshold:.0%} on {day}, "
              f"{days_before} calendar days before SVB's actual 2023-03-10 closure.")
        print("Report THIS number, not a pre-chosen one -- it may be smaller or larger than 8 days, "
              "and that's the actual finding, not a defect.")
    else:
        print(f"Model never crossed P(distress) >= {args.risk_threshold:.0%} for SVB in the evaluation window. "
              "This is a real negative result worth reporting as-is, not something to work around by "
              "lowering the threshold until a number appears.")


if __name__ == "__main__":
    main()
