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
its actual 2023-03-10 closure, on which (a) the model's Monte Carlo
Dropout mean probability crosses `--risk-threshold`, and (b) its GAT
attention weights on incoming causal neighbors shift materially from
a calibrated calm-period baseline (see utils/attention_monitor.py --
this used to be promised in this docstring but not actually
implemented; it now is). It ALSO reports both numbers against a real
CAMELS-style traditional-ratio baseline (see models/camels_baseline.py),
which is what turns "a 7 to 10 day early warning advantage over
CAMELS" from an assertion into a checkable, run-it-yourself number.
Report whatever these actually turn out to be, whatever they are --
do not round toward a pre-chosen "8 days" figure. See the module-level
notes in models/camels_baseline.py and utils/attention_monitor.py for
why a clean day-(-8) signal from the March 8 disclosure specifically
is not guaranteed to be there: the acute trigger was only ~2 days
before failure, so if there IS an early signal, it more plausibly
comes from the slower-moving traditional-layer ratios (deposit
concentration, unrealized securities losses) than from a single sharp
jump.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from config import CONFIG
from data.real_data_loader import RealBankDataProvider, InstitutionSpec
from data.feature_pyramid import FeaturePyramidBuilder, make_sequence_windows
from data.earnings_call_loader import LocalTranscriptProvider
from data.groq_10k_parser import GroqFilingParser
from data.alt_nlp_pipeline import build_alt_nlp_layer
from models.gat_gru import SpatioTemporalRiskGNN, MCDropoutPredictor
from models.camels_baseline import CamelsBaseline, compare_lead_time, compare_detection_quality
from utils.attention_monitor import AttentionShiftDetector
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

# Control banks: resolved DYNAMICALLY by name at runtime via
# RealBankDataProvider.lookup_cert_by_name() (see below) -- this now
# actually does what an earlier version of this file's comment
# claimed but the code never did (the CERTs were hardcoded directly
# with no lookup call at all). CONTROL_BANK_NAME_QUERIES is the search
# input to that live lookup; KNOWN_CONTROL_BANK_CERTS_FALLBACK is used
# ONLY if the live FDIC API is unreachable, and is clearly logged as a
# fallback (not silently substituted) so a stale offline run is never
# mistaken for a freshly verified one.
CONTROL_BANK_NAME_QUERIES = [
    ("JPMorgan Chase Bank, National Association", "JPM"),
    ("Bank of America, National Association", "BAC"),
    ("Wells Fargo Bank, National Association", "WFC"),
    ("U.S. Bank National Association", "USB"),
]

KNOWN_CONTROL_BANK_CERTS_FALLBACK = {
    "JPM": ("628", "JPMorgan Chase Bank, National Association"),
    "BAC": ("3510", "Bank of America, National Association"),
    "WFC": ("3511", "Wells Fargo Bank, National Association"),
    "USB": ("6548", "U.S. Bank National Association"),
}


def build_case_study_institutions(provider: RealBankDataProvider) -> list:
    institutions = list(FAILED_INSTITUTIONS)
    print("Resolving control-bank CERTs dynamically via FDIC BankFind (lookup_cert_by_name) ...")
    for name_query, ticker in CONTROL_BANK_NAME_QUERIES:
        result = provider.lookup_cert_by_name(name_query, active_only=True)
        if result is not None:
            cert, matched_name = result
            print(f"  {ticker}: CERT {cert}  (live match: '{matched_name}') -- verify this looks right "
                  f"before trusting it, per lookup_cert_by_name's docstring")
        else:
            fallback = KNOWN_CONTROL_BANK_CERTS_FALLBACK.get(ticker)
            if fallback is None:
                print(f"  ERROR: no live match and no fallback for {ticker}; skipping this control bank")
                continue
            cert, matched_name = fallback
            print(f"  {ticker}: CERT {cert}  (FALLBACK -- live FDIC lookup failed this run, using a "
                  f"cached value that was verified previously but NOT re-verified now)")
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
    p.add_argument("--use-nlp", action="store_true",
                    help="Populate the alt-NLP layer from REAL sources: FinBERT sentiment over real "
                         "news headlines (free, no key) plus, depending on the flags below, real 10-Ks "
                         "and/or real earnings-call transcripts run through Groq extraction.")
    p.add_argument("--use-10k", action="store_true",
                    help="With --use-nlp: fetch each institution's most recent real 10-K from SEC EDGAR "
                         "(free, no key) for the liquidity/capital-concern columns. Needs GROQ_API_KEY.")
    p.add_argument("--use-transcripts", action="store_true",
                    help="With --use-nlp: also extract from earnings-call transcripts. Reads whatever is "
                         "already saved locally under --transcripts-dir (see data/earnings_call_loader.py's "
                         "file convention); combine with --scrape-transcripts to auto-populate that "
                         "directory first via web search instead of sourcing transcripts by hand.")
    p.add_argument("--scrape-transcripts", action="store_true",
                    help="Before training, attempt to AUTOMATICALLY source each institution's transcripts "
                         "via data/transcript_scraper.py (Tavily search + Playwright fallback) into "
                         "--transcripts-dir, instead of requiring them to be hand-sourced first. Needs "
                         "TAVILY_API_KEY. Institutions/quarters it can't find a transcript for are left "
                         "for --use-transcripts to report as missing, same as the manual workflow.")
    p.add_argument("--transcripts-dir", type=str, default="./data_cache/transcripts",
                    help="Directory of {TICKER}/{quarter_label}.txt transcript files, see "
                         "data/earnings_call_loader.py's module docstring for the convention.")
    p.add_argument("--transcript-quarters", type=str, default="Q1-2022,Q2-2022,Q3-2022,Q4-2022,Q1-2023",
                    help="Comma-separated quarter_labels to attempt with --scrape-transcripts.")
    p.add_argument("--skip-camels", action="store_true",
                    help="Skip the CAMELS-style traditional-ratio baseline comparison (on by default -- "
                         "see models/camels_baseline.py -- this is what makes the 'early warning "
                         "advantage over CAMELS' claim checkable rather than asserted).")
    p.add_argument("--skip-attention-shift", action="store_true",
                    help="Skip the GAT attention-weight-shift anomaly detection (on by default -- see "
                         "utils/attention_monitor.py).")
    return p.parse_args()


def maybe_scrape_transcripts(institutions, transcripts_dir: str, quarter_labels: list) -> None:
    """
    If --scrape-transcripts was passed, attempts to auto-populate
    `transcripts_dir` via data/transcript_scraper.py's Tavily+Playwright
    pipeline BEFORE the real build_alt_nlp_layer call reads whatever
    ended up on disk -- same file convention, so this is purely a
    "fill in the directory automatically instead of by hand" step.
    """
    from data.transcript_scraper import WebSourcedTranscriptProvider
    scraper = WebSourcedTranscriptProvider(transcripts_dir=transcripts_dir)
    for inst in institutions:
        print(f"  Scraping transcripts for {inst.ticker} ({', '.join(quarter_labels)}) ...")
        scraper.fetch_for_quarters(inst.ticker, quarter_labels)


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

    camels_result = None
    if not args.skip_camels:
        print("\nComputing the CAMELS-style traditional-ratio baseline (see models/camels_baseline.py) ...")
        camels_result = CamelsBaseline().compute(panel)
        print(f"  Components used: {camels_result.components_used}")
        print(f"  CAMELS flag rate across the full panel: {camels_result.flags.mean():.3%}")

    alt_nlp = None
    if args.use_nlp:
        if args.scrape_transcripts:
            print(f"\nAuto-sourcing transcripts via Tavily/Playwright into {args.transcripts_dir} ...")
            quarter_labels = [q.strip() for q in args.transcript_quarters.split(",") if q.strip()]
            maybe_scrape_transcripts(institutions, args.transcripts_dir, quarter_labels)

        transcript_provider = None
        if args.use_transcripts:
            transcript_provider = LocalTranscriptProvider(transcripts_dir=args.transcripts_dir)
            missing = transcript_provider.list_missing(
                [inst.ticker for inst in institutions],
                [q.strip() for q in args.transcript_quarters.split(",") if q.strip()],
            )
            if missing:
                print(f"  NOTE: no transcript on disk for {len(missing)} (ticker, quarter) pairs "
                      f"(these stay zero for the transcript-derived columns): {missing}")

        print(f"\nBuilding alt-NLP layer from real sources (news"
              + (" + 10-K" if args.use_10k else "") + (" + transcripts" if args.use_transcripts else "") + ") ...")
        company_names = {inst.ticker: inst.name for inst in institutions}
        alt_nlp = build_alt_nlp_layer(
            panel, CONFIG, company_names=company_names, use_news=True, use_10k=args.use_10k,
            transcript_provider=transcript_provider,
        )
    else:
        print("\n--use-nlp not set; alt-NLP layer will be zeros "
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

    # --- Attention-shift baseline: fit on the CALMEST available
    # stretch of training data (the tail of train_snaps, right before
    # the held-out eval window starts) -- see utils/attention_monitor.py.
    # This mirrors the same "calibrate once on historical data, then
    # hold fixed" discipline used everywhere else in this project.
    attention_result = None
    shift_detector = AttentionShiftDetector()
    if not args.skip_attention_shift:
        baseline_window = train_snaps[-30:] if len(train_snaps) >= 30 else train_snaps
        baseline_attn = []
        model.eval()
        with torch.no_grad():
            for snap in baseline_window:
                _, attentions = model(snap.x_seq.to(device), snap.edge_index.to(device), return_attention=True)
                first_layer_edge_index, first_layer_weights = attentions[0]  # layer 0: raw feature-level contagion attention
                baseline_attn.append((first_layer_edge_index, first_layer_weights))
        try:
            baseline_stats = shift_detector.fit_baseline(baseline_attn, target_node=svb_idx)
        except ValueError as e:
            print(f"  WARNING: could not fit an attention-shift baseline ({e}); skipping this detector.")
            args.skip_attention_shift = True

    print(f"\n=== Day-by-day MC Dropout risk trajectory for SVB (ticker index {svb_idx}) ===")
    predictor = MCDropoutPredictor(model)
    first_flag_day = None
    eval_probs, eval_day_strs, eval_attn_snapshots, eval_full_probs = [], [], [], []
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

        eval_probs.append(prob)
        eval_day_strs.append(str(day))
        eval_full_probs.append(result.mean_probability.cpu().numpy())  # [N] -- reused below, not recomputed
        if not args.skip_attention_shift:
            with torch.no_grad():
                model.eval()
                _, attentions = model(snap.x_seq.to(device), snap.edge_index.to(device), return_attention=True)
                eval_attn_snapshots.append((str(day), attentions[0][0], attentions[0][1]))

    if not args.skip_attention_shift and eval_attn_snapshots:
        print(f"\n=== Attention-weight-shift detection for SVB ===")
        attention_result = shift_detector.detect(eval_attn_snapshots, target_node=svb_idx,
                                                   baseline_stats=baseline_stats, tickers=panel.tickers)
        print(f"  Baseline (calm-period) max incoming attention weight: "
              f"{attention_result.baseline_max_weight_mean:.3f} +/- {attention_result.baseline_max_weight_std:.3f}")
        print(f"  Baseline (calm-period) attention entropy: "
              f"{attention_result.baseline_entropy_mean:.3f} +/- {attention_result.baseline_entropy_std:.3f}")
        if attention_result.first_shift_date:
            shift_ts = np.datetime64(attention_result.first_shift_date)
            days_before = (np.datetime64("2023-03-10") - shift_ts).astype("timedelta64[D]").astype(int)
            snap_at_shift = attention_result.snapshots[attention_result.first_shift_index]
            print(f"  First material attention-concentration shift detected on "
                  f"{attention_result.first_shift_date} (T-{days_before}d before failure)")
            print(f"    max_weight={snap_at_shift.max_weight:.3f}, entropy={snap_at_shift.entropy:.3f}, "
                  f"top incoming neighbors: {snap_at_shift.top_neighbors}")
        else:
            print("  No material attention-concentration shift detected in the evaluation window -- "
                  "a real negative result, not a defect to explain away.")

    print("\n=== Result: MC Dropout probability threshold ===")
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

    # --- CAMELS comparison: the actual "early warning advantage" number ---
    if camels_result is not None:
        print("\n=== Result: GNN vs. CAMELS-style baseline (the actual early-warning-advantage numbers) ===")
        eval_dates_idx = pd.DatetimeIndex(eval_day_strs)
        comparison = compare_lead_time(
            dates=dates, ticker="SIVB", failure_date="2023-03-10",
            gnn_probs=np.array(eval_probs), eval_dates=eval_dates_idx,
            camels_flags=camels_result.flags[svb_idx], gnn_threshold=args.risk_threshold,
        )
        print(f"  GNN first flagged:    {comparison.gnn_first_flag_day} "
              f"({comparison.gnn_lead_days} days before failure)" if comparison.gnn_lead_days is not None
              else "  GNN never flagged SIVB in the evaluation window.")
        print(f"  CAMELS first flagged: {comparison.camels_first_flag_day} "
              f"({comparison.camels_lead_days} days before failure)" if comparison.camels_lead_days is not None
              else "  CAMELS never flagged SIVB in the evaluation window.")
        if comparison.advantage_days is not None:
            print(f"  --> GNN early-warning advantage over CAMELS: {comparison.advantage_days} days "
                  f"(report this number, not a pre-chosen '7 to 10 days' figure)")
        else:
            print("  --> Advantage undefined: at least one of the two models never flagged SIVB. "
                  "Report this honestly rather than substituting a number.")

        # Aggregate quality comparison across every institution/day in
        # the eval window (not just SVB's single trajectory) -- this
        # is the number that's actually defensible to cite in
        # aggregate, same "report the pooled number, not one lucky
        # split" principle train.py's --walk-forward mode already uses.
        # Built day-by-day from each snapshot's OWN end_date_idx (not a
        # raw panel.labels[:, train_end:].flatten()) so the GNN, CAMELS,
        # and label arrays stay aligned in the same (day, institution)
        # order -- a plain flatten() would put labels in institution-
        # major order while the GNN probabilities below are naturally
        # produced in day-major order, silently misaligning the AUROC.
        eval_end_indices = [s.end_date_idx for s in eval_snaps]
        eval_labels_full = np.concatenate([panel.labels[:, idx] for idx in eval_end_indices]) if eval_end_indices else np.array([])
        eval_camels_scores = np.concatenate(
            [camels_result.composite_score[:, idx] for idx in eval_end_indices]
        ) if eval_end_indices else np.array([])
        eval_gnn_probs_full = np.concatenate(eval_full_probs) if eval_full_probs else np.array([])
        if eval_gnn_probs_full.size == eval_labels_full.size and eval_gnn_probs_full.size > 0:
            quality = compare_detection_quality(eval_gnn_probs_full, eval_camels_scores, eval_labels_full)
            print(f"  Pooled eval-window AUROC/AUPRC -- GNN: auroc={quality['gnn_auroc']:.3f} "
                  f"auprc={quality['gnn_auprc']:.3f} | CAMELS: auroc={quality['camels_auroc']:.3f} "
                  f"auprc={quality['camels_auprc']:.3f}")


if __name__ == "__main__":
    main()
