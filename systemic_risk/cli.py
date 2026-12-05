"""
systemic_risk/cli.py
====================
Command-line entry point (installed as ``systemic-risk``).

    systemic-risk build-panel [--rebuild] [--frequency 1d|1h]
    systemic-risk walk-forward    # pooled out-of-sample benchmark vs CAMELS baselines
    systemic-risk crisis-2008     # supplementary 2007-09 crisis hold-out (trained on later data)
    systemic-risk svb             # retrospective SVB case study
    systemic-risk multi-seed --seeds 42,1,2,3   # seed-robustness of all three evaluations
    systemic-risk demo            # whole pipeline on a synthetic panel (no API keys)
    systemic-risk xai-brief --results-dir results   # LLM narrative of SAVED SVB results (GROQ_API_KEY)

`--posthoc-weekly-graph` re-runs any command with the weekly Granger graph
(config.POSTHOC_WEEKLY_GRAPH). That specification was chosen AFTER the test
periods had been scored, so its outputs go to a separate, clearly labelled
directory and must be reported as post-hoc.

`build-panel` needs TIINGO_API_KEY in `.env` (see .env.example); every other
data source used by the core pipeline is keyless. `--xai-brief` on `svb`
optionally asks a Groq-hosted LLM to narrate the results (needs GROQ_API_KEY).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from systemic_risk.config import POSTHOC_WEEKLY_GRAPH, get_config

POSTHOC_NOTE = ("POST-HOC RE-RUN: graph specification config.POSTHOC_WEEKLY_GRAPH (weekly returns, 3-year window, "
                "per-pair p<0.05) was chosen after the original test periods had been scored; not a pre-registered "
                "out-of-sample result.")


def _print_text(text: str) -> None:
    """Print LLM output safely on consoles without UTF-8 (e.g. Windows cp1252)."""
    import sys
    enc = sys.stdout.encoding or "utf-8"
    print(text.encode(enc, errors="replace").decode(enc, errors="replace"))


def _apply_overrides(cfg, args) -> None:
    if getattr(args, "frequency", None):
        cfg.data.frequency = args.frequency
    if getattr(args, "device", None):
        cfg.train.device = args.device
    if getattr(args, "epochs", None):
        cfg.train.epochs = args.epochs
    if getattr(args, "mc_passes", None):
        cfg.model.mc_passes = args.mc_passes
    if getattr(args, "no_tune", False):
        cfg.eval.tuning_grid = ({},)          # defaults only, no nested selection
    if getattr(args, "posthoc_weekly_graph", False):
        for key, value in POSTHOC_WEEKLY_GRAPH.items():
            section, name = key.split(".")
            setattr(getattr(cfg, section), name, value)
        cfg.eval.run_note = POSTHOC_NOTE
        if args.out == args.out_default:      # never overwrite the pre-registered outputs
            args.out = str(Path(args.out).parent / "posthoc_weekly_graph" / Path(args.out).name)


def cmd_build_panel(args) -> None:
    from systemic_risk.data.panel import load_or_build_panel
    cfg = get_config()
    _apply_overrides(cfg, args)
    p = load_or_build_panel(cfg, rebuild=args.rebuild)
    print(f"panel: {p.n_nodes} banks x {p.n_steps} steps ({p.dates[0].date()}..{p.dates[-1].date()})")
    print(f"labelled bank-days: {int(p.label_mask.sum())}, positives: {int(p.labels[p.label_mask].sum())}, "
          f"events: {len(p.events)}")


def cmd_walk_forward(args) -> None:
    from systemic_risk.data.panel import load_or_build_panel
    from systemic_risk.evaluation.walk_forward import run_walk_forward
    cfg = get_config()
    _apply_overrides(cfg, args)
    folds = [int(f) for f in args.folds.split(",")] if args.folds else None
    run_walk_forward(load_or_build_panel(cfg), cfg, out_dir=args.out, folds=folds)


def cmd_crisis_2008(args) -> None:
    from systemic_risk.data.panel import load_or_build_panel
    from systemic_risk.evaluation.walk_forward import holdout_boundaries, run_walk_forward
    cfg = get_config()
    _apply_overrides(cfg, args)
    panel = load_or_build_panel(cfg)
    run_walk_forward(panel, cfg, out_dir=args.out, fold_specs=holdout_boundaries(panel, cfg), label="crisis_2008")


def cmd_multi_seed(args) -> None:
    from systemic_risk.data.panel import load_or_build_panel
    from systemic_risk.evaluation.multi_seed import run_multi_seed
    cfg = get_config()
    _apply_overrides(cfg, args)
    seeds = [int(s) for s in args.seeds.split(",")]
    run_multi_seed(load_or_build_panel(cfg), cfg, seeds, out_dir=args.out)


def cmd_svb(args) -> None:
    from systemic_risk.data.panel import load_or_build_panel
    from systemic_risk.evaluation.svb_case_study import run_svb_case_study
    cfg = get_config()
    _apply_overrides(cfg, args)
    results = run_svb_case_study(load_or_build_panel(cfg), cfg, out_dir=args.out)
    if args.xai_brief:
        from systemic_risk.extras.groq_xai_agent import generate_case_study_brief
        brief = generate_case_study_brief(results)
        (Path(args.out) / "svb_brief.md").write_text(brief, encoding="utf-8")
        _print_text("\n" + brief)


def cmd_xai_brief(args) -> None:
    """Narrate an existing svb_results.json without re-running (and so re-scoring) the case study."""
    import json
    from systemic_risk.extras.groq_xai_agent import generate_case_study_brief
    d = Path(args.results_dir)
    results = json.loads((d / "svb_results.json").read_text(encoding="utf-8"))
    results["output_dir"] = str(d)            # svb_trajectory.csv sits next to the JSON
    brief = generate_case_study_brief(results, as_of=args.as_of)
    if results.get("run_note"):
        brief = f"> {results['run_note']}\n\n" + brief
    (d / "svb_brief.md").write_text(brief, encoding="utf-8")
    _print_text(brief)


def cmd_demo(args) -> None:
    """End-to-end run on synthetic data: exercises every component, proves the wiring, needs no keys."""
    from systemic_risk.data.synthetic import make_synthetic_panel
    from systemic_risk.evaluation.walk_forward import run_walk_forward
    cfg = get_config()
    _apply_overrides(cfg, args)
    cfg.train.epochs = args.epochs or 5
    cfg.model.mc_passes = args.mc_passes or 10
    cfg.eval.bootstrap_samples = 100
    panel = make_synthetic_panel(n_banks=12, n_days=1500, seed=args.seed)
    d = panel.dates
    cfg.eval.test_starts = (str(d[900].date()), str(d[1200].date()))
    cfg.eval.test_end = str(d[-1].date())
    cfg.granger.edge_window_days = 126
    run_walk_forward(panel, cfg, out_dir=args.out)
    print("\n(synthetic data -- these numbers demonstrate the pipeline, they are not results)")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="systemic-risk", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, out_default):
        p.add_argument("--frequency", choices=["1d", "1h"])
        p.add_argument("--device", help="cuda or cpu (default: auto)")
        p.add_argument("--epochs", type=int)
        p.add_argument("--mc-passes", type=int)
        p.add_argument("--no-tune", action="store_true",
                       help="skip nested validation selection over EvalConfig.tuning_grid (defaults only)")
        p.add_argument("--posthoc-weekly-graph", action="store_true",
                       help="use config.POSTHOC_WEEKLY_GRAPH (post-hoc; written to a separate labelled directory)")
        p.add_argument("--out", default=out_default)
        p.set_defaults(out_default=out_default)

    p = sub.add_parser("build-panel", help="download/cache all four pillars and assemble the panel")
    common(p, "outputs")
    p.add_argument("--rebuild", action="store_true")
    p.set_defaults(func=cmd_build_panel)

    p = sub.add_parser("walk-forward", help="pooled out-of-sample benchmark vs CAMELS baselines")
    common(p, "outputs/walk_forward")
    p.add_argument("--folds", help="comma-separated fold numbers (default: all)")
    p.set_defaults(func=cmd_walk_forward)

    p = sub.add_parser("crisis-2008", help="supplementary 2007-09 crisis hold-out, trained on post-crisis data")
    common(p, "outputs/crisis_2008")
    p.set_defaults(func=cmd_crisis_2008)

    p = sub.add_parser("multi-seed", help="re-run all evaluations for several GNN seeds; report mean/std/range")
    common(p, "outputs/multi_seed")
    p.add_argument("--seeds", default="42,1,2,3,4,5,6,7,8,9",
                   help="comma-separated seeds (42 = the pre-registered default)")
    p.set_defaults(func=cmd_multi_seed)

    p = sub.add_parser("svb", help="retrospective SVB case study")
    common(p, "outputs/svb_case_study")
    p.add_argument("--xai-brief", action="store_true", help="optional Groq LLM narrative (needs GROQ_API_KEY)")
    p.set_defaults(func=cmd_svb)

    p = sub.add_parser("xai-brief", help="Groq LLM narrative of saved SVB results (needs GROQ_API_KEY)")
    p.add_argument("--results-dir", default="results", help="folder holding svb_results.json + svb_trajectory.csv")
    p.add_argument("--as-of", help="trajectory date to narrate (default: last evaluated day)")
    p.set_defaults(func=cmd_xai_brief)

    p = sub.add_parser("demo", help="synthetic end-to-end run, no API keys needed")
    common(p, "outputs/demo")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_demo)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
