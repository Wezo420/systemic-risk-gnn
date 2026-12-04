"""
systemic_risk/cli.py
====================
Command-line entry point (installed as ``systemic-risk``).

    systemic-risk build-panel [--rebuild] [--frequency 1d|1h]
    systemic-risk walk-forward    # pooled out-of-sample benchmark vs CAMELS baselines
    systemic-risk svb             # retrospective SVB case study
    systemic-risk demo            # whole pipeline on a synthetic panel (no API keys)

`build-panel` needs TIINGO_API_KEY in `.env` (see .env.example); every other
data source used by the core pipeline is keyless. `--xai-brief` on `svb`
optionally asks a Groq-hosted LLM to narrate the results (needs GROQ_API_KEY).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from systemic_risk.config import get_config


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
        print("\n" + brief)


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
        p.add_argument("--out", default=out_default)

    p = sub.add_parser("build-panel", help="download/cache all four pillars and assemble the panel")
    common(p, "outputs")
    p.add_argument("--rebuild", action="store_true")
    p.set_defaults(func=cmd_build_panel)

    p = sub.add_parser("walk-forward", help="pooled out-of-sample benchmark vs CAMELS baselines")
    common(p, "outputs/walk_forward")
    p.add_argument("--folds", help="comma-separated fold numbers (default: all)")
    p.set_defaults(func=cmd_walk_forward)

    p = sub.add_parser("svb", help="retrospective SVB case study")
    common(p, "outputs/svb_case_study")
    p.add_argument("--xai-brief", action="store_true", help="optional Groq LLM narrative (needs GROQ_API_KEY)")
    p.set_defaults(func=cmd_svb)

    p = sub.add_parser("demo", help="synthetic end-to-end run, no API keys needed")
    common(p, "outputs/demo")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_demo)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
