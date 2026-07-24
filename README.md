# Dynamic Graph Neural Networks for Systemic Risk & Financial Contagion Modeling

Predicts bank-level financial distress 7 to 10 trading days in advance by modeling
contagion pathways across a banking network with a hybrid Graph Attention Network
(spatial) + Gated Recurrent Unit (temporal) architecture, enriched with an LLM-driven
alternative data layer and Monte Carlo Dropout uncertainty quantification.

## Architecture

```
                         FEATURE PYRAMID (per bank, per day)
   ┌─────────────────────────────────────────────────────────────────┐
   │ Traditional : CET1 ratio, leverage ratio, LCR, NSFR, ROA, NPL     │
   │ Market      : CDS spread, implied vol, credit spread, returns    │
   │ Macro       : VIX, yield curve, TED spread, credit-to-GDP gap    │
   │ Alt / NLP   : FinBERT headline sentiment, Groq 10-K risk scores  │
   └─────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
   ┌─────────────────────────────────────────────────────────────────┐
   │ CAUSAL EDGE DISCOVERY (utils/causal_discovery.py)                 │
   │   Rolling-window pairwise Granger causality on CDS spreads        │
   │   -> directed, stability-filtered causal skeleton (edge_index)    │
   └─────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
   ┌─────────────────────────────────────────────────────────────────┐
   │ SPATIAL BRAIN: Graph Attention Network (models/gat_gru.py)        │
   │   Learns per-neighbor, per-timestep contagion transmission        │
   │   strength (attention weight) over the causal skeleton            │
   └─────────────────────────────────────────────────────────────────┘
                                    │  (repeated once per day in window)
                                    ▼
   ┌─────────────────────────────────────────────────────────────────┐
   │ TEMPORAL BRAIN: GRU risk memory (models/gat_gru.py)                │
   │   Shared GRUCell tracks each node's accumulated risk trajectory   │
   └─────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
   ┌─────────────────────────────────────────────────────────────────┐
   │ MONTE CARLO DROPOUT (models/gat_gru.py)                            │
   │   N stochastic forward passes -> mean risk probability + CI        │
   └─────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
   ┌─────────────────────────────────────────────────────────────────┐
   │ XAI MODULE: Groq / Llama-3 70B (models/groq_xai_agent.py)          │
   │   Top-attention subgraph + probabilistic output -> natural        │
   │   language "Intelligence Brief" for a supervisory audience         │
   └─────────────────────────────────────────────────────────────────┘
```

## Directory structure

```
systemic_risk_gnn/
├── config.py                    # all hyperparameters, as typed dataclasses
├── requirements.txt
├── .env.example                 # copy to .env and fill in GROQ_API_KEY
├── data/
│   ├── data_loader.py            # traditional/market/macro layers (synthetic provider included)
│   ├── finbert_extractor.py       # FinBERT headline sentiment (Alt-data layer)
│   ├── groq_10k_parser.py         # Groq/Llama-3 IE over 10-Ks & earnings calls
│   └── feature_pyramid.py         # assembles + normalizes all 4 layers, windows sequences
├── models/
│   ├── gat_gru.py                 # GAT (spatial) + GRU (temporal) + MC Dropout
│   └── groq_xai_agent.py          # Groq-powered Intelligence Brief generator
├── utils/
│   ├── causal_discovery.py         # Granger causality -> causal skeleton
│   └── graph_utils.py               # numpy/PyG bridging, attention-subgraph extraction
└── train.py                        # end-to-end training + evaluation entry point
```

## Setup

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # then edit .env and set GROQ_API_KEY=your_key_here
```

`GROQ_API_KEY` is only required for the two Groq-powered modules
(`data/groq_10k_parser.py`, `models/groq_xai_agent.py`) and for `train.py --use-nlp`.
The core GNN pipeline (causal discovery, GAT+GRU training, Monte Carlo Dropout) runs
fully offline against the built-in synthetic data provider without any API key.

## Running

```bash
# Quick end-to-end run on synthetic data (no API keys required)
python train.py --epochs 50

# Full run including live FinBERT + Groq alt-data extraction
python train.py --epochs 50 --use-nlp
```

This will:
1. Generate (or load a cached) synthetic multi-bank panel.
2. Run Granger causality discovery to build the causal skeleton.
3. Train the GAT+GRU model with early stopping on validation AUPRC.
4. Evaluate on a held-out, chronologically-split test set.
5. Run Monte Carlo Dropout on the most recent test snapshot and print a
   sample probabilistic risk report.

Each module is also independently runnable as a smoke test, e.g.
`python -m models.gat_gru`, `python -m utils.causal_discovery`,
`python -m data.feature_pyramid`.

## Generating an Intelligence Brief

After training, combine the MC Dropout output and the GAT's top-attention neighbors
(see `utils/graph_utils.top_attention_subgraph`) into an `IntelligenceBriefInput` and
pass it to `GroqXAIAgent.generate_brief` (see the `__main__` block in
`models/groq_xai_agent.py` for a complete worked example).

## Important: synthetic data disclaimer

`data/data_loader.py` ships a `SyntheticMarketDataProvider` that generates a
physically-plausible panel (mean-reverting + jump-diffusion latent stress factor,
bank-specific fragility loadings, lagged contagion propagation) so the entire
pipeline is runnable end-to-end without paid data licenses. It is **not** real
market data. For production use, implement a new class satisfying the
`MarketDataProvider` interface in `data/data_loader.py` that sources from a real
vendor (Bloomberg BQL, Refinitiv Eikon, SEC EDGAR, FRED, etc.) -- no other module
needs to change, since everything downstream depends only on the `RawPanel`
interface, not on how it was produced.

## Design notes / financial intuition

Every non-trivial modeling choice is explained inline in the source as a docstring
or comment at the point it's made, including:
- why Granger causality (not correlation) defines the graph edges
- why GAT attention is a reasonable proxy for contagion transmission strength
- why the GRU is node-weight-shared rather than one-GRU-per-bank
- why Monte Carlo Dropout's *interval width*, not just its mean, is itself a risk
  signal worth reporting to a risk committee
- why the LLM layers (FinBERT vs. Groq/Llama-3) are split by document length/frequency
  rather than both handled by one model
