"""
systemic_risk
=============
Spatiotemporal graph neural network (GAT + GRU) early-warning system for
bank distress and interbank contagion risk.

Sub-packages
------------
data        four-pillar data sources, labels and the point-in-time panel
features    Granger-causality feature screening + causal graph discovery
graph       dynamic graph-snapshot construction
models      GAT+GRU model, Monte Carlo Dropout, CAMELS-style baselines
training    training loop
evaluation  walk-forward benchmark, lead-time analysis, SVB case study
extras      optional LLM / web-sourcing tools (not needed by the core)
"""

__version__ = "2.0.0"
