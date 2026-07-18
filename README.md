# Dual-Process Computational Model of Anchoring Bias

CS 6795: Cognitive Science — Term Project (Summer 2026)
Taeuk Kim (tkim629@gatech.edu), Georgia Institute of Technology

## Overview

A minimal computational implementation of the anchoring-and-adjustment account
of anchoring bias (Tversky & Kahneman, 1974; Epley & Gilovich, 2006). The model
has two stages mapped onto dual-process theory:

- **System 1 (automatic assimilation):** the initial estimate is a weighted
  average of the anchor and the agent's prior belief.
- **System 2 (effortful serial adjustment):** the estimate is adjusted toward
  the prior in noisy proportional steps, terminating when the estimate enters
  a plausible range (satisficing) or when the iteration budget — a proxy for
  processing capacity / time pressure — is exhausted.

A selective-accessibility comparison model (Mussweiler & Strack, 1999) is also
implemented, in which the anchor biases evidence sampling rather than serving
as an adjustment starting point.

## Files

| File | Description |
|---|---|
| `model.py` | Core model classes (`AdjustmentModel`, `SelectiveAccessibilityModel`) and the anchoring-index metric |
| `run_experiments.py` | Reproduces all four experiments and figures in the report |
| `test_model.py` | Unit tests for parameter edge cases (`python test_model.py`) |
| `demo.html` | Interactive browser demo (open directly in any browser, no dependencies) |
| `figures/` | Generated figures used in the report |
| `results.txt` | Numerical summary of the most recent run |

## Setup and execution

```bash
pip install numpy matplotlib
python run_experiments.py   # reproduce all results and figures
python test_model.py        # run the edge-case unit tests
```

Runs in under a minute on any machine. The random seed is fixed (6795) so all
reported numbers reproduce exactly.

## Experiments

1. **E1 — Calibration:** reproduce the Tversky & Kahneman (1974) UN-question
   medians (anchors 10/65 → medians 25/45) with a single parameter set.
2. **E2 — Generalization:** anchoring index across anchor distances, compared
   with the mean AI ≈ 0.49 of Jacowitz & Kahneman (1995).
3. **E3 — Core question:** anchor magnitude × processing capacity grid.
4. **E4 — Model comparison:** adjustment vs. selective accessibility under a
   capacity manipulation.
