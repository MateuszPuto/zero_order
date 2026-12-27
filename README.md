# Subspace Iteration Secant SGD

An experimental zero-order optimization approach exploring noise-based curvature estimation and low-rank SGD preconditioning.

The method uses perturbation-related signals to construct an approximate curvature matrix, extracts its dominant directions through incremental subspace iteration, and uses them to precondition SGD updates.

## Status

Experimental research prototype. Currently underperforms Adam in preliminary benchmarks. 

==========================================
WALL-CLOCK TIME BENCHMARK (60.0s Budget - Subspace Iteration)
==========================================
Baseline Adam:
  - Completed Steps: 1156
  - Final Loss:      2.0633
Subspace Iteration Secant (freq=10):
  - Completed Steps: 846
  - Final Loss:      2.9961
==========================================

==========================================
WALL-CLOCK TIME BENCHMARK (120.0s Budget - Subspace Iteration)
==========================================
Baseline Adam:
  - Completed Steps: 2654
  - Final Loss:      1.6199
Subspace Iteration Secant (freq=10):
  - Completed Steps: 1780
  - Final Loss:      2.8496
==========================================

