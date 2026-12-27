# Subspace Iteration Secant SGD

An experimental zero-order optimization approach exploring noise-based curvature estimation and low-rank SGD preconditioning.

The method uses perturbation-related signals to construct an approximate curvature matrix, extracts its dominant directions through incremental subspace iteration, and uses them to precondition SGD updates.

## Status

Experimental research prototype. Currently underperforms Adam in preliminary benchmarks. 
