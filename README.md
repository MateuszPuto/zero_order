# Subspace Iteration Secant SGD

An experimental zero-order optimization approach exploring noise-based curvature estimation and low-rank SGD preconditioning.

The method uses perturbation-related signals to construct an approximate curvature matrix, extracts its dominant directions through incremental subspace iteration, and uses them to precondition SGD updates.

## Status

Experimental research prototype. Currently underperforms Adam in preliminary benchmarks. 

### Results

WALL-CLOCK TIME BENCHMARK (60.0s Budget - Subspace Iteration)
* Baseline Adam:
  - Completed Steps: 1156
  - Final Loss:      2.0633
* Subspace Iteration Secant (freq=10):
  - Completed Steps: 846
  - Final Loss:      2.9961

WALL-CLOCK TIME BENCHMARK (120.0s Budget - Subspace Iteration)
* Baseline Adam:
  - Completed Steps: 2654
  - Final Loss:      1.6199
* Subspace Iteration Secant (freq=10):
  - Completed Steps: 1780
  - Final Loss:      2.8496

However, Subspace method can reach similar validation loss given more training time, while generalizing better in long horizon optimization task: 

Run 1/36: Adam, seed=42
  * Adam     | d= 64 | params= 265,600 | B= 8 S= 64 | 15s | steps=   758 | train=2.5054 | val=2.5218
  * Adam     | d= 64 | params= 265,600 | B= 8 S= 64 | 30s | steps=  1570 | train=2.1179 | val=2.5963
  * Adam     | d= 64 | params= 265,600 | B= 8 S= 64 | 60s | steps=  3223 | train=1.4118 | val=3.4183
  * Adam     | d= 64 | params= 265,600 | B= 8 S= 64 | 90s | steps=  5075 | train=1.0004 | val=4.2867
  * Adam     | d= 64 | params= 265,600 | B= 8 S= 64 | 120s | steps=  6829 | train=0.6931 | val=5.3447
  * Adam     | d= 64 | params= 265,600 | B= 8 S= 64 | 180s | steps= 10367 | train=0.4511 | val=7.3918
  * Adam     | d= 64 | params= 265,600 | B= 8 S= 64 | 240s | steps= 13840 | train=0.2999 | val=8.5541
  * Adam     | d= 64 | params= 265,600 | B= 8 S= 64 | 300s | steps= 17088 | train=0.2666 | val=9.0302
  * Adam     | d= 64 | params= 265,600 | B= 8 S= 64 | 360s | steps= 20693 | train=0.2241 | val=9.5149
  * Adam     | d= 64 | params= 265,600 | B= 8 S= 64 | 420s | steps= 25136 | train=0.1959 | val=9.9636
  * Adam     | d= 64 | params= 265,600 | B= 8 S= 64 | 480s | steps= 30656 | train=0.1765 | val=10.3681
  * Adam     | d= 64 | params= 265,600 | B= 8 S= 64 | 540s | steps= 36113 | train=0.1645 | val=10.5954
  * Adam     | d= 64 | params= 265,600 | B= 8 S= 64 | 600s | steps= 41237 | train=0.1478 | val=10.9251
  * Adam     | d= 64 | params= 265,600 | B= 8 S= 64 | 660s | steps= 46027 | train=0.1466 | val=11.3091
  * Adam     | d= 64 | params= 265,600 | B= 8 S= 64 | 720s | steps= 50632 | train=0.1392 | val=11.6025
  * Adam     | d= 64 | params= 265,600 | B= 8 S= 64 | 780s | steps= 55358 | train=0.1301 | val=11.8163
  * Adam     | d= 64 | params= 265,600 | B= 8 S= 64 | 840s | steps= 60117 | train=0.1294 | val=12.0754
  * Adam     | d= 64 | params= 265,600 | B= 8 S= 64 | 900s | steps= 64569 | train=0.1252 | val=12.4313
  * Adam     | d= 64 | params= 265,600 | B= 8 S= 64 | 1200s | steps= 85105 | train=0.1101 | val=13.0341

Run 2/36: Subspace, seed=42
  * Subspace | d= 64 | params= 265,600 | B= 8 S= 64 | 15s | steps=   425 | train=3.4062 | val=3.2095
  * Subspace | d= 64 | params= 265,600 | B= 8 S= 64 | 30s | steps=   851 | train=3.0949 | val=3.0494
  * Subspace | d= 64 | params= 265,600 | B= 8 S= 64 | 60s | steps=  1703 | train=3.0955 | val=2.9080
  * Subspace | d= 64 | params= 265,600 | B= 8 S= 64 | 90s | steps=  2553 | train=2.8633 | val=2.8332
  * Subspace | d= 64 | params= 265,600 | B= 8 S= 64 | 120s | steps=  3410 | train=2.8246 | val=2.7866
  * Subspace | d= 64 | params= 265,600 | B= 8 S= 64 | 180s | steps=  5122 | train=2.8160 | val=2.7257
  * Subspace | d= 64 | params= 265,600 | B= 8 S= 64 | 240s | steps=  6828 | train=2.8164 | val=2.6930
  * Subspace | d= 64 | params= 265,600 | B= 8 S= 64 | 300s | steps=  8530 | train=2.6739 | val=2.6664
  * Subspace | d= 64 | params= 265,600 | B= 8 S= 64 | 360s | steps= 10244 | train=2.6946 | val=2.6466
  * Subspace | d= 64 | params= 265,600 | B= 8 S= 64 | 420s | steps= 11953 | train=2.7323 | val=2.6380
  * Subspace | d= 64 | params= 265,600 | B= 8 S= 64 | 480s | steps= 13655 | train=2.6552 | val=2.6245
  * Subspace | d= 64 | params= 265,600 | B= 8 S= 64 | 540s | steps= 15356 | train=2.5836 | val=2.6116
  * Subspace | d= 64 | params= 265,600 | B= 8 S= 64 | 600s | steps= 17066 | train=2.6615 | val=2.6068
  * Subspace | d= 64 | params= 265,600 | B= 8 S= 64 | 660s | steps= 18779 | train=2.6138 | val=2.6015
  * Subspace | d= 64 | params= 265,600 | B= 8 S= 64 | 720s | steps= 20488 | train=2.5835 | val=2.5918
  * Subspace | d= 64 | params= 265,600 | B= 8 S= 64 | 780s | steps= 22202 | train=2.6071 | val=2.5848
  * Subspace | d= 64 | params= 265,600 | B= 8 S= 64 | 840s | steps= 23906 | train=2.5746 | val=2.5847
  * Subspace | d= 64 | params= 265,600 | B= 8 S= 64 | 900s | steps= 25608 | train=2.5420 | val=2.5821
  * Subspace | d= 64 | params= 265,600 | B= 8 S= 64 | 1200s | steps= 34156 | train=2.4744 | val=2.5805


