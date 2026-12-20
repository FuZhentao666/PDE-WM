# Auditing a decision at a fixed arrival

This offline packet concerns selected development trajectories. The input fields are canonical binary data for a discrete Galerkin RK4 problem. The risk statements about exact real arithmetic do not bound spatial or temporal truncation relative to a physical flow. No seeds from the held-out refits are needed. The packet has no network, simulator or model download dependency.

Use Python 3.11 or newer and NumPy. Unpack in a clean directory and work from there. Use a new output directory each time.

```sh
python -I -B decisions.py --out checked
```

The default path verifies file digests and then uses stored polynomial and interval coefficients. It checks ordering, directions, costs, the switching law, integer upper and lower bounds for action regret and feasible trees. See the three files starting with `last_` and the 715 rows in `queries.csv`. For an optional plot, install Matplotlib and run

```sh
python -I -B risk_last_plot.py checked figures
```

## Recompute the integer evidence

The default path trusts the integer integrator's recorded coefficients and radii. The following optional runs repeat integration from the supplied arrivals. Each `--replay` choice also performs the default checks.

```sh
python -I -B decisions.py --replay example --out examples
python -I -B decisions.py --replay star --out menu
```

The first recomputes both Local decisions at periods 493 and 494 in the figure with the warning. The second checks every distinct future in the illustrative menu at period 493 of fit 0, start 14. A full replay uses `--replay all` and is substantially more expensive. The reference implementation uses NumPy. If local compilation is available, a trusted library built from the supplied C source can speed up the transforms. On a GNU/Linux machine with GCC, use

```sh
python -B risk_fixed_fft.py ./checked.so
python -I -B decisions.py --replay all --kernel ./checked.so --out complete
```

The optional library first runs a parity test. Never supply an untrusted binary. The terminal and menu records include the proposal, actuation operator, field, present forcing and admissible clock. Replays integrate both the proposal and zero followed by zero. The identity of a training run, its history before arrival, the decision to select these histories and solver convergence beyond the stated grid are outside the scope of these replays.

## Reading the evidence

* `terminal.json` and `terminal.npz` hold 59 distinct arrivals. Some occur on both the immediate and the guarded policies. The discrete kernel propagates degrees one through three. Regret with a noisy warning is computed by `alert.py`.
* `menus.json` and `menus.npz` hold 143 proposals, accepted and rejected. Each menu has two labels per coordinate. Repeated prices on a hold and the three menus with a single legal date are intentional. A positive lower bound applies to the worst case on any larger support. Upper bounds apply only to the menu itself.
* A probability mass uses integer units of 2 to the power minus 40. For each budget the prior gives a lower bound by optimal weighted classification. The mixture gives an upper bound by evaluation on every vertex. The two bounds need not meet. The mean on the continuous support is a different objective.
* The current numerical kernels appear with the same function bodies as in the computation. The packet drops unrelated simulation code and timing records. The checksum file detects unintentional changes and cannot authenticate the author or the scientific claims.
