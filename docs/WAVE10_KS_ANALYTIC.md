# How much of stationary KS control needs learning?

Secondary benchmark specified after seeing the development gains of the learned and FIR controllers, before inspecting any independent KS outcomes. No changes to the five existing declarations or the 187 directional tests. The same design is applied to the two development datasets (64 starts each) and to all 32 datasets of the separate [KS block study](WAVE10_KS_BLOCKS_PREREGISTRATION.md) (256 starts each). Keep them in separate tables. Withhold the latter results until both the 3,296 registered jobs and all 32 additional panels have finished. Any invalid outcomes or alarms count under the registered rules. Use the independently sampled block as the sole resampling unit. The new comparisons are descriptive.

## Physical information and controls

Each assignment runs seven policies on the same initial fields and observation noise at the eight original sites. Use CPU, 500 control periods of 0.2, the original KS step and cost, and component limit 0.6 after scaling, matching the S, C, D and FIR direct policies. All active analytic laws are fixed before data access. No snapshot, training label or realized gain is used to set their weights. They receive the actuator map, sensor locations and grid. The Fourier truncation, model matrices and forcing-aware laws use progressively more prior physical information. They do not estimate their parameters from demonstrations.

1. **Zero** must agree at every period with the stored untreated cost for each start.
2. **Static** least-squares cancellation uses the known field $f=\mu\cos(4\pi x/L)$ and spatial actuator matrix $B$. Apply the same clipped vector $-B^\dagger f$ at every step with no observations.
3. **Interpolate** linearly interpolates the eight noisy measurements around the periodic grid and applies the project's instantaneous quadratic readout and scale 0.5.
4. **Fourier** uses the same readout after a least-squares projection of the eight measurements into a seven-dimensional basis of the constant and sine/cosine modes 1–3. This includes every nondecaying mode of the unforced linearization at zero. For domain length 22, $k^2-k^4>0$ for precisely these three nonzero wavenumber pairs. The constant is neutral. The basis is orthonormal in the spatial mean-square norm. There is no history or learned correction.
5. **LQR** applies clipped linear feedback to that same seven-dimensional estimate. Use the known KS linearization at zero, holding the action for all four substeps. The infinite-horizon discrete Riccati equation has $Q=I$, $R=0.01 I/8$. No cancellation of the static forcing.
6. **Tracking** adds the steady-state offset from the affine linearization with known forcing. It uses the same Riccati gain. The cost-minimizing equilibrium minimizes $z^\top Qz+u^\top Ru$ subject to $(I-A)z-B_du=d$. Evaluate $u_\star-K(\hat z-z_\star)$ before clipping.
7. **Shuffled** applies the entire Fourier action sequence from the preceding start, cyclically. This negative control preserves the distribution of actions and imposes a different dependence on the initial field and noise. It has access to another run's actions and is excluded from deployable rankings. Treat all its within-dataset outcomes as dependent.

For mode rate $\lambda$, substep $\delta$ and $s$ substeps, the retained homogeneous multiplier is $r^s$ with $r=(1+\delta\lambda/2)/(1-\delta\lambda/2)$. The forcing multiplier is $\delta\sum_{j=0}^{s-1}r^j/(1-\delta\lambda/2)$. Multiply this by the projections of $B$ and $f$ to obtain $B_d$ and $d$. The controlled nonlinear plant always uses the original spatial discretization and physical post-action cost. The linear surrogate ignores nonlinear coupling and unresolved modes. Its spectral radius pertains only to unclipped, noiseless full-modal feedback on the surrogate. In particular zero is not an equilibrium under the actual static forcing.

## Checks and limits

Before releasing results, regenerate each feedback trajectory, check the stored costs, alarms, every action and the exact cyclic permutation. Retain matched identity, actuator and Fourier matrices, trajectory and field fingerprints and per-start cost vectors. Measure nearest Euclidean field distance to other test starts within the same block, training starts, validation starts and all training snapshots after the controller outputs are fixed. Normalize each distance by that test field's norm. Report centered covariance participation ratio $(\sum_i \sigma_i^2)^2/\sum_i \sigma_i^4$ of the test starts and each field's energy share in modes 0–3. No circular realignment. Exact distinctness cannot rule out nearby fields or recurring phases.

Compare each arm to zero, static cancellation and the matched FIR, D, S and C feedback in the independent panels. Contrast interpolation with Fourier, Fourier with its shuffled control and the two model-based analytic policies, and tracking with plain LQR. Report all five horizons, with mean gain, absolute savings, negative-or-undefined rate, worst 10%, fractional lower CVaR, physical and nonfinite alarms and paired intervals. The memoryless controllers have no recurrent latent variable. Development uses a paired resample of entire datasets only, supplemented by each dataset mean. With two clusters its interval endpoints are just the two observed means. Independent summaries use 20,000 paired resamples of whole blocks with seed 20261217. No independent controller selection, new p-value, or extrapolation to unknown forcing or other equations.

## Development results

[Figure](../results/wave10_figures/ks_analytic_development.png) · [controller means](../results/wave10_archive/ks_analytic/policy.csv) · [paired effects](../results/wave10_archive/ks_analytic/paired.csv) · [starting-field checks](../results/wave10_archive/ks_analytic/density_blocks.csv)

There are 128 unique test starts. The average participation ratio over the two centered test matrices is 2.32, although the field has 128 coordinates. The first four real-frequency bins capture 77.84% of mean pathwise initial energy fraction. The nearest training start has a mean relative distance of 0.1335. Including later training snapshots reduces this to 0.1173 with a minimum of 0.0469. One can have genuinely distinct draws from a concentrated distribution. This limits the case for generalization beyond the particular stationary experiment.

| Policy | H500 cost | Gain (%) | Worst10 (%) | Cost per period in the final 300 |
|---|---:|---:|---:|---:|
| Zero | 1,097.36 | 0 | 0 | 2.16905 |
| Static | 723.58 | 34.07 | 28.3 | 1.42471 |
| Shuffled | 752.69 | 31.41 | 24.3 | 1.47500 |
| Interpolate | 43.85 | 96.01 | 94.7 | 0.03498 |
| Fourier | 34.81 | 96.83 | 96.4 | 0.01551 |
| LQR | 30.35 | 97.23 | 96.7 | 0.00320 |
| Tracking | 28.69 | 97.39 | 96.85 | 0.00110 |
| FIR | 36.37 | 96.69 | 95.7 | 0.02617 |
| State | 30.16 | 97.25 | 96.4 | 0.01531 |
| Contrast | 30.20 | 97.25 | 96.5 | 0.01539 |
| Direct | 30.17 | 97.25 | 96.50 | 0.01526 |

No invalid, negative or alarmed H500 paths were observed here. Static cancellation leaves 31.86% of the forcing norm. Shuffling the Fourier control exactly preserves every column's empirical action distribution by a fixed cyclic permutation of starts, and changes the mean gain by −65.42 points. Correct feedback pairing matters. Direct improves on the instantaneous Fourier law by 0.425 points but simple interpolation already delivers 96.01% gain. The sensor sampling matrix of the seven real modes has condition number 1.50. These sparse measurements are quite informative about the retained subspace.

### The ranking depends on duration

A post-hoc calculation differences adjacent prefix costs without re-running the controller. At H20 tracking costs 3.462 more than Direct and loses by 8.289 percentage points. At H200 it still costs 2.770 more. Over the subsequent 300 periods, its per-step cost is about one fourteenth as large. At H500 it costs 1.478 less, a 4.90% reduction of Direct's remaining cost. This amounts to only 0.133 [0.118, 0.148] percentage points of mean gain relative to zero. The H500 per-start win fraction is 65.9%, averaging within each paired label and dataset. Tracking's CVaR10 advantage is 0.359 points. Plain LQR still costs 0.184 more than Direct at H500.

The known stationary forcing is valuable for a late equilibrium. The affine centering term is a structural advantage over a controller that must learn its equivalent from data. These results leave open how the same approach performs when that prior is wrong. All brackets here span only the two dataset means. The direct and other neural rows average the three fixed shared training labels. The within-dataset statistic is computed before averaging, including tails and paired wins.
