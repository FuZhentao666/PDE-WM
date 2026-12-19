# Same disturbance, opposite commands, two integration steps

The [locked replay](WAVE10_SIGNED_REPLAY_PREREGISTRATION.md) asked whether a sequence and its negative **both** improve a given trajectory at two integration steps. It also tested whether the phenomenon requires the sequence to come from that trajectory. The calibration is fixed. The 32 independent blocks of 256 fresh starts in each flow contain no repeated starts from the source experiment. All 64 assignments closed without retries. The independent recount used the unrounded endpoints and the locked conservative summation margin. No block had a recorded failure.

![Paired command sign and step comparison](../results/wave10_figures/signed_replay.png)

## Registered results

Each entry in the two middle columns counts starts with savings above 1% in both directions at one step size. Intersection requires the **same start** to qualify at both. The brackets give descriptive pointwise 95% intervals from 20,000 resamples of the 32 whole blocks. Counts of starts provide no additional degrees of freedom.

| Flow and source | Half step | Quarter step | Intersection out of 8,192 | Blocks with ≥13 qualifying starts | Adjusted p |
|---|---:|---:|---:|---:|---:|
| Turb, own | 1,778 | 1,723 | 591 · 7.21% [6.64, 7.81] | 31/32 | 3.07 × 10⁻⁸ |
| Turb, shifted | 1,953 | 1,951 | 712 · 8.69% [8.07, 9.28] | 31/32 | 3.07 × 10⁻⁸ |
| Jets, own | 0 | 0 | 0 · 0.00% [0, 0] | 0/32 | 1 |
| Jets, shifted | 12 | 10 | 10 · 0.12% [0.05, 0.21] | 0/32 | 1 |

Both Turb tests reject the null that a fresh block qualifies with probability at most one half. Their simultaneous one-sided lower limits for this probability are 0.8166 using factor four, and the adjusted p-values are 1.47 × 10⁻⁶ with factor 191. The two Jets tests do not reject. The degenerate descriptive interval for zero empirical hits cannot bound the population frequency. The handling of failures and ties and the test direction were fixed in advance. There is no registered test of a difference between flows or between command sources.

## What the two steps change

At Turb's own command, marginal both-sign success rates are similar (21.70% and 21.03%), yet 1,187 starts qualify only at half step and 1,132 only at quarter step. Of 1,778 half-step hits just 591 persist. The intersection is a finite two-scheme check. One cannot claim convergence of path labels. The half-step positive branch is feedback, and the quarter-step branch replays the recorded sequence without adapting to changed observations. A comparison between those two gains therefore cannot estimate the effect of deploying feedback at a finer resolution.

| Mean H500 gain vs own untreated reference (%) | Own + | Own − | Shifted + | Shifted − |
|---|---:|---:|---:|---:|
| Turb, half | 8.86 | −9.89 | −3.25 | −3.31 |
| Turb, quarter | 4.91 | −9.74 | −3.25 | −3.30 |
| Jets, half | 28.82 | −68.47 | −20.09 | −20.15 |
| Jets, quarter | 28.81 | −68.49 | −20.09 | −20.16 |

The cyclic shift preserves the multiset of complete commands. It removes the original match between command and recipient. In Turb, both signs can help an individual recipient even when the average shifted gain is negative in both directions. The pathwise event alone cannot identify useful sensing. Own positive Turb half-step mean gain is 8.86% [8.61, 9.12], with an adverse rate of 19.78% and lower-tail CVaR10 of −11.38%. Replaying on the quarter step gives 4.91% [4.63, 5.17], 32.08% adverse and −18.10% CVaR10. In Jets the own positive mean remains near 28.8% while the reversed sequence is strongly harmful.

## Constraint on a fixed scoring rule

For a deterministic disturbance and fixed command pair, any single score convex on their connecting segment obeys the midpoint inequality. The [binary menu argument](WAVE10_SIGNED_COSTS.md) yields a conservative regret lower bound averaging 0.890 [0.846, 0.937] percentage points at half step and 0.843 [0.792, 0.896] at quarter step for Turb's own sequences. It assumes equiprobable binary menus, a common score of zero action across menus and the stated tie rule. This is a pathwise obstruction under restricted menus. It gives no positive lower bound on the closed-loop regret of an arbitrary adaptive controller. The field midpoint decomposition closed to a maximum relative residual of 3.44 × 10⁻⁷ over the tested summaries. That identity does not assign the physical cause to any one nonlinear interaction.

The [block ledger](../results/wave10_archive/signed_replay/events.csv), [exact tests](../results/wave10_archive/signed_replay/sign_tests.csv), [overlap](../results/wave10_archive/signed_replay/overlap.csv), [components](../results/wave10_archive/signed_replay/mechanism.csv) and [paired contrasts](../results/wave10_archive/signed_replay/paired.csv) accompany the [validation record](../results/wave10_archive/signed_replay/validation.json). The standard-library checker independently reproduces all 128 block votes.

~~~bash
python scripts/reproduce_wave10.py --statistics --only signed_replay
~~~
