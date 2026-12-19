# How much does the 256-start majority rule matter?

The registered event for observer C requires a strict majority of starts with both positive cumulative local savings and a higher total cost than zero. It also requires every relevant path in the block to be valid and alarm-free. The original [internal analysis](WAVE10_INTERNAL_RESULTS.md) tests this event using all 256 starts for each of 32 fitted blocks. **This post hoc check does not test new hypotheses.** It asks what the same event would look like on subsets of these fixed records.

For start $i$ write $S_i$ for the sum of one-step savings from the visited states, each relative to zero from the same current state. Let $L_i=J_i^C-J_i^0$ be total excess cost from the common start. The pathwise reversal requires $S_i>0$ and $L_i>0$. These two conditions can hold even if some individual local savings are negative. They do not decide what an oracle that vetoes every harmful move would do.

## Exact counts

| Task | Reversals out of 8,192 | Alarms or invalid | Count range over blocks | Qualifying blocks |
| --- | ---:| ---:| ---:| ---:|
| KS | 0 | 0 | 0 | 0/32 |
| Jets | 0 | 0 | 0 | 0/32 |
| Turb | 7,428 | 1 | 221–246 | 31/32 |

Every count uses the full assigned denominator. Block 11 has 233 observed reversals but loses the event because of its one invalid untreated trajectory. No change to either cost or the original score is made here.

Choose an observed block uniformly, then draw $m$ of its 256 starts without replacement. If a block contains $r$ valid reversals and $b$ unusable starts, its exact probability of qualifying under this experiment is

$$
 P_m(r,b) = \frac{\sum_{j>m/2}\binom{r}{j}\binom{256-r-b}{m-j}}{\binom{256}{m}} .
$$

The numerator selects $j$ valid reversals and all remaining starts from valid non-reversals. The denominator includes every subset. This formula uses the finite records only. It makes no independence assumption about starts inside a fitted block.

* In Turb, the smallest average over all 256 choices of $m$ is 82.235% at $m=2$, where both starts must qualify. For $m=1$ the fraction is 90.674%. Odd and even counts differ because ties lose.
* Each Turb block has at most 35 starts outside the valid reversal set. At $m=70$ block 19 still permits a valid tie. From $m=71$ onward every subset has a strict majority. The sole remaining reason for loss is selecting the invalid path in block 11. This happens with probability $m/(32\cdot256)$. Hence the average becomes exactly $1-m/8192$, decreasing from $m=71$ to 31/32 at $m=256$.
* This calculation conditions on the existing 32 fits and their starts. It has no predictive guarantee for newly trained models or newly generated inputs. Overlapping subsets supply no extra statistical trials.

## Magnitude matters

![Conditional subset probability and joint margin counts](../results/wave10_figures/majority.png)

The right panel raises the strict thresholds for $100 S_i/J_i^0$ and $100 L_i/J_i^0$ independently. These cutoffs were explored after seeing the data. With a 0.10 point threshold on local savings and a 10 point threshold on losses, 5,351 of the 8,192 assigned Turb starts qualify. No reversal reaches a local saving above 0.50 points. Small pulses can be useful compared with a same-state zero action and still occur along a costly path. This does not attribute the entire excess cost to any one pulse.

## Recompute

See the [block counts](../results/wave10_archive/evidence/majority_blocks.csv), [768 exact fractions](../results/wave10_archive/evidence/majority_size.csv) and [144 margin cells](../results/wave10_archive/evidence/majority_margins.csv). The direct reader rechecks all 96 original block events. The offline reader uses the [intervention packet](../paper/wave10/review/PATHS.md). NumPy is sufficient for that reader. It sums the seven disjoint intervals in their original order and uses exact integer comparisons for thresholds on the stored binary64 results.

~~~bash
python scripts/check_wave10_majority.py
python scripts/plot_wave10_majority.py
python -I paper/wave10/review/majority.py output/review/paths-audit.zip
python -m pytest -q tests/test_wave10_majority.py
~~~
