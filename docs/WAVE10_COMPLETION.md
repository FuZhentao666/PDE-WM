# Can the two missing Turb scores reverse the direction?

This is a post hoc finite-sample sensitivity analysis of the [primary panel](WAVE10_INTERNAL_RESULTS.md). It preserves every assigned path, alarm, loss and registered decision. It neither estimates an unidentified mean nor treats alarms as successes. Both original C means remain unavailable. The question here is what any arithmetic completion of the unknown endpoints could achieve **with all recorded finite endpoints held fixed**.

## Upper envelopes

Each pathwise gain is $100(1-J/J_0)$ in percent. For every nonnegative finite policy cost $J$ and strictly positive finite reference cost $J_0$, this is at most 100, with no lower bound. Hence for $N$ assigned cells and missing index set $M$,

$$
 \bar g \ \le\ 100-\frac{1}{N}\sum_{i\notin M}\frac{100 J_i}{J_{0i}}.
$$

When a numerator is missing this bound permits cost zero. When a denominator is missing, the ratio can approach its supremum as the common denominator goes to infinity. Finite early costs, dynamic feasibility, and the feasibility of changing a shared reference without changing the other paths are **not** imposed. This deliberately favorable relaxation is weaker than a bound that retains the incomplete prefix. Reintegrating every trajectory can change the observed values and falls outside the analysis.

The same componentwise construction bounds the mean of the worst 10% and fractional CVaR10 by monotonicity of order statistics. Compute each tail within a 256-start panel and then average over the fitted policies. The interval in each released CSV column ending in _sup_lo and _sup_hi brackets the **supremum under the relaxation**, not the unknown score or a population quantity.

## How many distinct starts would need to change?

For each unique start $i$, average the gap $100-g_i$ to perfect performance across all trained rules for the method and dataset. Take missing gaps to be zero in this calculation. Taking the entire start to perfect performance removes this nonnegative mass. For a fixed number of starts the largest possible improvement comes from removing the largest masses, by exchange. The first count at which the remaining total gap is strictly below 100 times the number of starts is the minimum needed for a strictly positive mean. For a second calculation group by entire datasets in the crossed panel or entire fitted blocks in replication. These are logical distances to a positive score under unconstrained replacement. They do not estimate error rates, decide exclusions or specify physically possible controller changes.

| Turb H500 | Missing cells | Mean supremum % | Best dataset or block % | CVaR10 supremum % | Starts needed | Whole groups needed |
|---|---:|---:|---:|---:|---:|---:|
| Crossed C | 1 | −19.387 | −18.697 | −44.111 | 181 / 1,280 | 1 / 5 |
| Crossed S | 0 | −26.757 | −26.503 | −51.645 | 238 / 1,280 | 2 / 5 |
| Crossed D | 0 | −17.798 | −16.373 | −42.943 | 168 / 1,280 | 1 / 5 |
| Crossed FIR | 0 | −24.965 | −24.469 | −50.953 | 218 / 1,280 | 1 / 5 |
| Independent C | 1 | −18.717 | −16.022 | −43.967 | 1,079 / 8,192 | 5 / 32 |
| Independent S | 1 | −26.335 | −23.798 | −51.421 | 1,465 / 8,192 | 7 / 32 |
| Independent D | 1 | −17.399 | −11.677 | −42.951 | 1,005 / 8,192 | 5 / 32 |
| Independent FIR | 1 | −24.352 | −22.430 | −48.879 | 1,373 / 8,192 | 7 / 32 |

The table rounds the suprema to the nearest 0.001 point. The crossed panel contains a missing C numerator. The four independent rows share **one** missing denominator. No single group on either panel has a positive mean even under the favorable relaxation. The one-of-five whole-group threshold also shows why robustness to isolated endpoints cannot resolve uncertainty across training populations. These bounds are for each arm against zero. Subtracting two upper bounds gives no corresponding bound on their difference.

## Paired differences with the observed prefix retained

Tighten the relaxation by requiring that the failed path cost exceed or equal its reported H200 cost $P$. This uses nonnegative stage costs and a fixed prefix. It imposes no model on the suffix. It would not apply if the whole trajectory were recomputed. Define the paired gain of C over R in points as $100(J_R-J_C)/J_0$ and include the valid summands at weight $1/N$ as before. Add the following term, also with weight $1/N$.

* In the crossed sample, let $J_C=x\ge P=2755.363037109375$. The missing summand decreases from $100(J_R-P)/J_0$ without lower bound. This formula also covers $R=0$.
* In replication, let $J_0=x\ge P=1780.3837890625$. When R is a fitted policy the missing summand runs between $100(J_R-J_C)/P$ and zero. Its sign is fixed by the two observed costs. The missing C versus zero summand runs from $100(1-J_C/P)$ to a limiting 100.

We give the closure of each possible range with endpoints rounded **outward** to 0.001 point. None of the ranges is a confidence interval. Both failures occur after H200. See the two [prefixes](../results/wave10_archive/evidence/prefixes.csv) and all eight [paired bounds](../results/wave10_archive/evidence/completion_pairs.csv).

| C minus comparator | Crossed Turb | Independent Turb |
|---|---:|---:|
| Zero | (−∞, −19.391] | [−18.759, −18.717] |
| S | (−∞, 7.366] | [7.617, 7.621] |
| D | (−∞, −1.593] | [−1.318, −1.308] |
| FIR | (−∞, 5.574] | [5.634, 5.644] |

Holding all finite costs and the two prefixes fixed, no finite completion can give C a positive mean advantage over D in either sample. Independent C also improves on S and FIR under every such completion. Its advantages over these two methods in the crossed study are unresolved. The independent raw cost of C exceeds D by 67.31 [18.39, 116.18] with a descriptive block interval. That comparison requires no untreated denominator. These are conditional sensitivity statements. The registered frequency rule still counts the alarmed block as a non-win.

## Verification

The [reader](../paper/wave10/review/bounds.py) treats each stored binary64 endpoint as a ratio of integers and brackets each nonnegative gap in units of $10^{-12}$ percentage points. It propagates both bounds through the sums and sort operations and requires both to give the same integer threshold. It preserves a fixed FIR fit as one fit per dataset. The [24 rows](../results/wave10_archive/evidence/completion.csv) cover every primary method and task in both panels. Display rounding never decides a comparison.

~~~bash
python scripts/check_wave10_completion.py
python -I paper/wave10/review/bounds.py output/review/primary-audit.zip --prefixes results/wave10_archive/evidence/prefixes.csv
python -m pytest -q tests/test_wave10_completion.py
~~~

The first command starts with the 39 raw record shards. The second uses the [portable primary packet](WAVE10_REPRODUCTION.md) and NumPy only. Neither changes an endpoint.
