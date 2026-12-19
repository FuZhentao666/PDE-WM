# What zero failures can establish after retraining

This is a retrospective precision check on the original 32 blocks in each task. It changes no win, endpoint or missing score. We consider 15 task and policy combinations, with C, S, D, FIR and zero at the nominal clock for 500 decisions. For a given arm a failure means any monitored alarm for that arm or an invalid gain, including an invalid reference. A finite physical alarm on a different arm enters a joint win test when applicable. It is excluded from this single-arm count. Alarms can overlap. The [released rows](../results/wave10_archive/evidence/block_risk.csv) count starts using the union.

No failures were recorded in KS or Jets for any of the five policies. In Turb, a single untreated failure makes all five ratios unavailable at that start. Only zero has an alarm on that start. The rate is 1/8,192 on each policy. In the separate crossed study one C numerator failed in Turb. Do not combine the two sampling designs to increase the number of independent blocks.

## Marginal risk allowing shared failures

Let $X_i\in[0,1]$ be the observed fraction of failures out of 256 starts in block $i$. Define the estimand $p=n^{-1}\sum_i \mathbb E X_i$ at $n=32$. This is the probability of failure when one draws a block from this design with equal weight and then one of its assigned starts uniformly. It averages over training and evaluation. A particular fitted model can have quite different risk.

Assume independence of blocks within this task. No independence or equal risk of starts within a block is required. Arithmetic and geometric means give

$$
 \mathbb E \prod_{i=1}^{n}(1-X_i)
 =\prod_i(1-\mathbb E X_i)\le(1-p)^n.
$$

For $0<p<1$ Markov's inequality bounds the probability of observing a product strictly larger than $(1-p)^n/\alpha$ by $\alpha$. The two endpoints are immediate. Invert to obtain an upper confidence bound with at least $1-\alpha$ coverage

$$
 U_\alpha=1-\left[\alpha\prod_i(1-X_i)\right]^{1/n}.
$$

Use $\alpha=0.05$ in the column upper95 and $\alpha=0.05/15$ in upper15. A union bound gives simultaneous coverage for these 15 fixed targets without independence across arms. This is a post hoc description, with no correction for general research choices. It presumes the specified independent generator model, and cannot establish deployment safety.

With zero failures the pointwise limit is 8.9368% and the simultaneous limit is 16.3261%. For the single invalid Turb ratio these become 8.9480% and 16.3363%. The bound can be loose on general data. **On an all-clean sample the pointwise bound is sharp** for a nonrandomized limit using just the binary observations and allowing arbitrary dependence inside a block. For instance, let each block fail at all its starts with probability $r$ and otherwise at none. If a proposed upper limit on the all-clean sample were smaller, choose $r$ strictly between that value and $1-\alpha^{1/n}$. All blocks are clean with probability $(1-r)^n>\alpha$, violating coverage.

At $r=0.01$ the probability of 32 clean blocks under this mechanism is 72.50%. To place the all-clean pointwise limit below 1% requires 299 independent blocks. For the 15 targets using the stated adjustment, it takes 568. Both statements apply to this conservative calculation, and neither implies that this experiment should be extended after opening the data. The stronger assumption of 8,192 independent equal-risk individual trials would yield 0.0366% pointwise at zero failures. It ignores the common fit and is not used for inference.

## Sensitivity of the block win test

With 32 independent identically distributed block wins of probability $q$, the probability of observing at least 26 wins is $\sum_{j=26}^{32}\binom{32}{j}q^j(1-q)^{32-j}$. This is 11.31% at $q=0.70$, 27.79% at $q=0.75$, 53.55% at $q=0.80$ and 80.53% at $q=0.85$. Failing to reach 26 cannot establish equivalence. The [development calculation](../results/wave10_archive/development/power.csv) for effects in percentage points answers a separate question.

## Recompute

~~~bash
python scripts/check_wave10_block_risk.py
python -m pytest -q tests/test_wave10_review_packet.py
~~~

The [primary reader](../paper/wave10/review/recompute.py) uses start-level outcomes. The [archive check](../scripts/check_wave10_block_risk.py) independently checks each observed failure count and both bounds against the integer products from [per-arm counts](../results/wave10_archive/replication/per_arm.csv). In the offline bundle, the primary check reproduces the table and compares it with the archived numbers.
