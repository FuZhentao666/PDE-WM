# How much does the one-percent calculation depend on independence?

This is a design sensitivity check specified on 20 December 2026 China Standard Time during the [prospective study](WAVE10_JETS_PRECISION.md). We knew the original 32-block results and the new input checks. We had not seen any new control endpoint. The following illustrations assume **hypothetical** observations. They are computable before any experiments. No comparison, sample size, alarm rule, estimator or decision for the actual study changes. The study still uses the registered one-sided limit under independence of 320 refits. We do not assert dependence in those data.

## Question 1. Could one dependent pair matter even on all-clean data?

Let $n$ denote the number of blocks, each containing 256 starts. Let $X_i\in[0,1]$ be the observed fraction of failed starts in block $i$, with an alarm on any of the five policies counting once. The target is
$$
        p=\frac1n\sum_i \mathbb E X_i .
$$
The averaging weights refer to the original blocks. No independence within a block is needed. Suppose instead of independent blocks we have independent clusters with positive sizes $s_1,\ldots,s_g$, summing to $n$. Dependence within each cluster is unrestricted. Consider the observation that **every** start in **every** block is clean. What is the smallest one-sided, nonrandomized, distribution-free upper confidence limit possible at this observation, at coverage $1-\alpha$?

Write $q_j$ for the mean survival probability of the blocks in cluster $j$. The indicator of all starts being clean in that cluster is bounded by its realized average surviving fraction. Therefore the probability of all-clean data is at most $\prod_j q_j$. Any vector of these probabilities is attainable by making entire clusters clean or failed through independent Bernoulli draws.

The sharp limit at this one outcome is
$$
    U_* = 1-\frac1n\sum_j \min\{s_j,\lambda\},\qquad
    \prod_j\min\{1,\lambda/s_j\}=\alpha .                     \tag{1}
$$
The second expression increases continuously from zero to one as $\lambda$ goes from zero to the largest size. Let $q_j^*=\min(1,\lambda/s_j)$. To prove the claim, consider any vector with product at least $\alpha$. For each uncapped term $s_j(q_j-q_j^*)=\lambda(q_j/q_j^*-1)$. For a capped term $q_j^*=1$, $q_j\le 1$ and $s_j\le\lambda$, so the left side is at least the right side. Summing gives
$$
 \sum_j s_j(q_j-q_j^*) \ \ge\
 \lambda\sum_j \log(q_j/q_j^*)\ \ge\ 0 .
$$
Thus any mean risk above (1) makes the all-clean probability less than $\alpha$. An upper limit equal to (1) at all-clean data and one elsewhere has the required coverage. Conversely, for any strictly smaller limit, move the $q_j^*$ slightly toward one. The product then exceeds $\alpha$ and the mean risk still exceeds the proposed limit. The all-or-none construction gives undercoverage. This proves sharpness at the all-clean observation only.

When all blocks must have **the same marginal risk**, every cluster has $q_j=1-p$. The corresponding sharp value becomes $1-\alpha^{1/g}$. In contrast, if heterogeneous marginals are allowed, replacing $n$ with $g$ but still aiming at the original equally weighted block risk can be invalid. Equal cluster sizes are a case where both expressions agree.

Take $n=320$ and $\alpha=0.05$.

| Hypothetical independent clusters | Heterogeneous risk, % | Common marginal risk, % |
| --- | ---: | ---: |
| 320 singletons | 0.931798 | 0.931798 |
| 318 singletons and one pair | 1.029467 | 0.934705 |
| 310 singletons and five pairs | 1.408499 | 0.946518 |
| 160 pairs | 1.854913 | 1.854913 |
| One cluster | 95 | 95 |

For a concrete counterexample, let the two blocks in the pair fail together with probability one half. Let each other block fail with probability $7/1000$, independently of all other clusters. A failing block loses every start. Mean risk is $(1+318\cdot0.007)/320=1.008125\%$, yet all 320 blocks are clean with probability $(0.993)^{318}/2>0.05$. This is an intentionally extreme stress test. It requires heterogeneous risks, including an unusually risky pair. Equal-risk duplicate blocks are covered by the other column.

The independence claim concerns generated datasets, fits, and test scenarios. Matching and distinct hashes can detect exact repetitions. They cannot certify independence. Sharing fixed code and deterministic hyperparameters alone does not establish stochastic dependence either. Without a sampling model no confidence statement follows from an all-clean count alone.

## Question 2. How many changed labels could reverse the design decision?

Here we restore the original assumptions and consider the **registered** rule from a hypothetical all-clean sample. At $n=320$ blocks of $b=256$ starts, let $f_i$ be the number of failed starts of block $i$, with repetitions across policies counted only once. The comparison is exactly
$$
     100^{320}\prod_i(256-f_i)>20(99\cdot256)^{320}.
$$

For a fixed total $f=\sum_i f_i$ the product is smallest when failures are concentrated. For $f<256$, merging two counts into one reduces the product by the product of those two counts before multiplying by the other factors. At larger totals a zero factor is possible. The product is largest when counts differ by at most one, since moving one failure from a larger count to a smaller count increases the product whenever the gap exceeds one.

* At most 50 changed starts always leave the registered limit strictly below one percent.
* From 51 through 56 the allocation matters. Concentrating 51 in one block already puts the limit above one percent. Spreading 56 across distinct blocks still leaves it below one percent.
* At 57 or more, even a maximally dispersed assignment cannot meet the strict threshold.

These are sensitivities to hypothetical changed binary classifications. They do not estimate the number of recording errors or a probability of protocol failure. No label change is applied to the observations. See the [original risk derivation](WAVE10_BLOCK_RISK.md) for the independent case.

## Independent arithmetic checks

Run these commands from the repository root.

```sh
python scripts/check_wave10_risk_design.py
python -I paper/wave10/review/refits.py --design-only
```

The [first implementation](../scripts/check_wave10_risk_design.py) sorts the sizes and finds how many of the largest clusters have survival probability strictly below one at the optimum. It brackets every probability by integers scaled by $10^{18}$ in [this record](../results/wave10_archive/evidence/risk_design.json). The second checks the rounded percentages for 0, 1, 5 and 160 pairs directly by raising interval endpoints to integer powers. Both check the example and the first threshold crossings without reading any measurements.
