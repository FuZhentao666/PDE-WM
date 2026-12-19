# Cross-study overlap in training randomness on ControlGym

Recorded 20 December 2026, China Standard Time. All original study outcomes are known. No corrected model has been trained. This check has separate code, assignments and results.

## Extent

The training routine reseeds Torch with $50000+t+1000e$ at each epoch $e=1,\ldots,60$. The later [ControlGym block study](WAVE10_CG_BLOCKS_PREREGISTRATION.md) uses labels $1201+2j$ for $0\le j<32$. Eight of those equal an earlier crossed fit label plus 1,000. In particular the first 59 epoch seeds for these later fits equal the final 59 for earlier fits. The internal crossed experiment uses labels 211, 223, 227, 229, 233, 239, 241 and 251. The earlier ControlGym experiment uses the first five. Eight times 59 gives 472 distinct repeated integers. The two ControlGym rounds can therefore share minibatch permutations when the training split size and generation code agree. The underlying datasets are different. The internal tasks use other data and training set sizes.

These are seeds used after initialization in the matched dynamics fitting loop. They do not generate the test inputs. There is no such collision between the 32 later labels within one task. The overlap precludes a statement that all training randomness in the later study is independent of the earlier ones. Sharing external training draws could matter for adaptive prior choices. No validation or test observation is supplied as a training example by this mechanism. The supervised observers have a different update seed formula. The deterministic linear models have zero epochs. Six directions per external task include pH in at least one arm. Their total is 18 out of 54. The other 36 use neither an affected fit nor an affected checkpoint.

## Locked intervention

Rerun every affected training and evaluation configuration from the original block assignment at `38026b554d2a25ddaf2b73759d5a387a5077b7d5`. Set the seeds of the first 59 epochs to $200000000+1000t+e$. Keep epoch 60, model initialization, the dataset, ordered splits, observation matrix and noise, fit objective, architecture, validation schedule and deployment budgets unchanged. Keep the same pairing across PDEs and matched methods. Change no seed on an unrelated arm. Check the new seeds against the existing inventory. Inspect the corresponding sampler orders using the actual training loader. The possible gap is overlap between studies. A different realization from the same training algorithm is also a source of change.

There are 24 affected data and label pairs, three tasks times eight labels. Each contributes pH, Free, low-rank and GRU fits, and five evaluations because pH also supplies fixed-gain feedback. This is a separate ledger of 96 fits and 120 evaluations. Keep original data, fits, failures and results intact. Reuse exactly the remaining assignments in the recalculation. A technical receipt must reference its parent job and the changed stream schedule. No results until all 216 jobs are accounted for. Do not choose a different replacement seed or omit unsuccessful configurations.

## Analysis

1. With the original data alone, let the votes in the affected comparisons vary arbitrarily on the eight indicated blocks, or on the five sharing the earlier ControlGym labels. Count the exact possible range of wins for each of 54 directional comparisons under the original threshold. Keep all 32 blocks in the denominator.
2. Recompute all 54 directional votes on the repaired combination using the unchanged H100 cost definition, failed-path treatment, threshold and batch sizes. Count gains, losses and threshold changes. Publish every comparison and the 32 block rows per direction. Compare native costs and H20 separately.
3. For each affected evaluation compare original and recomputed gains, raw costs, adverse and alarm rates, with terminal lower-decile summaries. Publish paired descriptive intervals over the eight affected blocks and over the 32 after reuse, clearly distinguished. Use 20,000 draws with seed 20261217. Keep incomplete unconditional means missing.

The correction cannot replace the registered analysis. It supplies no additional independent trial, no new directional test, and no estimate isolating the causal effect of dependence from normal training variation. Keep every outcome separate from the original multiplicity accounting. Do not change controllers, scientific claims or sensitivity thresholds based on intermediate results.
