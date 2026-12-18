# Reconstruction errors on fixed observation histories

The [derivation and interpretation](../../../docs/WAVE10_KS_HISTORY_ERROR.md) explain how a control policy can change its own error score. This is a post hoc diagnostic. It uses the 96 historical whole and carry endpoints already linked in the [complement ledger](../kernel/README.md). It adds no independent observations.

[Signed path statistics](histories.jsonl.gz) contain one line per matched pair of controller runs. The two links give the experiment identities and full trace digests, in order whole then carry. For each half-open window each statistic lists 64 values in the shared initial-state order. Both estimators read each policy's own measurements and executed actions. The shadow estimates never change a plant state. [Per-seed means](by_seed.csv) and [crossed intervals](groups.csv) retain all eight dynamics and loss combinations and all five windows. Positive error changes mean worse estimates under carry. The estimator term averages over the two histories. The remaining history terms use the symmetric product identity in the derivation.

~~~sh
python scripts/audit_wave10_ks_histories.py
python scripts/plot_wave10_ks_histories.py
~~~

For a separate simulation replay, the extraction mode needs the original main endpoint traces and the associated observer fits on disk. Give it an empty destination with the following command. The integrity check against the released trace hashes requires the original serialized traces. Fresh runs on other systems have their own identities.

~~~sh
python scripts/audit_wave10_ks_histories.py --extract --workers 5 --out outputs/wave10_ks_histories/raw
~~~
