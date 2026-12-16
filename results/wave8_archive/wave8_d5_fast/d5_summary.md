# Wave-8 Check 8a-1: Batch=1 Exclusive-GPU Latency (track_cond=False & PureGrad+Decode, 200 iters)

| env | method | hybrid_track_cond_true_p50_ms | hybrid_track_cond_false_p50_ms | track_cond_off_speedup_x | puregrad_decode_track_cond_false_p50_ms | puregrad_decode_track_cond_false_p95_ms | n_iters |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ks1d_burnin | ph_wm_cayley | 57.695 | 57.743 | 0.999 | 258.074 | 259.682 | 200 |
| ks1d_burnin | ph_wm_cayley_do | 59.962 | 59.861 | 1.002 | 263.504 | 269.874 | 200 |
| ns2d_jets_switch | ph_wm_cayley | 59.801 | 59.759 | 1.001 | 276.515 | 278.960 | 200 |
| ns2d_jets_switch | ph_wm_cayley_do | 59.809 | 60.064 | 0.996 | 275.993 | 278.329 | 200 |
