# wave8_v2: Batch=1 Exclusive-GPU Latency (res_ph_cayley PureGrad+ParsevalPOD, 200 iters)

| env | method | puregrad_parseval_p50_ms | puregrad_parseval_p95_ms | puregrad_parseval_mean_ms | n_iters |
| --- | --- | --- | --- | --- | --- |
| ks1d_burnin | res_ph_cayley | 180.029 | 194.467 | 180.854 | 200 |
| ks1d_burnin | res_ph_cayley_do | 199.338 | 200.354 | 199.353 | 200 |
| ns2d_jets_switch | res_ph_cayley | 192.391 | 193.438 | 192.448 | 200 |
| ns2d_jets_switch | res_ph_cayley_do | 199.933 | 200.633 | 199.878 | 200 |
