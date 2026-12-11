# Wave-3 External PDEBench Burgers Evaluation (pdebench/Burgers/1D_Burgers_Sols_Nu0.01.hdf5)

Evaluated shape: `(32, 41, 1, 128)` (X resampled to 128, `dt_pb=0.0100`, `time_stride=5`, `effective_dt=0.0500`, 40 steps).

| Method | Seeds | OpenLoop Rel-L2 | OpenLoop SpecErr | Sparse Assim Rel-L2 | Sparse Assim SpecErr | Latent Rel-L2 | Blowup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| act_jepa | 3 | — | — | — | — | 0.9029 | 0.000 |
| fno_mpc | 3 | 1.1387 | 4.596 | 0.6500 | 2.130 | — | 0.010 |
| lewm_pde | 3 | — | — | — | — | 1.3311 | 0.000 |
| pdejepa_act | 3 | — | — | — | — | 1.7096 | 0.000 |
| ph_dreamer_rk4 | 3 | 1.1012 | 3.068 | 1.0014 | 1.178 | — | 0.000 |
| ph_wm_cayley | 3 | 1.0949 | 3.125 | 1.0134 | 1.260 | — | 0.000 |
| platent_reactive | 3 | 2.0255 | 2.678 | 0.7659 | 1.778 | — | 0.000 |
| unconstrained_rssm | 3 | 2.0764 | 2.861 | 0.7164 | 1.814 | — | 0.000 |
