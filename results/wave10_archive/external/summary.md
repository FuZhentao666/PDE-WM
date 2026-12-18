# ControlGym development results

One dataset per task, 64 paired native resets, three training seeds per learned model. Pointwise 95% intervals use 20,000 crossed bootstrap draws. The same trajectories are shared across training labels and methods. Fixed models contribute one row. The intervals condition on the dataset.

Gains are mean per-trajectory relative savings against zero. Project cost uses post-transition field energy and a 0.01 effort weight. Native cost is the negative of the official pre-transition reward on the same actions. The policies optimize the project objective. Native results are a secondary sensitivity check.

The first 20 actions form the short horizon. The 100-step horizon is a full episode for Burgers and Allen–Cahn and the first fifth of the KS episode. Sensor standard deviation is 0.5. See [the protocol](../../../docs/WAVE10_EXTERNAL.md).

## burgers

| Sensor layout / arm | H20 gain % [95% CI] | H100 gain % [95% CI] | H100 cost | H100 CVaR10 % | H100 negative or invalid % | Failures | H100 native gain % |
|---|---:|---:|---:|---:|---:|---:|---:|
| zero | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 3.968 | 0.000 | 0.0 | 0/64 | 0.000 |
| all/dmdc16.adaptive | 62.731 [62.138, 63.307] | -49.405 [-56.755, -42.138] | 5.706 | -106.546 | 98.4 | 0/64 | -53.481 |
| all/free.adaptive | 63.708 [63.083, 64.317] | -58.749 [-67.177, -50.479] | 6.048 | -122.991 | 100.0 | 0/192 | -66.285 |
| all/gru.adaptive | 62.882 [62.021, 63.709] | -51.699 [-63.500, -39.687] | 5.766 | -116.140 | 97.9 | 0/192 | -59.731 |
| all/linear.adaptive | 63.714 [63.083, 64.327] | -52.909 [-60.991, -44.904] | 5.824 | -115.508 | 98.4 | 0/64 | -59.966 |
| all/lowrank.adaptive | 63.695 [63.068, 64.304] | -58.853 [-67.287, -50.574] | 6.052 | -123.106 | 100.0 | 0/192 | -66.403 |
| all/lqr32.adaptive | 64.007 [63.468, 64.536] | -52.773 [-60.711, -44.930] | 5.823 | -114.423 | 98.4 | 0/64 | -59.799 |
| all/ph.adaptive | 63.867 [63.240, 64.482] | -55.238 [-63.535, -47.011] | 5.913 | -118.499 | 99.5 | 0/192 | -62.471 |
| all/ph.fixed | 62.491 [61.765, 63.192] | -62.462 [-71.273, -53.753] | 6.191 | -128.473 | 100.0 | 0/192 | -71.988 |
| all/ph.no_history | 27.306 [25.273, 29.318] | -1719.060 [-1820.656, -1618.038] | 69.026 | -2465.241 | 100.0 | 0/192 | -1657.100 |
| blackout/dmdc16.adaptive | 62.694 [62.096, 63.282] | -51.605 [-59.071, -44.244] | 5.791 | -109.796 | 100.0 | 0/64 | -55.692 |
| blackout/free.adaptive | 63.684 [63.046, 64.307] | -61.075 [-69.606, -52.640] | 6.137 | -127.028 | 100.0 | 0/192 | -68.631 |
| blackout/gru.adaptive | 62.874 [62.006, 63.702] | -54.255 [-65.652, -42.637] | 5.864 | -119.506 | 99.0 | 0/192 | -62.297 |
| blackout/linear.adaptive | 63.682 [63.040, 64.311] | -55.626 [-63.824, -47.484] | 5.929 | -119.953 | 100.0 | 0/64 | -62.873 |
| blackout/lowrank.adaptive | 63.672 [63.034, 64.296] | -61.195 [-69.747, -52.751] | 6.142 | -127.224 | 100.0 | 0/192 | -68.765 |
| blackout/lqr32.adaptive | 63.973 [63.420, 64.516] | -55.656 [-63.706, -47.660] | 5.934 | -119.042 | 100.0 | 0/64 | -62.880 |
| blackout/ph.adaptive | 63.841 [63.200, 64.468] | -57.695 [-66.154, -49.367] | 6.008 | -122.692 | 100.0 | 0/192 | -65.098 |
| blackout/ph.fixed | 62.217 [61.394, 63.013] | -62.430 [-71.035, -53.923] | 6.194 | -127.367 | 100.0 | 0/192 | -70.579 |
| blackout/ph.no_history | 26.802 [24.705, 28.871] | -1775.005 [-1879.809, -1670.642] | 71.141 | -2547.524 | 100.0 | 0/192 | -1710.430 |
| offset4/dmdc16.adaptive | 62.557 [61.948, 63.150] | -56.112 [-63.588, -48.757] | 5.969 | -114.336 | 100.0 | 0/64 | -60.125 |
| offset4/free.adaptive | 63.495 [62.857, 64.110] | -86.880 [-97.164, -76.907] | 7.114 | -165.858 | 100.0 | 0/192 | -98.351 |
| offset4/gru.adaptive | 62.686 [61.825, 63.538] | -81.967 [-95.416, -68.897] | 6.923 | -159.021 | 100.0 | 0/192 | -94.074 |
| offset4/linear.adaptive | 63.502 [62.855, 64.124] | -78.060 [-87.420, -68.885] | 6.786 | -150.987 | 100.0 | 0/64 | -89.266 |
| offset4/lowrank.adaptive | 63.486 [62.847, 64.103] | -87.077 [-97.371, -77.085] | 7.122 | -166.196 | 100.0 | 0/192 | -98.572 |
| offset4/lqr32.adaptive | 63.822 [63.265, 64.365] | -77.293 [-86.497, -68.277] | 6.761 | -149.186 | 100.0 | 0/64 | -88.401 |
| offset4/ph.adaptive | 63.672 [63.026, 64.300] | -80.005 [-90.034, -70.195] | 6.858 | -154.488 | 100.0 | 0/192 | -91.370 |
| offset4/ph.fixed | 61.824 [60.977, 62.644] | -73.958 [-83.473, -64.559] | 6.641 | -144.078 | 100.0 | 0/192 | -86.299 |
| offset4/ph.no_history | 26.518 [24.437, 28.569] | -1859.878 [-1969.810, -1750.743] | 74.352 | -2667.910 | 100.0 | 0/192 | -1790.145 |
| partial4/dmdc16.adaptive | 62.692 [62.100, 63.271] | -53.013 [-60.674, -45.454] | 5.840 | -113.197 | 100.0 | 0/64 | -57.027 |
| partial4/free.adaptive | 63.696 [63.076, 64.298] | -60.317 [-69.324, -51.601] | 6.097 | -129.586 | 100.0 | 0/192 | -67.187 |
| partial4/gru.adaptive | 62.932 [62.099, 63.724] | -55.317 [-67.496, -42.920] | 5.890 | -126.771 | 99.0 | 0/192 | -64.366 |
| partial4/linear.adaptive | 63.696 [63.070, 64.303] | -56.026 [-64.748, -47.484] | 5.932 | -123.915 | 100.0 | 0/64 | -63.282 |
| partial4/lowrank.adaptive | 63.688 [63.068, 64.289] | -60.403 [-69.421, -51.679] | 6.100 | -129.720 | 100.0 | 0/192 | -67.275 |
| partial4/lqr32.adaptive | 63.984 [63.441, 64.513] | -55.832 [-64.370, -47.466] | 5.930 | -122.604 | 100.0 | 0/64 | -63.003 |
| partial4/ph.adaptive | 63.859 [63.233, 64.468] | -57.923 [-66.806, -49.205] | 6.005 | -126.258 | 100.0 | 0/192 | -64.833 |
| partial4/ph.fixed | 59.844 [58.794, 60.848] | -78.277 [-89.985, -66.990] | 6.751 | -167.110 | 100.0 | 0/192 | -92.075 |
| partial4/ph.no_history | 26.787 [24.682, 28.862] | -1859.068 [-1968.719, -1749.521] | 74.319 | -2672.268 | 100.0 | 0/192 | -1789.610 |
| unobserved/linear.prior_only | 63.561 [62.930, 64.175] | -90.368 [-99.983, -80.842] | 7.262 | -164.805 | 100.0 | 0/64 | -98.276 |
| unobserved/ph.prior_only | 63.740 [63.099, 64.360] | -93.571 [-103.421, -83.867] | 7.383 | -169.519 | 100.0 | 0/192 | -102.970 |

### Paired H100 comparisons for adaptive pH

| Method | Reference | Gain difference in pp [95% CI] | Cost saved [95% CI] | Win fraction |
|---|---|---:|---:|---:|
| all/ph.adaptive | all/linear.adaptive | -2.329 [-3.406, -0.664] | -0.089 [-0.129, -0.026] | 0.000 |
| all/ph.adaptive | all/dmdc16.adaptive | -5.833 [-7.531, -4.049] | -0.207 [-0.265, -0.142] | 0.078 |
| all/ph.adaptive | all/lqr32.adaptive | -2.465 [-3.617, -0.833] | -0.090 [-0.131, -0.028] | 0.057 |
| all/ph.adaptive | all/free.adaptive | 3.511 [2.599, 4.274] | 0.135 [0.100, 0.163] | 1.000 |
| all/ph.adaptive | all/lowrank.adaptive | 3.615 [2.717, 4.370] | 0.139 [0.104, 0.166] | 1.000 |
| all/ph.adaptive | all/gru.adaptive | -3.539 [-14.313, 6.253] | -0.147 [-0.557, 0.228] | 0.359 |
| all/ph.adaptive | all/ph.fixed | 7.224 [6.121, 8.273] | 0.278 [0.237, 0.315] | 1.000 |
| all/ph.adaptive | all/ph.no_history | 1663.822 [1570.804, 1757.412] | 63.113 [62.608, 63.607] | 1.000 |
| partial4/ph.adaptive | partial4/linear.adaptive | -1.898 [-2.983, -0.367] | -0.073 [-0.113, -0.017] | 0.115 |
| partial4/ph.adaptive | partial4/dmdc16.adaptive | -4.910 [-6.714, -3.128] | -0.165 [-0.224, -0.103] | 0.156 |
| partial4/ph.adaptive | partial4/lqr32.adaptive | -2.091 [-3.237, -0.555] | -0.075 [-0.116, -0.019] | 0.099 |
| partial4/ph.adaptive | partial4/free.adaptive | 2.394 [1.071, 3.416] | 0.092 [0.041, 0.129] | 0.943 |
| partial4/ph.adaptive | partial4/lowrank.adaptive | 2.479 [1.169, 3.506] | 0.095 [0.044, 0.133] | 0.953 |
| partial4/ph.adaptive | partial4/gru.adaptive | -2.607 [-13.480, 6.210] | -0.115 [-0.523, 0.219] | 0.401 |
| partial4/ph.adaptive | partial4/ph.fixed | 20.353 [16.901, 24.014] | 0.747 [0.638, 0.856] | 1.000 |
| partial4/ph.adaptive | partial4/ph.no_history | 1801.145 [1700.701, 1902.575] | 68.314 [67.741, 68.863] | 1.000 |
| blackout/ph.adaptive | blackout/linear.adaptive | -2.069 [-3.136, -0.421] | -0.079 [-0.118, -0.017] | 0.016 |
| blackout/ph.adaptive | blackout/dmdc16.adaptive | -6.090 [-7.808, -4.311] | -0.217 [-0.275, -0.154] | 0.062 |
| blackout/ph.adaptive | blackout/lqr32.adaptive | -2.039 [-3.180, -0.416] | -0.073 [-0.114, -0.012] | 0.115 |
| blackout/ph.adaptive | blackout/free.adaptive | 3.380 [2.406, 4.278] | 0.129 [0.092, 0.162] | 0.995 |
| blackout/ph.adaptive | blackout/lowrank.adaptive | 3.500 [2.548, 4.375] | 0.134 [0.098, 0.166] | 0.995 |
| blackout/ph.adaptive | blackout/gru.adaptive | -3.440 [-13.473, 5.602] | -0.144 [-0.525, 0.205] | 0.370 |
| blackout/ph.adaptive | blackout/ph.fixed | 4.735 [3.866, 5.644] | 0.186 [0.153, 0.222] | 0.958 |
| blackout/ph.adaptive | blackout/ph.no_history | 1717.310 [1621.218, 1814.052] | 65.133 [64.611, 65.649] | 1.000 |
| offset4/ph.adaptive | offset4/linear.adaptive | -1.945 [-4.031, 1.560] | -0.072 [-0.146, 0.059] | 0.333 |
| offset4/ph.adaptive | offset4/dmdc16.adaptive | -23.892 [-27.482, -20.175] | -0.889 [-0.998, -0.764] | 0.000 |
| offset4/ph.adaptive | offset4/lqr32.adaptive | -2.711 [-4.912, 0.807] | -0.096 [-0.174, 0.034] | 0.307 |
| offset4/ph.adaptive | offset4/free.adaptive | 6.875 [4.634, 9.247] | 0.257 [0.173, 0.344] | 1.000 |
| offset4/ph.adaptive | offset4/lowrank.adaptive | 7.072 [4.775, 9.454] | 0.264 [0.178, 0.351] | 1.000 |
| offset4/ph.adaptive | offset4/gru.adaptive | 1.962 [-8.540, 15.707] | 0.065 [-0.337, 0.597] | 0.417 |
| offset4/ph.adaptive | offset4/ph.fixed | -6.047 [-7.391, -4.709] | -0.216 [-0.264, -0.169] | 0.073 |
| offset4/ph.adaptive | offset4/ph.no_history | 1779.873 [1679.870, 1880.593] | 67.494 [66.896, 68.070] | 1.000 |

## allen_cahn

| Sensor layout / arm | H20 gain % [95% CI] | H100 gain % [95% CI] | H100 cost | H100 CVaR10 % | H100 negative or invalid % | Failures | H100 native gain % |
|---|---:|---:|---:|---:|---:|---:|---:|
| zero | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 56.900 | 0.000 | 0.0 | 0/64 | 0.000 |
| all/dmdc16.adaptive | 17.241 [16.924, 17.563] | 31.407 [30.209, 32.552] | 38.791 | 23.004 | 0.0 | 0/64 | 28.458 |
| all/free.adaptive | 17.277 [16.962, 17.596] | 31.361 [30.158, 32.511] | 38.817 | 22.924 | 0.0 | 0/192 | 28.411 |
| all/gru.adaptive | 17.359 [17.041, 17.682] | 31.321 [30.113, 32.480] | 38.839 | 22.817 | 0.0 | 0/192 | 28.341 |
| all/linear.adaptive | 17.275 [16.960, 17.595] | 31.358 [30.160, 32.504] | 38.819 | 22.942 | 0.0 | 0/64 | 28.405 |
| all/lowrank.adaptive | 17.277 [16.962, 17.596] | 31.359 [30.156, 32.508] | 38.819 | 22.923 | 0.0 | 0/192 | 28.403 |
| all/lqr32.adaptive | 17.262 [16.946, 17.582] | 31.365 [30.168, 32.510] | 38.816 | 22.959 | 0.0 | 0/64 | 28.411 |
| all/ph.adaptive | 17.274 [16.959, 17.594] | 31.361 [30.163, 32.509] | 38.817 | 22.945 | 0.0 | 0/192 | 28.415 |
| all/ph.fixed | 16.350 [16.041, 16.666] | 29.686 [28.454, 30.852] | 39.780 | 20.795 | 0.0 | 0/192 | 26.287 |
| all/ph.no_history | 16.803 [16.559, 17.030] | 20.516 [18.706, 22.294] | 45.179 | 8.873 | 0.0 | 0/192 | 18.394 |
| blackout/dmdc16.adaptive | 17.183 [16.841, 17.521] | 31.197 [30.003, 32.341] | 38.915 | 23.076 | 0.0 | 0/64 | 28.153 |
| blackout/free.adaptive | 17.221 [16.880, 17.557] | 31.123 [29.917, 32.276] | 38.955 | 22.979 | 0.0 | 0/192 | 28.079 |
| blackout/gru.adaptive | 17.301 [16.955, 17.645] | 31.084 [29.866, 32.250] | 38.975 | 22.886 | 0.0 | 0/192 | 28.003 |
| blackout/linear.adaptive | 17.219 [16.878, 17.555] | 31.124 [29.921, 32.274] | 38.955 | 22.997 | 0.0 | 0/64 | 28.073 |
| blackout/lowrank.adaptive | 17.221 [16.880, 17.557] | 31.121 [29.915, 32.276] | 38.957 | 22.981 | 0.0 | 0/192 | 28.069 |
| blackout/lqr32.adaptive | 17.204 [16.863, 17.540] | 31.134 [29.933, 32.283] | 38.950 | 23.011 | 0.0 | 0/64 | 28.083 |
| blackout/ph.adaptive | 17.218 [16.877, 17.554] | 31.126 [29.924, 32.276] | 38.954 | 23.000 | 0.0 | 0/192 | 28.084 |
| blackout/ph.fixed | 16.180 [15.860, 16.504] | 27.490 [26.290, 28.635] | 41.052 | 18.382 | 0.0 | 0/192 | 23.997 |
| blackout/ph.no_history | 16.714 [16.456, 16.956] | 18.684 [16.761, 20.584] | 46.224 | 6.478 | 0.0 | 0/192 | 16.588 |
| offset4/dmdc16.adaptive | 16.987 [16.715, 17.259] | 31.103 [30.171, 32.002] | 39.063 | 24.594 | 0.0 | 0/64 | 28.260 |
| offset4/free.adaptive | 17.026 [16.756, 17.296] | 31.131 [30.206, 32.025] | 39.049 | 24.603 | 0.0 | 0/192 | 28.297 |
| offset4/gru.adaptive | 17.107 [16.838, 17.382] | 31.133 [30.202, 32.023] | 39.043 | 24.599 | 0.0 | 0/192 | 28.257 |
| offset4/linear.adaptive | 17.024 [16.755, 17.294] | 31.149 [30.220, 32.044] | 39.038 | 24.611 | 0.0 | 0/64 | 28.314 |
| offset4/lowrank.adaptive | 17.026 [16.757, 17.296] | 31.127 [30.202, 32.022] | 39.051 | 24.599 | 0.0 | 0/192 | 28.291 |
| offset4/lqr32.adaptive | 17.008 [16.739, 17.277] | 31.146 [30.217, 32.041] | 39.040 | 24.615 | 0.0 | 0/64 | 28.311 |
| offset4/ph.adaptive | 17.023 [16.753, 17.293] | 31.155 [30.224, 32.049] | 39.034 | 24.616 | 0.0 | 0/192 | 28.323 |
| offset4/ph.fixed | 1.784 [-0.530, 4.330] | -3.779 [-7.904, 0.666] | 58.681 | -21.400 | 57.3 | 192/192 | -9.081 |
| offset4/ph.no_history | 16.642 [16.392, 16.875] | 17.764 [15.897, 19.648] | 46.783 | 6.661 | 0.0 | 0/192 | 15.703 |
| partial4/dmdc16.adaptive | 16.885 [16.584, 17.182] | 31.243 [30.065, 32.358] | 38.914 | 22.955 | 0.0 | 0/64 | 28.308 |
| partial4/free.adaptive | 16.927 [16.628, 17.222] | 31.188 [30.000, 32.309] | 38.944 | 22.775 | 0.0 | 0/192 | 28.270 |
| partial4/gru.adaptive | 17.007 [16.702, 17.305] | 31.227 [30.026, 32.358] | 38.918 | 22.732 | 0.0 | 0/192 | 28.269 |
| partial4/linear.adaptive | 16.925 [16.626, 17.220] | 31.213 [30.024, 32.336] | 38.929 | 22.809 | 0.0 | 0/64 | 28.270 |
| partial4/lowrank.adaptive | 16.928 [16.628, 17.222] | 31.181 [29.993, 32.297] | 38.949 | 22.772 | 0.0 | 0/192 | 28.240 |
| partial4/lqr32.adaptive | 16.906 [16.607, 17.201] | 31.217 [30.031, 32.339] | 38.927 | 22.831 | 0.0 | 0/64 | 28.274 |
| partial4/ph.adaptive | 16.924 [16.624, 17.219] | 31.229 [30.042, 32.353] | 38.921 | 22.835 | 0.0 | 0/192 | 28.311 |
| partial4/ph.fixed | -4.067 [-5.251, -2.869] | -3.599 [-6.511, -1.178] | 58.565 | -20.222 | 56.8 | 192/192 | -9.067 |
| partial4/ph.no_history | 16.611 [16.358, 16.846] | 16.627 [14.885, 18.370] | 47.468 | 6.051 | 0.0 | 0/192 | 14.588 |
| unobserved/linear.prior_only | 16.457 [16.164, 16.729] | 14.299 [11.180, 17.369] | 48.554 | -4.684 | 18.8 | 0/64 | 11.530 |
| unobserved/ph.prior_only | 16.457 [16.162, 16.730] | 14.302 [11.186, 17.368] | 48.554 | -4.642 | 17.2 | 0/192 | 11.564 |

### Paired H100 comparisons for adaptive pH

| Method | Reference | Gain difference in pp [95% CI] | Cost saved [95% CI] | Win fraction |
|---|---|---:|---:|---:|
| all/ph.adaptive | all/linear.adaptive | 0.003 [-6.96e-05, 0.006] | 0.002 [-8.11e-05, 0.004] | 0.620 |
| all/ph.adaptive | all/dmdc16.adaptive | -0.046 [-0.077, -0.016] | -0.026 [-0.044, -0.009] | 0.422 |
| all/ph.adaptive | all/lqr32.adaptive | -0.003 [-0.007, 0.001] | -0.002 [-0.004, 0.001] | 0.417 |
| all/ph.adaptive | all/free.adaptive | 0.001 [-0.010, 0.010] | -8.59e-05 [-0.006, 0.005] | 0.562 |
| all/ph.adaptive | all/lowrank.adaptive | 0.003 [-0.009, 0.013] | 0.001 [-0.006, 0.007] | 0.536 |
| all/ph.adaptive | all/gru.adaptive | 0.040 [-0.002, 0.102] | 0.021 [-0.003, 0.056] | 0.646 |
| all/ph.adaptive | all/ph.fixed | 1.675 [1.224, 2.146] | 0.962 [0.695, 1.243] | 0.781 |
| all/ph.adaptive | all/ph.no_history | 10.845 [9.090, 12.550] | 6.362 [5.282, 7.431] | 0.906 |
| partial4/ph.adaptive | partial4/linear.adaptive | 0.015 [0.004, 0.026] | 0.008 [0.002, 0.015] | 0.688 |
| partial4/ph.adaptive | partial4/dmdc16.adaptive | -0.015 [-0.044, 0.015] | -0.007 [-0.023, 0.010] | 0.453 |
| partial4/ph.adaptive | partial4/lqr32.adaptive | 0.012 [8.92e-05, 0.023] | 0.007 [-2.33e-04, 0.014] | 0.667 |
| partial4/ph.adaptive | partial4/free.adaptive | 0.040 [0.001, 0.100] | 0.023 [3.41e-04, 0.058] | 0.667 |
| partial4/ph.adaptive | partial4/lowrank.adaptive | 0.048 [0.004, 0.110] | 0.028 [0.001, 0.065] | 0.729 |
| partial4/ph.adaptive | partial4/gru.adaptive | 0.002 [-0.059, 0.043] | -0.002 [-0.040, 0.023] | 0.630 |
| partial4/ph.adaptive | partial4/ph.fixed | 34.828 [32.957, 37.038] | 19.644 [18.687, 20.655] | 1.000 |
| partial4/ph.adaptive | partial4/ph.no_history | 14.602 [12.801, 16.343] | 8.547 [7.424, 9.659] | 0.927 |
| blackout/ph.adaptive | blackout/linear.adaptive | 0.002 [-0.003, 0.007] | 0.001 [-0.002, 0.004] | 0.599 |
| blackout/ph.adaptive | blackout/dmdc16.adaptive | -0.071 [-0.110, -0.034] | -0.039 [-0.061, -0.018] | 0.370 |
| blackout/ph.adaptive | blackout/lqr32.adaptive | -0.008 [-0.016, -0.001] | -0.004 [-0.009, -4.25e-04] | 0.448 |
| blackout/ph.adaptive | blackout/free.adaptive | 0.003 [-0.008, 0.014] | 0.001 [-0.005, 0.007] | 0.573 |
| blackout/ph.adaptive | blackout/lowrank.adaptive | 0.005 [-0.007, 0.016] | 0.003 [-0.005, 0.009] | 0.573 |
| blackout/ph.adaptive | blackout/gru.adaptive | 0.042 [-0.005, 0.111] | 0.021 [-0.006, 0.059] | 0.646 |
| blackout/ph.adaptive | blackout/ph.fixed | 3.636 [3.060, 4.219] | 2.098 [1.748, 2.456] | 0.953 |
| blackout/ph.adaptive | blackout/ph.no_history | 12.442 [10.579, 14.250] | 7.269 [6.128, 8.391] | 0.938 |
| offset4/ph.adaptive | offset4/linear.adaptive | 0.005 [-1.65e-04, 0.011] | 0.003 [-5.55e-05, 0.007] | 0.661 |
| offset4/ph.adaptive | offset4/dmdc16.adaptive | 0.052 [0.032, 0.071] | 0.029 [0.018, 0.040] | 0.740 |
| offset4/ph.adaptive | offset4/lqr32.adaptive | 0.008 [0.001, 0.016] | 0.005 [0.001, 0.010] | 0.521 |
| offset4/ph.adaptive | offset4/free.adaptive | 0.024 [-0.003, 0.046] | 0.014 [-0.002, 0.028] | 0.656 |
| offset4/ph.adaptive | offset4/lowrank.adaptive | 0.028 [-0.004, 0.056] | 0.016 [-0.004, 0.034] | 0.693 |
| offset4/ph.adaptive | offset4/gru.adaptive | 0.022 [-0.066, 0.082] | 0.009 [-0.045, 0.045] | 0.703 |
| offset4/ph.adaptive | offset4/ph.fixed | 34.934 [30.624, 38.767] | 19.646 [17.269, 21.669] | 1.000 |
| offset4/ph.adaptive | offset4/ph.no_history | 13.391 [11.636, 15.098] | 7.749 [6.697, 8.769] | 0.984 |

## kuramoto_sivashinsky

| Sensor layout / arm | H20 gain % [95% CI] | H100 gain % [95% CI] | H100 cost | H100 CVaR10 % | H100 negative or invalid % | Failures | H100 native gain % |
|---|---:|---:|---:|---:|---:|---:|---:|
| zero | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 150.590 | 0.000 | 0.0 | 0/64 | 0.000 |
| all/dmdc16.adaptive | 12.653 [12.302, 13.007] | -5.669 [-6.941, -4.394] | 159.128 | -15.133 | 85.9 | 0/64 | -5.660 |
| all/free.adaptive | 19.300 [18.012, 20.439] | -107.623 [-179.602, -57.912] | 312.337 | -294.068 | 100.0 | 123/192 | -105.206 |
| all/gru.adaptive | 12.125 [9.783, 16.029] | -7.073 [-11.164, -3.697] | 161.226 | -21.760 | 84.4 | 0/192 | -7.246 |
| all/linear.adaptive | 10.053 [9.760, 10.355] | -23.501 [-28.771, -18.864] | 185.839 | -76.445 | 100.0 | 0/64 | -22.754 |
| all/lowrank.adaptive | 19.455 [18.026, 20.690] | -105.714 [-170.737, -57.843] | 309.654 | -273.479 | 100.0 | 117/192 | -103.300 |
| all/lqr32.adaptive | 10.245 [9.952, 10.546] | -23.643 [-28.914, -18.918] | 186.057 | -75.947 | 100.0 | 0/64 | -22.817 |
| all/ph.adaptive | 14.265 [13.663, 14.961] | -52.273 [-65.272, -43.303] | 229.329 | -129.333 | 99.5 | 0/192 | -51.253 |
| all/ph.fixed | 8.811 [6.991, 10.538] | -109.820 [-169.269, -70.144] | 315.862 | -246.278 | 100.0 | 0/192 | -108.486 |
| all/ph.no_history | -508.235 [-553.464, -471.262] | -768.912 [-828.508, -708.207] | 1308.223 | -786.373 | 100.0 | 0/192 | -766.374 |
| blackout/dmdc16.adaptive | 13.025 [12.679, 13.362] | -5.129 [-6.449, -3.876] | 158.264 | -15.537 | 82.8 | 0/64 | -5.106 |
| blackout/free.adaptive | 19.791 [19.070, 20.638] | -80.924 [-132.214, -44.723] | 272.416 | -167.410 | 100.0 | 85/192 | -79.261 |
| blackout/gru.adaptive | 12.973 [10.450, 17.088] | -6.232 [-7.676, -4.764] | 159.937 | -20.518 | 83.9 | 0/192 | -6.443 |
| blackout/linear.adaptive | 10.515 [10.221, 10.810] | -15.910 [-18.510, -13.524] | 174.522 | -37.830 | 98.4 | 0/64 | -15.520 |
| blackout/lowrank.adaptive | 19.966 [19.167, 20.913] | -86.503 [-127.585, -55.781] | 280.784 | -201.172 | 100.0 | 102/192 | -84.669 |
| blackout/lqr32.adaptive | 10.686 [10.392, 10.979] | -16.161 [-19.033, -13.564] | 174.879 | -42.199 | 98.4 | 0/64 | -15.779 |
| blackout/ph.adaptive | 14.340 [13.681, 15.153] | -34.166 [-39.820, -28.617] | 201.971 | -93.162 | 100.0 | 0/192 | -33.347 |
| blackout/ph.fixed | 10.616 [9.532, 11.800] | -54.544 [-78.257, -34.494] | 232.760 | -136.647 | 99.5 | 0/192 | -53.591 |
| blackout/ph.no_history | -506.189 [-551.410, -469.669] | -766.438 [-824.827, -704.248] | 1304.499 | -783.434 | 100.0 | 0/192 | -763.861 |
| offset4/dmdc16.adaptive | 12.188 [11.858, 12.524] | -5.804 [-6.774, -4.855] | 159.345 | -12.929 | 95.3 | 0/64 | -5.764 |
| offset4/free.adaptive | 19.261 [18.278, 20.361] | NA | NA | NA | 100.0 | 192/192 | NA |
| offset4/gru.adaptive | 13.244 [10.826, 16.964] | -21.381 [-26.009, -16.862] | 182.747 | -45.378 | 94.3 | 0/192 | -21.088 |
| offset4/linear.adaptive | 10.361 [10.074, 10.656] | -19.374 [-20.800, -17.976] | 179.740 | -30.435 | 100.0 | 0/64 | -18.870 |
| offset4/lowrank.adaptive | 19.372 [18.299, 20.542] | NA | NA | NA | 100.0 | 192/192 | NA |
| offset4/lqr32.adaptive | 10.550 [10.263, 10.845] | -19.195 [-20.608, -17.791] | 179.472 | -29.486 | 100.0 | 0/64 | -18.797 |
| offset4/ph.adaptive | 13.941 [13.153, 14.950] | -123.538 [-159.136, -94.151] | 336.506 | -232.785 | 100.0 | 0/192 | -119.030 |
| offset4/ph.fixed | -242.122 [-327.272, -155.359] | -698.226 [-763.349, -633.988] | 1202.095 | -1228.737 | 100.0 | 81/192 | -692.366 |
| offset4/ph.no_history | -497.673 [-540.918, -462.590] | -743.069 [-797.862, -688.763] | 1269.312 | -760.139 | 100.0 | 0/192 | -740.643 |
| partial4/dmdc16.adaptive | 12.225 [11.879, 12.580] | -6.698 [-7.650, -5.768] | 160.672 | -13.798 | 96.9 | 0/64 | -6.640 |
| partial4/free.adaptive | 19.495 [18.890, 20.172] | NA | NA | NA | 100.0 | 190/192 | NA |
| partial4/gru.adaptive | 12.653 [9.343, 17.317] | -52.780 [-73.385, -38.269] | 230.022 | -118.227 | 99.5 | 0/192 | -51.249 |
| partial4/linear.adaptive | 10.667 [10.378, 10.964] | -37.706 [-38.824, -36.419] | 207.378 | -44.865 | 100.0 | 0/64 | -36.678 |
| partial4/lowrank.adaptive | 19.712 [19.037, 20.521] | NA | NA | NA | 100.0 | 190/192 | NA |
| partial4/lqr32.adaptive | 10.813 [10.523, 11.112] | -35.503 [-36.514, -34.369] | 204.058 | -41.590 | 100.0 | 0/64 | -34.661 |
| partial4/ph.adaptive | 13.903 [13.272, 14.685] | -126.736 [-197.224, -48.673] | 341.661 | -307.858 | 100.0 | 0/192 | -123.077 |
| partial4/ph.fixed | -12.873 [-19.040, -8.510] | -370.220 [-473.377, -263.029] | 708.060 | -845.654 | 100.0 | 13/192 | -365.984 |
| partial4/ph.no_history | -497.373 [-540.538, -461.824] | -774.759 [-836.348, -707.167] | 1317.024 | -792.311 | 100.0 | 0/192 | -771.893 |
| unobserved/linear.prior_only | 10.830 [10.563, 11.107] | -194.414 [-195.336, -193.509] | 443.286 | -201.646 | 100.0 | 0/64 | -187.269 |
| unobserved/ph.prior_only | 13.622 [12.919, 14.524] | -102.003 [-148.971, -72.652] | 304.134 | -106.260 | 100.0 | 0/192 | -100.655 |

### Paired H100 comparisons for adaptive pH

| Method | Reference | Gain difference in pp [95% CI] | Cost saved [95% CI] | Win fraction |
|---|---|---:|---:|---:|
| all/ph.adaptive | all/linear.adaptive | -28.772 [-42.392, -18.063] | -43.491 [-64.077, -27.353] | 0.156 |
| all/ph.adaptive | all/dmdc16.adaptive | -46.603 [-59.610, -37.501] | -70.201 [-89.875, -56.441] | 0.021 |
| all/ph.adaptive | all/lqr32.adaptive | -28.630 [-42.292, -17.751] | -43.272 [-63.862, -26.910] | 0.177 |
| all/ph.adaptive | all/free.adaptive | 55.350 [-3.838, 134.702] | 83.008 [-5.715, 201.304] | 0.750 |
| all/ph.adaptive | all/lowrank.adaptive | 53.441 [-3.959, 126.232] | 80.324 [-6.045, 189.820] | 0.708 |
| all/ph.adaptive | all/gru.adaptive | -45.200 [-60.463, -34.609] | -68.103 [-91.083, -52.126] | 0.031 |
| all/ph.adaptive | all/ph.fixed | 57.548 [21.551, 108.838] | 86.532 [32.390, 163.744] | 0.771 |
| all/ph.adaptive | all/ph.no_history | 716.640 [659.742, 783.353] | 1078.893 [993.003, 1179.587] | 1.000 |
| partial4/ph.adaptive | partial4/linear.adaptive | -89.030 [-159.468, -11.037] | -134.282 [-240.921, -16.654] | 0.240 |
| partial4/ph.adaptive | partial4/dmdc16.adaptive | -120.038 [-190.387, -41.957] | -180.988 [-287.513, -63.289] | 0.005 |
| partial4/ph.adaptive | partial4/lqr32.adaptive | -91.233 [-161.648, -13.235] | -137.603 [-244.290, -19.925] | 0.229 |
| partial4/ph.adaptive | partial4/free.adaptive | NA | NA | NA |
| partial4/ph.adaptive | partial4/lowrank.adaptive | NA | NA | NA |
| partial4/ph.adaptive | partial4/gru.adaptive | -73.956 [-131.957, -3.526] | -111.638 [-199.566, -5.298] | 0.292 |
| partial4/ph.adaptive | partial4/ph.fixed | 243.483 [167.486, 329.087] | 366.399 [251.488, 495.508] | 0.891 |
| partial4/ph.adaptive | partial4/ph.no_history | 648.023 [558.992, 788.311] | 975.363 [841.562, 1186.992] | 1.000 |
| blackout/ph.adaptive | blackout/linear.adaptive | -18.256 [-23.873, -12.658] | -27.449 [-35.927, -19.010] | 0.198 |
| blackout/ph.adaptive | blackout/dmdc16.adaptive | -29.038 [-34.838, -23.398] | -43.707 [-52.425, -35.251] | 0.047 |
| blackout/ph.adaptive | blackout/lqr32.adaptive | -18.005 [-23.713, -12.297] | -27.091 [-35.689, -18.478] | 0.229 |
| blackout/ph.adaptive | blackout/free.adaptive | 46.758 [9.152, 95.530] | 70.446 [13.971, 143.642] | 0.776 |
| blackout/ph.adaptive | blackout/lowrank.adaptive | 52.337 [20.214, 91.850] | 78.813 [30.450, 138.345] | 0.844 |
| blackout/ph.adaptive | blackout/gru.adaptive | -27.934 [-33.698, -22.307] | -42.033 [-50.687, -33.581] | 0.057 |
| blackout/ph.adaptive | blackout/ph.fixed | 20.378 [2.267, 43.475] | 30.789 [3.351, 65.840] | 0.656 |
| blackout/ph.adaptive | blackout/ph.no_history | 732.272 [674.513, 788.177] | 1102.528 [1015.673, 1186.961] | 1.000 |
| offset4/ph.adaptive | offset4/linear.adaptive | -104.164 [-139.791, -74.817] | -156.766 [-210.368, -112.568] | 0.005 |
| offset4/ph.adaptive | offset4/dmdc16.adaptive | -117.734 [-153.245, -88.433] | -177.162 [-230.590, -133.136] | 0.000 |
| offset4/ph.adaptive | offset4/lqr32.adaptive | -104.343 [-140.011, -75.035] | -157.035 [-210.756, -112.901] | 0.005 |
| offset4/ph.adaptive | offset4/free.adaptive | NA | NA | NA |
| offset4/ph.adaptive | offset4/lowrank.adaptive | NA | NA | NA |
| offset4/ph.adaptive | offset4/gru.adaptive | -102.157 [-134.304, -75.943] | -153.759 [-202.207, -114.238] | 0.021 |
| offset4/ph.adaptive | offset4/ph.fixed | 574.687 [499.011, 653.779] | 865.588 [751.655, 984.531] | 1.000 |
| offset4/ph.adaptive | offset4/ph.no_history | 619.531 [567.137, 702.037] | 932.805 [853.915, 1056.834] | 1.000 |

A positive gain difference or cost saving favors the first method. Failure counts are training-by-trajectory cells. With no observed failures on 64 independent trajectories, the one-sided 95% upper limit for a failure in any of the fitted models on a new trajectory is 4.57%, conditional on the models.

The complete primary and secondary contrasts, including the two separate tail measures and failure definitions, are in [statistics.json](statistics.json). The [seed table](seed_metrics.csv) separates the validation pilot from development evaluations.
