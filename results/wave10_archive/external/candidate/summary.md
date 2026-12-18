# Offline observer transfer to ControlGym

Every new arm uses 64 of the same paired resets per task as the reference panel. Training uses one offline dataset and three learned seeds. The adaptive linear reference is fixed. Intervals use 20,000 crossed draws and are pointwise. Results are conditional on the dataset.

The half-action controller clips the estimated task coordinate to ±1.2 and then multiplies by −0.5. Its task map comes from the fitted DMDc input matrix. The frozen MPC controls use the original six-step projected Adam planner. See [the protocol](../../../../docs/WAVE10_EXTERNAL.md) for the distinction between the proxy and physical cost.

## burgers

| Layout / controller.observer | H20 gain % [95% CI] | H100 gain % [95% CI] | H100 cost | CVaR10 % | Negative or invalid % | Failures | Native gain % |
|---|---:|---:|---:|---:|---:|---:|---:|
| all/dmdc16.adaptive | 62.731 [62.138, 63.307] | -49.405 [-56.755, -42.138] | 5.706 | -106.546 | 98.4 | 0/64 | -53.481 |
| all/half.adaptive_linear | 49.270 [48.632, 49.898] | 42.114 [40.727, 43.512] | 2.256 | 32.131 | 0.0 | 0/64 | 40.389 |
| all/half.adaptive_ph | 49.216 [48.580, 49.845] | 42.802 [41.393, 44.235] | 2.229 | 32.865 | 0.0 | 0/192 | 40.983 |
| all/half.contrast | 46.887 [45.925, 47.823] | 49.975 [47.429, 52.493] | 1.976 | 45.240 | 0.0 | 0/192 | 48.247 |
| all/half.direct | 47.841 [46.779, 48.857] | 57.082 [51.246, 66.544] | 1.706 | 51.053 | 0.0 | 0/192 | 55.214 |
| all/half.state | 47.121 [46.133, 48.079] | 15.884 [9.136, 21.482] | 3.269 | -0.760 | 9.9 | 0/192 | 14.766 |
| all/linear.adaptive | 63.714 [63.083, 64.327] | -52.909 [-60.991, -44.904] | 5.824 | -115.508 | 98.4 | 0/64 | -59.966 |
| all/linear.contrast | 59.408 [56.925, 62.119] | -173.408 [-215.020, -124.180] | 10.351 | -298.071 | 100.0 | 0/192 | -175.746 |
| all/linear.state | 52.014 [49.994, 54.020] | -460.177 [-575.745, -355.032] | 21.181 | -716.354 | 100.0 | 0/192 | -453.364 |
| all/lqr32.adaptive | 64.007 [63.468, 64.536] | -52.773 [-60.711, -44.930] | 5.823 | -114.423 | 98.4 | 0/64 | -59.799 |
| all/ph.adaptive | 63.867 [63.240, 64.482] | -55.238 [-63.535, -47.011] | 5.913 | -118.499 | 99.5 | 0/192 | -62.471 |
| all/ph.contrast | 59.409 [56.935, 62.112] | -173.580 [-214.973, -124.799] | 10.358 | -298.298 | 100.0 | 0/192 | -175.929 |
| all/ph.state | 52.058 [50.048, 54.064] | -458.836 [-574.020, -355.826] | 21.130 | -714.726 | 100.0 | 0/192 | -452.076 |
| blackout/dmdc16.adaptive | 62.694 [62.096, 63.282] | -51.605 [-59.071, -44.244] | 5.791 | -109.796 | 100.0 | 0/64 | -55.692 |
| blackout/half.adaptive_linear | 49.285 [48.641, 49.916] | 41.019 [39.600, 42.420] | 2.301 | 30.049 | 0.0 | 0/64 | 39.279 |
| blackout/half.adaptive_ph | 49.230 [48.587, 49.864] | 41.991 [40.562, 43.418] | 2.263 | 31.144 | 0.0 | 0/192 | 40.145 |
| blackout/half.contrast | 45.866 [44.851, 46.895] | 32.791 [30.373, 34.880] | 2.637 | 24.864 | 0.0 | 0/192 | 31.160 |
| blackout/half.direct | 47.971 [46.879, 48.994] | 55.080 [48.533, 66.904] | 1.788 | 50.108 | 0.0 | 0/192 | 53.207 |
| blackout/half.state | 46.474 [45.502, 47.434] | 6.333 [-2.611, 12.902] | 3.633 | -13.958 | 28.1 | 0/192 | 5.216 |
| blackout/linear.adaptive | 63.682 [63.040, 64.311] | -55.626 [-63.824, -47.484] | 5.929 | -119.953 | 100.0 | 0/64 | -62.873 |
| blackout/lqr32.adaptive | 63.973 [63.420, 64.516] | -55.656 [-63.706, -47.660] | 5.934 | -119.042 | 100.0 | 0/64 | -62.880 |
| blackout/ph.adaptive | 63.841 [63.200, 64.468] | -57.695 [-66.154, -49.367] | 6.008 | -122.692 | 100.0 | 0/192 | -65.098 |
| unobserved/linear.prior_only | 63.561 [62.930, 64.175] | -90.368 [-99.983, -80.842] | 7.262 | -164.805 | 100.0 | 0/64 | -98.276 |
| unobserved/ph.prior_only | 63.740 [63.099, 64.360] | -93.571 [-103.421, -83.867] | 7.383 | -169.519 | 100.0 | 0/192 | -102.970 |
| zero | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 3.968 | 0.000 | 0.0 | 0/64 | 0.000 |

### Paired H100 observer and planner effects

| Method | Reference | Gain difference in pp [95% CI] | Cost saved [95% CI] | Win fraction |
|---|---|---:|---:|---:|
| all/half.contrast | all/half.state | 34.091 [29.022, 38.797] | 1.293 [1.090, 1.453] | 1.000 |
| all/half.direct | all/half.state | 41.199 [32.339, 49.165] | 1.563 [1.230, 1.867] | 1.000 |
| all/half.direct | all/half.contrast | 7.108 [3.204, 13.983] | 0.270 [0.125, 0.532] | 0.932 |
| all/half.adaptive_ph | all/half.adaptive_linear | 0.688 [0.470, 0.909] | 0.028 [0.019, 0.037] | 0.979 |
| all/half.state | all/half.adaptive_linear | -26.231 [-32.831, -21.007] | -1.013 [-1.263, -0.811] | 0.000 |
| all/half.state | all/half.adaptive_ph | -26.919 [-33.516, -21.907] | -1.040 [-1.291, -0.848] | 0.000 |
| all/half.contrast | all/half.adaptive_linear | 7.860 [5.258, 10.621] | 0.280 [0.193, 0.372] | 0.958 |
| all/half.contrast | all/half.adaptive_ph | 7.173 [4.546, 10.076] | 0.252 [0.163, 0.351] | 0.948 |
| all/half.direct | all/half.adaptive_linear | 14.968 [8.951, 24.143] | 0.550 [0.326, 0.897] | 0.990 |
| all/half.direct | all/half.adaptive_ph | 14.280 [8.211, 23.672] | 0.522 [0.296, 0.878] | 0.974 |
| all/linear.contrast | all/linear.state | 286.769 [142.526, 392.847] | 10.830 [5.328, 14.870] | 1.000 |
| all/linear.contrast | all/linear.adaptive | -120.499 [-158.462, -69.893] | -4.527 [-5.963, -2.578] | 0.000 |
| all/linear.contrast | all/half.contrast | -223.383 [-266.255, -174.310] | -8.374 [-9.877, -6.448] | 0.000 |
| all/linear.state | all/linear.adaptive | -407.268 [-522.104, -303.151] | -15.357 [-19.888, -11.335] | 0.000 |
| all/linear.state | all/half.state | -476.060 [-585.425, -373.217] | -17.912 [-22.172, -13.962] | 0.000 |
| all/ph.contrast | all/ph.state | 285.256 [143.746, 390.980] | 10.773 [5.374, 14.822] | 1.000 |
| all/ph.contrast | all/ph.adaptive | -118.342 [-155.009, -69.875] | -4.445 [-5.829, -2.577] | 0.000 |
| all/ph.contrast | all/half.contrast | -223.555 [-266.189, -174.905] | -8.382 [-9.874, -6.473] | 0.000 |
| all/ph.state | all/ph.adaptive | -403.598 [-517.908, -300.764] | -15.217 [-19.725, -11.248] | 0.000 |
| all/ph.state | all/half.state | -474.720 [-583.777, -373.854] | -17.861 [-22.123, -14.005] | 0.000 |
| all/ph.state | all/linear.state | 1.341 [-1.104, 3.745] | 0.050 [-0.043, 0.143] | 0.667 |
| all/ph.contrast | all/linear.contrast | -0.172 [-0.586, 0.099] | -0.007 [-0.024, 0.004] | 0.411 |
| blackout/half.contrast | blackout/half.state | 26.458 [19.624, 36.351] | 0.996 [0.745, 1.390] | 1.000 |
| blackout/half.direct | blackout/half.state | 48.746 [38.302, 57.142] | 1.844 [1.440, 2.142] | 1.000 |
| blackout/half.direct | blackout/half.contrast | 22.289 [14.397, 36.435] | 0.849 [0.554, 1.402] | 1.000 |
| blackout/half.adaptive_ph | blackout/half.adaptive_linear | 0.972 [0.753, 1.206] | 0.039 [0.030, 0.048] | 0.995 |
| blackout/half.state | blackout/half.adaptive_linear | -34.686 [-43.738, -28.832] | -1.332 [-1.685, -1.122] | 0.000 |
| blackout/half.state | blackout/half.adaptive_ph | -35.658 [-44.700, -29.906] | -1.370 [-1.723, -1.165] | 0.000 |
| blackout/half.contrast | blackout/half.adaptive_linear | -8.228 [-10.582, -6.345] | -0.336 [-0.433, -0.259] | 0.016 |
| blackout/half.contrast | blackout/half.adaptive_ph | -9.200 [-11.349, -7.498] | -0.374 [-0.465, -0.302] | 0.010 |
| blackout/half.direct | blackout/half.adaptive_linear | 14.060 [7.080, 25.587] | 0.513 [0.253, 0.957] | 0.979 |
| blackout/half.direct | blackout/half.adaptive_ph | 13.088 [6.040, 24.822] | 0.474 [0.211, 0.926] | 0.958 |
| blackout/half.state | all/half.state | -9.550 [-12.003, -7.083] | -0.364 [-0.464, -0.263] | 0.000 |
| blackout/half.contrast | all/half.contrast | -17.184 [-22.074, -13.793] | -0.661 [-0.851, -0.533] | 0.000 |
| blackout/half.direct | all/half.direct | -2.003 [-3.669, 0.336] | -0.082 [-0.152, 0.014] | 0.260 |
| blackout/half.adaptive_linear | all/half.adaptive_linear | -1.095 [-1.481, -0.706] | -0.045 [-0.059, -0.030] | 0.219 |
| blackout/half.adaptive_ph | all/half.adaptive_ph | -0.811 [-1.211, -0.407] | -0.034 [-0.049, -0.019] | 0.307 |

## allen_cahn

| Layout / controller.observer | H20 gain % [95% CI] | H100 gain % [95% CI] | H100 cost | CVaR10 % | Negative or invalid % | Failures | Native gain % |
|---|---:|---:|---:|---:|---:|---:|---:|
| all/dmdc16.adaptive | 17.241 [16.924, 17.563] | 31.407 [30.209, 32.552] | 38.791 | 23.004 | 0.0 | 0/64 | 28.458 |
| all/half.adaptive_linear | 4.128 [4.059, 4.193] | 8.414 [8.120, 8.720] | 52.136 | 6.692 | 0.0 | 0/64 | 8.058 |
| all/half.adaptive_ph | 4.127 [4.058, 4.192] | 8.345 [8.049, 8.652] | 52.176 | 6.618 | 0.0 | 0/192 | 8.002 |
| all/half.contrast | 3.949 [3.853, 4.037] | 5.880 [5.504, 6.245] | 53.586 | 3.336 | 0.0 | 0/192 | 5.743 |
| all/half.direct | 3.948 [3.854, 4.033] | 6.021 [5.628, 6.391] | 53.504 | 3.455 | 0.0 | 0/192 | 5.882 |
| all/half.state | 4.019 [3.939, 4.095] | 6.148 [5.808, 6.504] | 53.440 | 3.986 | 0.0 | 0/192 | 6.013 |
| all/linear.adaptive | 17.275 [16.960, 17.595] | 31.358 [30.160, 32.504] | 38.819 | 22.942 | 0.0 | 0/64 | 28.405 |
| all/linear.contrast | 14.950 [13.425, 16.262] | 6.761 [0.125, 13.004] | 52.575 | -8.310 | 30.7 | 0/192 | 3.775 |
| all/linear.state | 16.063 [15.469, 16.653] | 7.846 [5.204, 10.589] | 52.055 | -3.780 | 20.8 | 0/192 | 4.658 |
| all/lqr32.adaptive | 17.262 [16.946, 17.582] | 31.365 [30.168, 32.510] | 38.816 | 22.959 | 0.0 | 0/64 | 28.411 |
| all/ph.adaptive | 17.274 [16.959, 17.594] | 31.361 [30.163, 32.509] | 38.817 | 22.945 | 0.0 | 0/192 | 28.415 |
| all/ph.contrast | 14.951 [13.426, 16.261] | 6.770 [0.134, 13.013] | 52.570 | -8.305 | 30.7 | 0/192 | 3.785 |
| all/ph.state | 16.063 [15.469, 16.652] | 7.860 [5.217, 10.604] | 52.047 | -3.769 | 20.8 | 0/192 | 4.673 |
| blackout/dmdc16.adaptive | 17.183 [16.841, 17.521] | 31.197 [30.003, 32.341] | 38.915 | 23.076 | 0.0 | 0/64 | 28.153 |
| blackout/half.adaptive_linear | 4.119 [4.046, 4.187] | 8.358 [8.044, 8.684] | 52.170 | 6.356 | 0.0 | 0/64 | 8.006 |
| blackout/half.adaptive_ph | 4.118 [4.045, 4.186] | 8.283 [7.968, 8.610] | 52.214 | 6.269 | 0.0 | 0/192 | 7.944 |
| blackout/half.contrast | 3.856 [3.760, 3.944] | 5.439 [4.905, 5.900] | 53.835 | 1.950 | 1.0 | 0/192 | 5.308 |
| blackout/half.direct | 3.883 [3.785, 3.972] | 5.536 [4.877, 6.058] | 53.776 | 1.473 | 2.6 | 0/192 | 5.400 |
| blackout/half.state | 3.954 [3.868, 4.035] | 5.779 [5.333, 6.213] | 53.650 | 2.352 | 1.0 | 0/192 | 5.647 |
| blackout/linear.adaptive | 17.219 [16.878, 17.555] | 31.124 [29.921, 32.274] | 38.955 | 22.997 | 0.0 | 0/64 | 28.073 |
| blackout/lqr32.adaptive | 17.204 [16.863, 17.540] | 31.134 [29.933, 32.283] | 38.950 | 23.011 | 0.0 | 0/64 | 28.083 |
| blackout/ph.adaptive | 17.218 [16.877, 17.554] | 31.126 [29.924, 32.276] | 38.954 | 23.000 | 0.0 | 0/192 | 28.084 |
| unobserved/linear.prior_only | 16.457 [16.164, 16.729] | 14.299 [11.180, 17.369] | 48.554 | -4.684 | 18.8 | 0/64 | 11.530 |
| unobserved/ph.prior_only | 16.457 [16.162, 16.730] | 14.302 [11.186, 17.368] | 48.554 | -4.642 | 17.2 | 0/192 | 11.564 |
| zero | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 56.900 | 0.000 | 0.0 | 0/64 | 0.000 |

### Paired H100 observer and planner effects

| Method | Reference | Gain difference in pp [95% CI] | Cost saved [95% CI] | Win fraction |
|---|---|---:|---:|---:|
| all/half.contrast | all/half.state | -0.269 [-0.445, -0.113] | -0.147 [-0.243, -0.060] | 0.250 |
| all/half.direct | all/half.state | -0.128 [-0.338, 0.002] | -0.065 [-0.174, 0.006] | 0.495 |
| all/half.direct | all/half.contrast | 0.141 [0.005, 0.283] | 0.082 [0.006, 0.161] | 0.635 |
| all/half.adaptive_ph | all/half.adaptive_linear | -0.069 [-0.073, -0.064] | -0.040 [-0.043, -0.037] | 0.000 |
| all/half.state | all/half.adaptive_linear | -2.266 [-2.419, -2.112] | -1.304 [-1.407, -1.201] | 0.000 |
| all/half.state | all/half.adaptive_ph | -2.197 [-2.348, -2.046] | -1.264 [-1.365, -1.163] | 0.000 |
| all/half.contrast | all/half.adaptive_linear | -2.535 [-2.722, -2.375] | -1.451 [-1.567, -1.348] | 0.000 |
| all/half.contrast | all/half.adaptive_ph | -2.466 [-2.653, -2.307] | -1.411 [-1.527, -1.309] | 0.000 |
| all/half.direct | all/half.adaptive_linear | -2.394 [-2.599, -2.241] | -1.369 [-1.489, -1.270] | 0.000 |
| all/half.direct | all/half.adaptive_ph | -2.325 [-2.530, -2.173] | -1.329 [-1.448, -1.232] | 0.000 |
| all/linear.contrast | all/linear.state | -1.085 [-6.399, 5.926] | -0.520 [-3.590, 3.453] | 0.370 |
| all/linear.contrast | all/linear.adaptive | -24.597 [-31.223, -18.732] | -13.756 [-17.584, -10.382] | 0.000 |
| all/linear.contrast | all/half.contrast | 0.881 [-5.767, 7.112] | 1.012 [-2.798, 4.604] | 0.505 |
| all/linear.state | all/linear.adaptive | -23.512 [-25.449, -21.107] | -13.236 [-14.202, -11.930] | 0.000 |
| all/linear.state | all/half.state | 1.698 [-1.095, 4.569] | 1.385 [-0.181, 3.021] | 0.568 |
| all/ph.contrast | all/ph.state | -1.090 [-6.404, 5.922] | -0.522 [-3.593, 3.451] | 0.370 |
| all/ph.contrast | all/ph.adaptive | -24.591 [-31.215, -18.728] | -13.752 [-17.581, -10.380] | 0.000 |
| all/ph.contrast | all/half.contrast | 0.891 [-5.758, 7.121] | 1.017 [-2.793, 4.609] | 0.505 |
| all/ph.state | all/ph.adaptive | -23.502 [-25.437, -21.099] | -13.230 [-14.197, -11.926] | 0.000 |
| all/ph.state | all/half.state | 1.712 [-1.081, 4.581] | 1.393 [-0.173, 3.028] | 0.568 |
| all/ph.state | all/linear.state | 0.014 [0.011, 0.016] | 0.008 [0.006, 0.009] | 0.953 |
| all/ph.contrast | all/linear.contrast | 0.009 [0.008, 0.011] | 0.005 [0.004, 0.006] | 0.891 |
| blackout/half.contrast | blackout/half.state | -0.340 [-0.680, -0.045] | -0.185 [-0.365, -0.026] | 0.281 |
| blackout/half.direct | blackout/half.state | -0.243 [-0.727, 0.022] | -0.126 [-0.374, 0.009] | 0.516 |
| blackout/half.direct | blackout/half.contrast | 0.097 [-0.118, 0.277] | 0.059 [-0.058, 0.156] | 0.708 |
| blackout/half.adaptive_ph | blackout/half.adaptive_linear | -0.075 [-0.080, -0.070] | -0.044 [-0.047, -0.040] | 0.000 |
| blackout/half.state | blackout/half.adaptive_linear | -2.580 [-2.811, -2.370] | -1.480 [-1.621, -1.347] | 0.000 |
| blackout/half.state | blackout/half.adaptive_ph | -2.505 [-2.735, -2.297] | -1.436 [-1.576, -1.305] | 0.000 |
| blackout/half.contrast | blackout/half.adaptive_linear | -2.919 [-3.299, -2.632] | -1.665 [-1.876, -1.498] | 0.000 |
| blackout/half.contrast | blackout/half.adaptive_ph | -2.844 [-3.224, -2.557] | -1.621 [-1.832, -1.455] | 0.000 |
| blackout/half.direct | blackout/half.adaptive_linear | -2.823 [-3.333, -2.507] | -1.606 [-1.877, -1.423] | 0.005 |
| blackout/half.direct | blackout/half.adaptive_ph | -2.748 [-3.260, -2.434] | -1.562 [-1.834, -1.381] | 0.010 |
| blackout/half.state | all/half.state | -0.370 [-0.562, -0.214] | -0.210 [-0.315, -0.125] | 0.125 |
| blackout/half.contrast | all/half.contrast | -0.441 [-0.711, -0.250] | -0.249 [-0.394, -0.147] | 0.078 |
| blackout/half.direct | all/half.direct | -0.485 [-0.834, -0.240] | -0.271 [-0.454, -0.140] | 0.339 |
| blackout/half.adaptive_linear | all/half.adaptive_linear | -0.056 [-0.142, 0.025] | -0.035 [-0.082, 0.010] | 0.375 |
| blackout/half.adaptive_ph | all/half.adaptive_ph | -0.062 [-0.148, 0.018] | -0.038 [-0.085, 0.007] | 0.359 |

## kuramoto_sivashinsky

| Layout / controller.observer | H20 gain % [95% CI] | H100 gain % [95% CI] | H100 cost | CVaR10 % | Negative or invalid % | Failures | Native gain % |
|---|---:|---:|---:|---:|---:|---:|---:|
| all/dmdc16.adaptive | 12.653 [12.302, 13.007] | -5.669 [-6.941, -4.394] | 159.128 | -15.133 | 85.9 | 0/64 | -5.660 |
| all/half.adaptive_linear | 13.625 [13.269, 13.992] | -33.352 [-36.477, -30.280] | 200.754 | -57.773 | 100.0 | 0/64 | -33.268 |
| all/half.adaptive_ph | 12.720 [12.355, 13.072] | -59.482 [-95.600, -28.936] | 239.961 | -121.443 | 100.0 | 0/192 | -58.090 |
| all/half.contrast | 13.550 [13.091, 13.946] | -1.000 [-4.416, 2.479] | 152.109 | -4.951 | 62.5 | 0/192 | -0.871 |
| all/half.direct | 13.065 [12.824, 13.290] | -0.705 [-12.366, 7.841] | 151.614 | -5.618 | 38.5 | 0/192 | -0.577 |
| all/half.state | 11.440 [10.553, 12.627] | -20.415 [-45.791, 1.453] | 181.296 | -28.984 | 77.6 | 0/192 | -20.070 |
| all/linear.adaptive | 10.053 [9.760, 10.355] | -23.501 [-28.771, -18.864] | 185.839 | -76.445 | 100.0 | 0/64 | -22.754 |
| all/linear.contrast | 9.969 [9.520, 10.357] | -3.403 [-6.318, -1.329] | 155.694 | -8.805 | 80.7 | 0/192 | -3.370 |
| all/linear.state | 8.503 [7.268, 10.587] | -12.503 [-18.245, -6.260] | 169.403 | -22.181 | 96.9 | 0/192 | -12.249 |
| all/lqr32.adaptive | 10.245 [9.952, 10.546] | -23.643 [-28.914, -18.918] | 186.057 | -75.947 | 100.0 | 0/64 | -22.817 |
| all/ph.adaptive | 14.265 [13.663, 14.961] | -52.273 [-65.272, -43.303] | 229.329 | -129.333 | 99.5 | 0/192 | -51.253 |
| all/ph.contrast | 15.370 [14.712, 16.230] | -0.166 [-1.175, 0.717] | 150.828 | -5.124 | 51.6 | 0/192 | -0.014 |
| all/ph.state | 12.481 [11.161, 14.688] | -21.095 [-39.508, -8.189] | 182.321 | -30.304 | 99.0 | 0/192 | -20.812 |
| blackout/dmdc16.adaptive | 13.025 [12.679, 13.362] | -5.129 [-6.449, -3.876] | 158.264 | -15.537 | 82.8 | 0/64 | -5.106 |
| blackout/half.adaptive_linear | 13.820 [13.461, 14.179] | -37.006 [-39.513, -34.522] | 206.330 | -54.396 | 100.0 | 0/64 | -37.397 |
| blackout/half.adaptive_ph | 12.849 [12.523, 13.184] | -49.033 [-73.270, -32.821] | 224.370 | -101.830 | 99.5 | 0/192 | -47.919 |
| blackout/half.contrast | 13.331 [13.115, 13.566] | 1.910 [-5.190, 9.380] | 147.681 | -3.628 | 41.7 | 0/192 | 1.981 |
| blackout/half.direct | 12.572 [12.337, 12.824] | 1.464 [-4.737, 5.185] | 148.338 | -4.246 | 39.6 | 0/192 | 1.504 |
| blackout/half.state | 11.770 [10.453, 13.126] | -13.382 [-20.781, -5.518] | 170.695 | -19.847 | 97.9 | 0/192 | -12.922 |
| blackout/linear.adaptive | 10.515 [10.221, 10.810] | -15.910 [-18.510, -13.524] | 174.522 | -37.830 | 98.4 | 0/64 | -15.520 |
| blackout/lqr32.adaptive | 10.686 [10.392, 10.979] | -16.161 [-19.033, -13.564] | 174.879 | -42.199 | 98.4 | 0/64 | -15.779 |
| blackout/ph.adaptive | 14.340 [13.681, 15.153] | -34.166 [-39.820, -28.617] | 201.971 | -93.162 | 100.0 | 0/192 | -33.347 |
| unobserved/linear.prior_only | 10.830 [10.563, 11.107] | -194.414 [-195.336, -193.509] | 443.286 | -201.646 | 100.0 | 0/64 | -187.269 |
| unobserved/ph.prior_only | 13.622 [12.919, 14.524] | -102.003 [-148.971, -72.652] | 304.134 | -106.260 | 100.0 | 0/192 | -100.655 |
| zero | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 150.590 | 0.000 | 0.0 | 0/64 | 0.000 |

### Paired H100 observer and planner effects

| Method | Reference | Gain difference in pp [95% CI] | Cost saved [95% CI] | Win fraction |
|---|---|---:|---:|---:|
| all/half.contrast | all/half.state | 19.416 [1.293, 41.181] | 29.186 [1.906, 61.957] | 0.880 |
| all/half.direct | all/half.state | 19.710 [-13.954, 48.208] | 29.682 [-20.975, 72.578] | 0.672 |
| all/half.direct | all/half.contrast | 0.294 [-14.921, 9.166] | 0.495 [-22.425, 13.863] | 0.651 |
| all/half.adaptive_ph | all/half.adaptive_linear | -26.130 [-62.228, 4.056] | -39.206 [-93.294, 6.100] | 0.365 |
| all/half.state | all/half.adaptive_linear | 12.937 [-11.980, 34.297] | 19.459 [-18.030, 51.618] | 0.714 |
| all/half.state | all/half.adaptive_ph | 39.067 [4.266, 97.184] | 58.665 [6.374, 146.020] | 0.786 |
| all/half.contrast | all/half.adaptive_linear | 32.352 [27.733, 36.990] | 48.645 [41.697, 55.602] | 1.000 |
| all/half.contrast | all/half.adaptive_ph | 58.483 [27.828, 98.124] | 87.851 [41.815, 147.333] | 0.995 |
| all/half.direct | all/half.adaptive_linear | 32.647 [21.617, 41.616] | 49.140 [32.519, 62.624] | 0.990 |
| all/half.direct | all/half.adaptive_ph | 58.777 [36.995, 84.601] | 88.347 [55.694, 127.056] | 0.995 |
| all/linear.contrast | all/linear.state | 9.099 [3.955, 16.419] | 13.709 [5.945, 24.725] | 0.844 |
| all/linear.contrast | all/linear.adaptive | 20.098 [14.883, 25.837] | 30.145 [22.361, 38.685] | 0.979 |
| all/linear.contrast | all/half.contrast | -2.404 [-5.596, 2.597] | -3.585 [-8.387, 3.949] | 0.307 |
| all/linear.state | all/linear.adaptive | 10.999 [3.464, 18.862] | 16.436 [5.144, 28.207] | 0.661 |
| all/linear.state | all/half.state | 7.913 [-7.294, 27.363] | 11.893 [-10.980, 41.185] | 0.599 |
| all/ph.contrast | all/ph.state | 20.928 [8.457, 38.377] | 31.493 [12.723, 57.730] | 0.990 |
| all/ph.contrast | all/ph.adaptive | 52.106 [43.200, 65.320] | 78.502 [65.024, 98.441] | 0.995 |
| all/ph.contrast | all/half.contrast | 0.833 [-2.196, 3.443] | 1.282 [-3.279, 5.211] | 0.557 |
| all/ph.state | all/ph.adaptive | 31.178 [10.650, 53.983] | 47.009 [16.096, 81.343] | 0.818 |
| all/ph.state | all/half.state | -0.679 [-9.297, 5.896] | -1.025 [-13.993, 8.887] | 0.453 |
| all/ph.state | all/linear.state | -8.592 [-21.080, -1.311] | -12.918 [-31.725, -1.959] | 0.245 |
| all/ph.contrast | all/linear.contrast | 3.237 [0.582, 6.658] | 4.866 [0.853, 10.024] | 0.760 |
| blackout/half.contrast | blackout/half.state | 15.292 [14.425, 16.259] | 23.014 [21.720, 24.438] | 1.000 |
| blackout/half.direct | blackout/half.state | 14.846 [0.601, 25.203] | 22.357 [0.924, 37.984] | 0.859 |
| blackout/half.direct | blackout/half.contrast | -0.446 [-14.322, 9.521] | -0.657 [-21.566, 14.414] | 0.578 |
| blackout/half.adaptive_ph | blackout/half.adaptive_linear | -12.027 [-36.292, 4.799] | -18.040 [-54.577, 7.298] | 0.417 |
| blackout/half.state | blackout/half.adaptive_linear | 23.625 [15.984, 31.397] | 35.635 [24.104, 47.342] | 0.958 |
| blackout/half.state | blackout/half.adaptive_ph | 35.652 [13.699, 67.861] | 53.675 [20.641, 102.066] | 0.885 |
| blackout/half.contrast | blackout/half.adaptive_linear | 38.916 [31.633, 46.263] | 58.649 [47.646, 69.726] | 0.995 |
| blackout/half.contrast | blackout/half.adaptive_ph | 50.943 [29.189, 82.739] | 76.690 [43.933, 124.452] | 0.984 |
| blackout/half.direct | blackout/half.adaptive_linear | 38.470 [32.393, 43.508] | 57.992 [48.856, 65.622] | 1.000 |
| blackout/half.direct | blackout/half.adaptive_ph | 50.497 [37.464, 69.208] | 76.032 [56.439, 104.371] | 0.995 |
| blackout/half.state | all/half.state | 7.034 [-6.664, 24.728] | 10.600 [-10.015, 37.233] | 0.609 |
| blackout/half.contrast | all/half.contrast | 2.910 [-0.629, 6.659] | 4.428 [-0.916, 10.096] | 0.677 |
| blackout/half.direct | all/half.direct | 2.169 [-2.912, 7.392] | 3.276 [-4.406, 11.143] | 0.630 |
| blackout/half.adaptive_linear | all/half.adaptive_linear | -3.654 [-7.620, 0.344] | -5.576 [-11.567, 0.455] | 0.344 |
| blackout/half.adaptive_ph | all/half.adaptive_ph | 10.449 [-7.163, 27.759] | 15.590 [-10.736, 41.423] | 0.552 |

A positive difference favors the first method. Direct observers have no field estimate. Their latent failure rate is unavailable, and their reported failures combine physical events and invalid gains. All original-control, prior-only and zero contrasts are in [statistics.json](statistics.json).
