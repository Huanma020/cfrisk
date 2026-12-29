## CWM predictor, readout coordinates (twin frame through the readout) (n = 240)

**Unseen tasks (five folds inside the image population)**

| rule | median R2 | TwinPrior above | TwinPrior minus this [95% CI] |
|---|---|---|---|
| model prediction (0,1) | -0.001 | 240/240 | +0.619 [+0.548, +0.677] |
| residual reuse (1,1) | 0.505 | 240/240 | +0.089 [+0.074, +0.099] |
| (1,0) | 0.403 | 227/240 | +0.127 [+0.098, +0.150] |
| (1,0.25) | 0.482 | 227/240 | +0.060 [+0.045, +0.082] |
| (1,0.5) | 0.513 | 228/240 | +0.053 [+0.042, +0.065] |
| (1,beta(x)) beta only | 0.561 | 207/240 | +0.027 [+0.019, +0.033] |
| (alpha(x),1) alpha only | 0.568 | 181/240 | +0.008 [+0.005, +0.016] |
| two source constants | 0.556 | 214/240 | +0.018 [+0.013, +0.022] |
| TwinPrior | 0.602 | 0/240 |  |
| alpha=1, best beta (target twins) | 0.560 | 204/240 | +0.036 [+0.026, +0.041] |
| best constants (target twins) | 0.609 | 25/240 | -0.009 [-0.011, -0.007] |
| ART (selected) | 0.464 | 240/240 | +0.111 [+0.099, +0.128] |
| ART (best of its three per system) | 0.507 | 240/240 | +0.087 [+0.073, +0.096] |

ART above residual reuse on 33/240.

control alpha = 0 (beta learned): 0.112, TwinPrior above on 240/240.
target twins (held-out queries): prior alone 0.599; k=10: twins 0.563, prior+twins 0.579 (above twins on 232/240); k=30: twins 0.592, prior+twins 0.592 (above twins on 221/240); k=100: twins 0.604, prior+twins 0.604 (above twins on 203/240)

**Transfer: all models fitted on the 240 MLP state systems of the main text**

| rule | median R2 | TwinPrior above | TwinPrior minus this [95% CI] |
|---|---|---|---|
| model prediction (0,1) | -0.001 | 240/240 | +0.564 [+0.519, +0.636] |
| residual reuse (1,1) | 0.505 | 230/240 | +0.064 [+0.057, +0.078] |
| (1,0) | 0.403 | 207/240 | +0.086 [+0.037, +0.112] |
| (1,0.25) | 0.482 | 189/240 | +0.023 [+0.017, +0.045] |
| (1,0.5) | 0.513 | 199/240 | +0.030 [+0.020, +0.040] |
| (1,beta(x)) beta only | 0.552 | 195/240 | +0.017 [+0.014, +0.022] |
| (alpha(x),1) alpha only | 0.564 | 190/240 | +0.013 [+0.006, +0.018] |
| two source constants | 0.479 | 156/240 | +0.026 [+0.005, +0.054] |
| TwinPrior | 0.580 | 0/240 |  |
| alpha=1, best beta (target twins) | 0.560 | 164/240 | +0.014 [+0.008, +0.019] |
| best constants (target twins) | 0.609 | 0/240 | -0.028 [-0.030, -0.024] |

control alpha = 0 (beta learned): 0.094, TwinPrior above on 240/240.
target twins (held-out queries): prior alone 0.584; k=10: twins 0.563, prior+twins 0.580 (above twins on 225/240); k=30: twins 0.592, prior+twins 0.593 (above twins on 213/240); k=100: twins 0.604, prior+twins 0.604 (above twins on 183/240)

**Leave one value out**

| held-out value | n | residual reuse | two source constants | TwinPrior | best constants | above reuse | above constants | TwinPrior minus reuse [95% CI] |
|---|---|---|---|---|---|---|---|---|
| behaviour = high | 54 | 0.597 | 0.567 | 0.626 | 0.639 | 54 | 47 | +0.040 [+0.034, +0.054] |
| behaviour = low | 74 | 0.235 | 0.439 | 0.540 | 0.568 | 73 | 65 | +0.252 [+0.163, +0.334] |
| behaviour = mixed | 54 | 0.463 | 0.546 | 0.575 | 0.587 | 54 | 46 | +0.081 [+0.053, +0.114] |
| behaviour = rand | 58 | 0.580 | 0.570 | 0.647 | 0.653 | 58 | 53 | +0.056 [+0.046, +0.078] |
| H = 1 | 77 | 0.687 | 0.729 | 0.727 | 0.754 | 66 | 38 | +0.025 [+0.022, +0.029] |
| H = 4 | 91 | 0.408 | 0.542 | 0.557 | 0.573 | 88 | 70 | +0.127 [+0.101, +0.152] |
| H = 8 | 72 | 0.425 | 0.421 | 0.507 | 0.528 | 69 | 64 | +0.092 [+0.059, +0.135] |
| disturbance = episode | 91 | 0.499 | 0.539 | 0.584 | 0.590 | 90 | 78 | +0.085 [+0.059, +0.093] |
| disturbance = none | 55 | 0.471 | 0.534 | 0.581 | 0.598 | 54 | 48 | +0.104 [+0.049, +0.163] |
| disturbance = step | 94 | 0.531 | 0.605 | 0.618 | 0.641 | 94 | 80 | +0.089 [+0.061, +0.111] |
| strength = 0.0 | 55 | 0.471 | 0.534 | 0.581 | 0.598 | 54 | 46 | +0.103 [+0.049, +0.162] |
| strength = 0.1 | 56 | 0.461 | 0.537 | 0.576 | 0.583 | 55 | 55 | +0.129 [+0.083, +0.148] |
| strength = 0.3 | 60 | 0.529 | 0.586 | 0.630 | 0.645 | 60 | 50 | +0.080 [+0.062, +0.093] |
| strength = 0.6 | 69 | 0.533 | 0.595 | 0.630 | 0.643 | 69 | 60 | +0.078 [+0.047, +0.095] |

## CWM predictor, DINOv2 feature space (n = 240)

**Unseen tasks (five folds inside the image population)**

| rule | median R2 | TwinPrior above | TwinPrior minus this [95% CI] |
|---|---|---|---|
| model prediction (0,1) | 0.002 | 240/240 | +0.432 [+0.386, +0.479] |
| residual reuse (1,1) | 0.206 | 240/240 | +0.196 [+0.186, +0.214] |
| (1,0) | 0.200 | 240/240 | +0.206 [+0.191, +0.225] |
| (1,0.25) | 0.235 | 240/240 | +0.174 [+0.165, +0.185] |
| (1,0.5) | 0.233 | 240/240 | +0.173 [+0.157, +0.182] |
| (1,beta(x)) beta only | 0.245 | 240/240 | +0.157 [+0.146, +0.169] |
| (alpha(x),1) alpha only | 0.396 | 230/240 | +0.008 [+0.006, +0.012] |
| two source constants | 0.361 | 240/240 | +0.055 [+0.050, +0.058] |
| TwinPrior | 0.413 | 0/240 |  |
| alpha=1, best beta (target twins) | 0.242 | 240/240 | +0.163 [+0.151, +0.171] |
| best constants (target twins) | 0.408 | 201/240 | +0.004 [+0.003, +0.005] |

control alpha = 0 (beta learned): 0.051, TwinPrior above on 240/240.
target twins (held-out queries): prior alone 0.414; k=10: twins 0.392, prior+twins 0.397 (above twins on 237/240); k=30: twins 0.403, prior+twins 0.403 (above twins on 227/240); k=100: twins 0.406, prior+twins 0.406 (above twins on 208/240)

**Transfer: all models fitted on the 240 MLP state systems of the main text**

| rule | median R2 | TwinPrior above | TwinPrior minus this [95% CI] |
|---|---|---|---|
| model prediction (0,1) | 0.002 | 232/240 | +0.320 [+0.277, +0.371] |
| residual reuse (1,1) | 0.206 | 239/240 | +0.092 [+0.082, +0.102] |
| (1,0) | 0.200 | 233/240 | +0.097 [+0.078, +0.113] |
| (1,0.25) | 0.235 | 232/240 | +0.067 [+0.053, +0.080] |
| (1,0.5) | 0.233 | 235/240 | +0.061 [+0.056, +0.067] |
| (1,beta(x)) beta only | 0.234 | 236/240 | +0.062 [+0.056, +0.065] |
| (alpha(x),1) alpha only | 0.287 | 168/240 | +0.004 [+0.002, +0.009] |
| two source constants | 0.257 | 193/240 | +0.046 [+0.031, +0.056] |
| TwinPrior | 0.304 | 0/240 |  |
| alpha=1, best beta (target twins) | 0.242 | 229/240 | +0.055 [+0.043, +0.060] |
| best constants (target twins) | 0.408 | 0/240 | -0.094 [-0.101, -0.085] |

control alpha = 0 (beta learned): 0.044, TwinPrior above on 228/240.
target twins (held-out queries): prior alone 0.302; k=10: twins 0.392, prior+twins 0.396 (above twins on 107/240); k=30: twins 0.403, prior+twins 0.402 (above twins on 97/240); k=100: twins 0.406, prior+twins 0.406 (above twins on 109/240)

**Leave one value out**

| held-out value | n | residual reuse | two source constants | TwinPrior | best constants | above reuse | above constants | TwinPrior minus reuse [95% CI] |
|---|---|---|---|---|---|---|---|---|
| behaviour = high | 54 | 0.198 | 0.339 | 0.401 | 0.393 | 54 | 54 | +0.188 [+0.154, +0.217] |
| behaviour = low | 74 | 0.158 | 0.306 | 0.419 | 0.430 | 74 | 73 | +0.210 [+0.182, +0.288] |
| behaviour = mixed | 54 | 0.210 | 0.357 | 0.409 | 0.400 | 54 | 54 | +0.195 [+0.180, +0.215] |
| behaviour = rand | 58 | 0.237 | 0.379 | 0.424 | 0.416 | 58 | 58 | +0.182 [+0.143, +0.223] |
| H = 1 | 77 | 0.638 | 0.633 | 0.695 | 0.698 | 77 | 77 | +0.052 [+0.045, +0.055] |
| H = 4 | 91 | 0.184 | 0.342 | 0.398 | 0.397 | 91 | 91 | +0.210 [+0.196, +0.224] |
| H = 8 | 72 | 0.100 | 0.232 | 0.354 | 0.356 | 72 | 72 | +0.253 [+0.238, +0.265] |
| disturbance = episode | 91 | 0.209 | 0.361 | 0.422 | 0.415 | 91 | 91 | +0.195 [+0.171, +0.213] |
| disturbance = none | 55 | 0.141 | 0.310 | 0.401 | 0.390 | 55 | 55 | +0.210 [+0.168, +0.257] |
| disturbance = step | 94 | 0.244 | 0.393 | 0.440 | 0.433 | 94 | 94 | +0.192 [+0.173, +0.222] |
| strength = 0.0 | 55 | 0.141 | 0.309 | 0.399 | 0.390 | 55 | 55 | +0.213 [+0.167, +0.251] |
| strength = 0.1 | 56 | 0.167 | 0.313 | 0.391 | 0.381 | 56 | 56 | +0.223 [+0.190, +0.244] |
| strength = 0.3 | 60 | 0.232 | 0.379 | 0.423 | 0.418 | 60 | 60 | +0.197 [+0.183, +0.216] |
| strength = 0.6 | 69 | 0.281 | 0.408 | 0.456 | 0.452 | 69 | 69 | +0.171 [+0.141, +0.194] |

## CWM predictor, readout coordinates, simulator-state target (n = 240)

**Unseen tasks (five folds inside the image population)**

| rule | median R2 | TwinPrior above | TwinPrior minus this [95% CI] |
|---|---|---|---|
| model prediction (0,1) | -0.004 | 238/240 | +0.150 [+0.122, +0.174] |
| residual reuse (1,1) | 0.056 | 220/240 | +0.042 [+0.037, +0.054] |
| (1,0) | 0.080 | 220/240 | +0.047 [+0.040, +0.061] |
| (1,0.25) | 0.102 | 218/240 | +0.036 [+0.030, +0.041] |
| (1,0.5) | 0.102 | 216/240 | +0.033 [+0.030, +0.037] |
| (1,beta(x)) beta only | 0.119 | 190/240 | +0.018 [+0.011, +0.023] |
| (alpha(x),1) alpha only | 0.109 | 197/240 | +0.007 [+0.004, +0.011] |
| two source constants | 0.142 | 143/240 | +0.003 [+0.000, +0.005] |
| TwinPrior | 0.143 | 0/240 |  |
| alpha=1, best beta (target twins) | 0.111 | 185/240 | +0.017 [+0.011, +0.025] |
| best constants (target twins) | 0.160 | 18/240 | -0.009 [-0.012, -0.006] |

control alpha = 0 (beta learned): 0.024, TwinPrior above on 232/240.
target twins (held-out queries): prior alone 0.140; k=10: twins 0.096, prior+twins 0.113 (above twins on 223/240); k=30: twins 0.127, prior+twins 0.131 (above twins on 212/240); k=100: twins 0.145, prior+twins 0.146 (above twins on 201/240)

**Transfer: all models fitted on the 240 MLP state systems of the main text**

| rule | median R2 | TwinPrior above | TwinPrior minus this [95% CI] |
|---|---|---|---|
| model prediction (0,1) | -0.004 | 233/240 | +0.141 [+0.107, +0.177] |
| residual reuse (1,1) | 0.056 | 229/240 | +0.026 [+0.022, +0.035] |
| (1,0) | 0.080 | 205/240 | +0.018 [+0.012, +0.032] |
| (1,0.25) | 0.102 | 195/240 | +0.013 [+0.010, +0.018] |
| (1,0.5) | 0.102 | 202/240 | +0.013 [+0.011, +0.018] |
| (1,beta(x)) beta only | 0.096 | 194/240 | +0.008 [+0.006, +0.010] |
| (alpha(x),1) alpha only | 0.090 | 203/240 | +0.007 [+0.004, +0.010] |
| two source constants | 0.107 | 145/240 | +0.004 [+0.001, +0.011] |
| TwinPrior | 0.115 | 0/240 |  |
| alpha=1, best beta (target twins) | 0.111 | 152/240 | +0.005 [+0.002, +0.009] |
| best constants (target twins) | 0.160 | 0/240 | -0.025 [-0.030, -0.020] |

control alpha = 0 (beta learned): 0.017, TwinPrior above on 217/240.
target twins (held-out queries): prior alone 0.111; k=10: twins 0.096, prior+twins 0.110 (above twins on 212/240); k=30: twins 0.127, prior+twins 0.133 (above twins on 197/240); k=100: twins 0.145, prior+twins 0.146 (above twins on 171/240)

**Leave one value out**

| held-out value | n | residual reuse | two source constants | TwinPrior | best constants | above reuse | above constants | TwinPrior minus reuse [95% CI] |
|---|---|---|---|---|---|---|---|---|
| behaviour = high | 54 | 0.111 | 0.148 | 0.150 | 0.159 | 51 | 33 | +0.034 [+0.015, +0.052] |
| behaviour = low | 74 | -0.015 | 0.068 | 0.107 | 0.130 | 73 | 58 | +0.133 [+0.082, +0.193] |
| behaviour = mixed | 54 | 0.083 | 0.148 | 0.139 | 0.160 | 48 | 30 | +0.044 [+0.034, +0.059] |
| behaviour = rand | 58 | 0.153 | 0.174 | 0.174 | 0.186 | 52 | 35 | +0.026 [+0.018, +0.038] |
| H = 1 | 77 | 0.033 | 0.095 | 0.079 | 0.106 | 64 | 18 | +0.032 [+0.020, +0.039] |
| H = 4 | 91 | 0.054 | 0.155 | 0.155 | 0.170 | 86 | 52 | +0.059 [+0.032, +0.076] |
| H = 8 | 72 | 0.155 | 0.205 | 0.209 | 0.238 | 63 | 47 | +0.032 [+0.017, +0.045] |
| disturbance = episode | 91 | 0.043 | 0.104 | 0.097 | 0.113 | 84 | 61 | +0.037 [+0.024, +0.044] |
| disturbance = none | 55 | 0.059 | 0.144 | 0.142 | 0.158 | 51 | 36 | +0.041 [+0.032, +0.069] |
| disturbance = step | 94 | 0.099 | 0.174 | 0.178 | 0.201 | 92 | 53 | +0.057 [+0.044, +0.077] |
| strength = 0.0 | 55 | 0.059 | 0.144 | 0.144 | 0.158 | 50 | 34 | +0.040 [+0.027, +0.058] |
| strength = 0.1 | 56 | 0.030 | 0.118 | 0.123 | 0.137 | 52 | 34 | +0.047 [+0.033, +0.071] |
| strength = 0.3 | 60 | 0.112 | 0.177 | 0.195 | 0.206 | 57 | 35 | +0.047 [+0.029, +0.064] |
| strength = 0.6 | 69 | 0.049 | 0.111 | 0.105 | 0.123 | 67 | 38 | +0.041 [+0.031, +0.053] |

## MLP ensemble on simulator state, same episodes and queries (n = 240)

**Unseen tasks (five folds inside the image population)**

| rule | median R2 | TwinPrior above | TwinPrior minus this [95% CI] |
|---|---|---|---|
| model prediction (0,1) | 0.057 | 232/240 | +0.686 [+0.562, +0.838] |
| residual reuse (1,1) | 0.586 | 225/240 | +0.178 [+0.144, +0.213] |
| (1,0) | 0.507 | 196/240 | +0.140 [+0.056, +0.189] |
| (1,0.25) | 0.610 | 169/240 | +0.062 [+0.028, +0.087] |
| (1,0.5) | 0.689 | 209/240 | +0.038 [+0.031, +0.054] |
| (1,beta(x)) beta only | 0.779 | 108/240 | -0.002 [-0.004, +0.000] |
| (alpha(x),1) alpha only | 0.649 | 214/240 | +0.106 [+0.090, +0.133] |
| two source constants | 0.532 | 188/240 | +0.120 [+0.052, +0.171] |
| TwinPrior | 0.779 | 0/240 |  |
| alpha=1, best beta (target twins) | 0.790 | 84/240 | -0.006 [-0.011, -0.003] |
| best constants (target twins) | 0.801 | 40/240 | -0.012 [-0.016, -0.009] |
| ART (selected) | 0.526 | 228/240 | +0.205 [+0.170, +0.251] |
| ART (best of its three per system) | 0.586 | 225/240 | +0.178 [+0.143, +0.213] |

ART above residual reuse on 35/240.

control alpha = 0 (beta learned): 0.294, TwinPrior above on 234/240.
target twins (held-out queries): prior alone 0.775; k=10: twins 0.779, prior+twins 0.784 (above twins on 176/240); k=30: twins 0.794, prior+twins 0.792 (above twins on 165/240); k=100: twins 0.796, prior+twins 0.796 (above twins on 156/240)

**Transfer: all models fitted on the 240 MLP state systems of the main text**

| rule | median R2 | TwinPrior above | TwinPrior minus this [95% CI] |
|---|---|---|---|
| model prediction (0,1) | 0.057 | 237/240 | +0.682 [+0.600, +0.842] |
| residual reuse (1,1) | 0.586 | 233/240 | +0.190 [+0.156, +0.220] |
| (1,0) | 0.507 | 199/240 | +0.131 [+0.086, +0.200] |
| (1,0.25) | 0.610 | 177/240 | +0.070 [+0.046, +0.096] |
| (1,0.5) | 0.689 | 223/240 | +0.047 [+0.037, +0.067] |
| (1,beta(x)) beta only | 0.795 | 94/240 | -0.003 [-0.007, -0.001] |
| (alpha(x),1) alpha only | 0.651 | 228/240 | +0.119 [+0.093, +0.143] |
| two source constants | 0.569 | 177/240 | +0.089 [+0.046, +0.125] |
| TwinPrior | 0.793 | 0/240 |  |
| alpha=1, best beta (target twins) | 0.790 | 110/240 | -0.003 [-0.007, +0.002] |
| best constants (target twins) | 0.801 | 51/240 | -0.008 [-0.010, -0.006] |

control alpha = 0 (beta learned): 0.303, TwinPrior above on 234/240.
target twins (held-out queries): prior alone 0.791; k=10: twins 0.779, prior+twins 0.787 (above twins on 185/240); k=30: twins 0.794, prior+twins 0.792 (above twins on 180/240); k=100: twins 0.796, prior+twins 0.797 (above twins on 166/240)

**Leave one value out**

| held-out value | n | residual reuse | two source constants | TwinPrior | best constants | above reuse | above constants | TwinPrior minus reuse [95% CI] |
|---|---|---|---|---|---|---|---|---|
| behaviour = high | 54 | 0.662 | 0.527 | 0.798 | 0.812 | 47 | 51 | +0.117 [+0.052, +0.163] |
| behaviour = low | 74 | -0.331 | 0.209 | 0.337 | 0.598 | 71 | 51 | +0.828 [+0.458, +1.464] |
| behaviour = mixed | 54 | 0.548 | 0.501 | 0.723 | 0.776 | 48 | 48 | +0.150 [+0.116, +0.188] |
| behaviour = rand | 58 | 0.714 | 0.643 | 0.843 | 0.870 | 55 | 50 | +0.100 [+0.087, +0.143] |
| H = 1 | 77 | 0.605 | 0.907 | 0.787 | 0.929 | 69 | 18 | +0.213 [+0.156, +0.361] |
| H = 4 | 91 | 0.533 | 0.462 | 0.699 | 0.751 | 83 | 77 | +0.166 [+0.122, +0.204] |
| H = 8 | 72 | 0.613 | 0.227 | 0.655 | 0.696 | 50 | 70 | +0.039 [+0.012, +0.063] |
| disturbance = episode | 91 | 0.589 | 0.466 | 0.739 | 0.789 | 84 | 66 | +0.149 [+0.097, +0.209] |
| disturbance = none | 55 | 0.636 | 0.463 | 0.780 | 0.790 | 50 | 49 | +0.171 [+0.104, +0.234] |
| disturbance = step | 94 | 0.560 | 0.663 | 0.777 | 0.815 | 89 | 63 | +0.182 [+0.132, +0.218] |
| strength = 0.0 | 55 | 0.636 | 0.462 | 0.780 | 0.790 | 50 | 49 | +0.173 [+0.106, +0.228] |
| strength = 0.1 | 56 | 0.643 | 0.372 | 0.778 | 0.814 | 51 | 49 | +0.105 [+0.063, +0.169] |
| strength = 0.3 | 60 | 0.578 | 0.494 | 0.774 | 0.810 | 56 | 44 | +0.221 [+0.134, +0.299] |
| strength = 0.6 | 69 | 0.540 | 0.631 | 0.756 | 0.781 | 65 | 45 | +0.218 [+0.146, +0.359] |
