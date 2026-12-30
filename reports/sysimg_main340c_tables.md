## CWM predictor, readout coordinates (twin frame through the readout) (n = 340)

**Unseen tasks (five folds inside the image population)**

| rule | median R2 | TwinPrior above | TwinPrior minus this [95% CI] |
|---|---|---|---|
| model prediction (0,1) | 0.044 | 334/340 | +0.460 [+0.420, +0.507] |
| residual reuse (1,1) | 0.507 | 330/340 | +0.081 [+0.064, +0.096] |
| (1,0) | 0.291 | 326/340 | +0.183 [+0.159, +0.214] |
| (1,0.25) | 0.385 | 318/340 | +0.111 [+0.090, +0.126] |
| (1,0.5) | 0.486 | 323/340 | +0.080 [+0.062, +0.092] |
| (1,beta(x)) beta only | 0.553 | 302/340 | +0.029 [+0.024, +0.035] |
| (alpha(x),1) alpha only | 0.570 | 241/340 | +0.005 [+0.003, +0.008] |
| two source constants | 0.553 | 307/340 | +0.031 [+0.025, +0.037] |
| TwinPrior | 0.596 | 0/340 |  |
| alpha=1, best beta (target twins) | 0.550 | 283/340 | +0.037 [+0.026, +0.044] |
| best constants (target twins) | 0.607 | 58/340 | -0.008 [-0.010, -0.005] |
| ART (selected) | 0.475 | 330/340 | +0.100 [+0.088, +0.115] |
| ART (best of its three per system) | 0.516 | 329/340 | +0.076 [+0.063, +0.093] |

ART above residual reuse on 61/340.

control alpha = 0 (beta learned): 0.164, TwinPrior above on 337/340.
target twins (held-out queries): prior alone 0.596; k=10: twins 0.563, prior+twins 0.578 (above twins on 331/340); k=30: twins 0.585, prior+twins 0.587 (above twins on 311/340); k=100: twins 0.602, prior+twins 0.602 (above twins on 283/340)

**Transfer: all models fitted on the 240 MLP state systems of the main text**

| rule | median R2 | TwinPrior above | TwinPrior minus this [95% CI] |
|---|---|---|---|
| model prediction (0,1) | 0.044 | 325/340 | +0.431 [+0.385, +0.473] |
| residual reuse (1,1) | 0.507 | 312/340 | +0.061 [+0.050, +0.073] |
| (1,0) | 0.291 | 304/340 | +0.147 [+0.113, +0.180] |
| (1,0.25) | 0.385 | 278/340 | +0.075 [+0.052, +0.096] |
| (1,0.5) | 0.486 | 285/340 | +0.048 [+0.037, +0.060] |
| (1,beta(x)) beta only | 0.538 | 291/340 | +0.023 [+0.019, +0.028] |
| (alpha(x),1) alpha only | 0.563 | 268/340 | +0.010 [+0.008, +0.013] |
| two source constants | 0.365 | 262/340 | +0.076 [+0.045, +0.106] |
| TwinPrior | 0.576 | 0/340 |  |
| alpha=1, best beta (target twins) | 0.550 | 225/340 | +0.018 [+0.008, +0.024] |
| best constants (target twins) | 0.607 | 0/340 | -0.031 [-0.038, -0.025] |

control alpha = 0 (beta learned): 0.145, TwinPrior above on 335/340.
target twins (held-out queries): prior alone 0.566; k=10: twins 0.563, prior+twins 0.575 (above twins on 311/340); k=30: twins 0.585, prior+twins 0.586 (above twins on 284/340); k=100: twins 0.602, prior+twins 0.602 (above twins on 251/340)

**Leave one value out**

| held-out value | n | residual reuse | two source constants | TwinPrior | best constants | above reuse | above constants | TwinPrior minus reuse [95% CI] |
|---|---|---|---|---|---|---|---|---|
| behaviour = high | 75 | 0.542 | 0.554 | 0.610 | 0.613 | 75 | 65 | +0.054 [+0.038, +0.074] |
| behaviour = low | 97 | 0.304 | 0.379 | 0.490 | 0.554 | 90 | 80 | +0.162 [+0.116, +0.228] |
| behaviour = mixed | 78 | 0.522 | 0.561 | 0.585 | 0.608 | 67 | 70 | +0.043 [+0.037, +0.087] |
| behaviour = rand | 90 | 0.571 | 0.559 | 0.627 | 0.652 | 89 | 86 | +0.055 [+0.048, +0.086] |
| H = 1 | 77 | 0.687 | 0.723 | 0.728 | 0.754 | 65 | 64 | +0.031 [+0.023, +0.034] |
| H = 16 | 50 | 0.510 | 0.477 | 0.565 | 0.581 | 45 | 47 | +0.073 [+0.042, +0.105] |
| H = 32 | 50 | 0.519 | 0.475 | 0.595 | 0.613 | 43 | 43 | +0.048 [+0.039, +0.073] |
| H = 4 | 91 | 0.408 | 0.527 | 0.560 | 0.573 | 90 | 76 | +0.134 [+0.107, +0.154] |
| H = 8 | 72 | 0.425 | 0.485 | 0.519 | 0.528 | 72 | 60 | +0.096 [+0.069, +0.143] |
| disturbance = episode | 129 | 0.495 | 0.534 | 0.573 | 0.580 | 124 | 118 | +0.086 [+0.062, +0.097] |
| disturbance = none | 81 | 0.549 | 0.548 | 0.609 | 0.627 | 79 | 76 | +0.088 [+0.052, +0.111] |
| disturbance = step | 130 | 0.529 | 0.593 | 0.608 | 0.624 | 125 | 116 | +0.073 [+0.055, +0.101] |
| strength = 0.0 | 81 | 0.549 | 0.547 | 0.613 | 0.627 | 79 | 77 | +0.086 [+0.055, +0.112] |
| strength = 0.1 | 78 | 0.500 | 0.549 | 0.581 | 0.590 | 75 | 74 | +0.096 [+0.054, +0.140] |
| strength = 0.3 | 86 | 0.521 | 0.561 | 0.604 | 0.618 | 81 | 76 | +0.077 [+0.062, +0.094] |
| strength = 0.6 | 95 | 0.473 | 0.554 | 0.583 | 0.598 | 95 | 88 | +0.074 [+0.051, +0.096] |

## CWM predictor, DINOv2 feature space (n = 340)

**Unseen tasks (five folds inside the image population)**

| rule | median R2 | TwinPrior above | TwinPrior minus this [95% CI] |
|---|---|---|---|
| model prediction (0,1) | 0.037 | 340/340 | +0.334 [+0.301, +0.366] |
| residual reuse (1,1) | 0.168 | 340/340 | +0.219 [+0.211, +0.233] |
| (1,0) | 0.074 | 339/340 | +0.255 [+0.240, +0.277] |
| (1,0.25) | 0.131 | 339/340 | +0.204 [+0.185, +0.222] |
| (1,0.5) | 0.168 | 339/340 | +0.190 [+0.180, +0.200] |
| (1,beta(x)) beta only | 0.197 | 339/340 | +0.170 [+0.161, +0.178] |
| (alpha(x),1) alpha only | 0.384 | 320/340 | +0.009 [+0.007, +0.012] |
| two source constants | 0.322 | 339/340 | +0.064 [+0.060, +0.069] |
| TwinPrior | 0.401 | 0/340 |  |
| alpha=1, best beta (target twins) | 0.192 | 339/340 | +0.174 [+0.167, +0.185] |
| best constants (target twins) | 0.390 | 290/340 | +0.005 [+0.004, +0.006] |

control alpha = 0 (beta learned): 0.082, TwinPrior above on 339/340.
target twins (held-out queries): prior alone 0.401; k=10: twins 0.381, prior+twins 0.385 (above twins on 328/340); k=30: twins 0.386, prior+twins 0.387 (above twins on 324/340); k=100: twins 0.388, prior+twins 0.389 (above twins on 287/340)

**Transfer: all models fitted on the 240 MLP state systems of the main text**

| rule | median R2 | TwinPrior above | TwinPrior minus this [95% CI] |
|---|---|---|---|
| model prediction (0,1) | 0.037 | 262/340 | +0.202 [+0.169, +0.235] |
| residual reuse (1,1) | 0.168 | 336/340 | +0.086 [+0.082, +0.091] |
| (1,0) | 0.074 | 315/340 | +0.132 [+0.109, +0.147] |
| (1,0.25) | 0.131 | 305/340 | +0.083 [+0.069, +0.101] |
| (1,0.5) | 0.168 | 317/340 | +0.059 [+0.050, +0.073] |
| (1,beta(x)) beta only | 0.175 | 336/340 | +0.071 [+0.064, +0.078] |
| (alpha(x),1) alpha only | 0.250 | 238/340 | +0.008 [+0.005, +0.009] |
| two source constants | 0.139 | 287/340 | +0.068 [+0.052, +0.082] |
| TwinPrior | 0.252 | 0/340 |  |
| alpha=1, best beta (target twins) | 0.192 | 303/340 | +0.048 [+0.038, +0.056] |
| best constants (target twins) | 0.390 | 0/340 | -0.121 [-0.129, -0.112] |

control alpha = 0 (beta learned): 0.058, TwinPrior above on 259/340.
target twins (held-out queries): prior alone 0.253; k=10: twins 0.381, prior+twins 0.381 (above twins on 126/340); k=30: twins 0.386, prior+twins 0.386 (above twins on 139/340); k=100: twins 0.388, prior+twins 0.389 (above twins on 156/340)

**Leave one value out**

| held-out value | n | residual reuse | two source constants | TwinPrior | best constants | above reuse | above constants | TwinPrior minus reuse [95% CI] |
|---|---|---|---|---|---|---|---|---|
| behaviour = high | 75 | 0.143 | 0.308 | 0.388 | 0.381 | 75 | 75 | +0.222 [+0.187, +0.241] |
| behaviour = low | 97 | 0.117 | 0.269 | 0.366 | 0.377 | 97 | 97 | +0.230 [+0.197, +0.290] |
| behaviour = mixed | 78 | 0.191 | 0.340 | 0.396 | 0.393 | 78 | 78 | +0.203 [+0.189, +0.214] |
| behaviour = rand | 90 | 0.160 | 0.323 | 0.406 | 0.405 | 90 | 90 | +0.239 [+0.207, +0.256] |
| H = 1 | 77 | 0.638 | 0.613 | 0.696 | 0.698 | 77 | 77 | +0.053 [+0.042, +0.055] |
| H = 16 | 50 | 0.104 | 0.271 | 0.360 | 0.349 | 50 | 50 | +0.272 [+0.244, +0.293] |
| H = 32 | 50 | 0.106 | 0.275 | 0.358 | 0.360 | 50 | 49 | +0.244 [+0.232, +0.261] |
| H = 4 | 91 | 0.184 | 0.352 | 0.403 | 0.397 | 91 | 91 | +0.211 [+0.191, +0.225] |
| H = 8 | 72 | 0.100 | 0.280 | 0.363 | 0.356 | 72 | 72 | +0.256 [+0.241, +0.271] |
| disturbance = episode | 129 | 0.181 | 0.331 | 0.391 | 0.385 | 129 | 129 | +0.211 [+0.198, +0.230] |
| disturbance = none | 81 | 0.145 | 0.312 | 0.404 | 0.391 | 81 | 80 | +0.235 [+0.196, +0.259] |
| disturbance = step | 130 | 0.167 | 0.331 | 0.403 | 0.393 | 130 | 130 | +0.224 [+0.208, +0.239] |
| strength = 0.0 | 81 | 0.145 | 0.312 | 0.405 | 0.391 | 81 | 81 | +0.236 [+0.200, +0.258] |
| strength = 0.1 | 78 | 0.151 | 0.315 | 0.391 | 0.382 | 78 | 78 | +0.233 [+0.218, +0.251] |
| strength = 0.3 | 86 | 0.183 | 0.334 | 0.394 | 0.392 | 86 | 86 | +0.216 [+0.194, +0.231] |
| strength = 0.6 | 95 | 0.183 | 0.340 | 0.402 | 0.392 | 95 | 95 | +0.206 [+0.182, +0.224] |

## MLP ensemble on simulator state, same episodes and queries (n = 340)

**Unseen tasks (five folds inside the image population)**

| rule | median R2 | TwinPrior above | TwinPrior minus this [95% CI] |
|---|---|---|---|
| model prediction (0,1) | 0.193 | 322/340 | +0.380 [+0.284, +0.498] |
| residual reuse (1,1) | 0.566 | 310/340 | +0.112 [+0.092, +0.140] |
| (1,0) | 0.256 | 289/340 | +0.238 [+0.189, +0.277] |
| (1,0.25) | 0.444 | 266/340 | +0.107 [+0.085, +0.138] |
| (1,0.5) | 0.596 | 305/340 | +0.056 [+0.047, +0.083] |
| (1,beta(x)) beta only | 0.706 | 181/340 | +0.001 [-0.000, +0.002] |
| (alpha(x),1) alpha only | 0.620 | 281/340 | +0.061 [+0.032, +0.087] |
| two source constants | 0.311 | 285/340 | +0.194 [+0.160, +0.233] |
| TwinPrior | 0.714 | 0/340 |  |
| alpha=1, best beta (target twins) | 0.733 | 146/340 | -0.003 [-0.006, -0.000] |
| best constants (target twins) | 0.754 | 57/340 | -0.010 [-0.014, -0.008] |
| ART (selected) | 0.522 | 314/340 | +0.131 [+0.103, +0.157] |
| ART (best of its three per system) | 0.567 | 309/340 | +0.112 [+0.089, +0.139] |

ART above residual reuse on 43/340.

control alpha = 0 (beta learned): 0.334, TwinPrior above on 317/340.
target twins (held-out queries): prior alone 0.716; k=10: twins 0.724, prior+twins 0.731 (above twins on 262/340); k=30: twins 0.739, prior+twins 0.736 (above twins on 248/340); k=100: twins 0.745, prior+twins 0.746 (above twins on 227/340)

**Transfer: all models fitted on the 240 MLP state systems of the main text**

| rule | median R2 | TwinPrior above | TwinPrior minus this [95% CI] |
|---|---|---|---|
| model prediction (0,1) | 0.193 | 312/340 | +0.398 [+0.295, +0.525] |
| residual reuse (1,1) | 0.566 | 299/340 | +0.112 [+0.095, +0.135] |
| (1,0) | 0.256 | 291/340 | +0.239 [+0.188, +0.295] |
| (1,0.25) | 0.444 | 270/340 | +0.112 [+0.082, +0.147] |
| (1,0.5) | 0.596 | 302/340 | +0.061 [+0.047, +0.082] |
| (1,beta(x)) beta only | 0.728 | 167/340 | -0.000 [-0.002, +0.001] |
| (alpha(x),1) alpha only | 0.621 | 282/340 | +0.065 [+0.046, +0.090] |
| two source constants | 0.367 | 268/340 | +0.150 [+0.116, +0.193] |
| TwinPrior | 0.729 | 0/340 |  |
| alpha=1, best beta (target twins) | 0.733 | 160/340 | -0.002 [-0.007, +0.003] |
| best constants (target twins) | 0.754 | 71/340 | -0.010 [-0.013, -0.008] |

control alpha = 0 (beta learned): 0.340, TwinPrior above on 328/340.
target twins (held-out queries): prior alone 0.731; k=10: twins 0.724, prior+twins 0.735 (above twins on 268/340); k=30: twins 0.739, prior+twins 0.740 (above twins on 253/340); k=100: twins 0.745, prior+twins 0.745 (above twins on 230/340)

**Leave one value out**

| held-out value | n | residual reuse | two source constants | TwinPrior | best constants | above reuse | above constants | TwinPrior minus reuse [95% CI] |
|---|---|---|---|---|---|---|---|---|
| behaviour = high | 75 | 0.627 | 0.279 | 0.761 | 0.791 | 67 | 72 | +0.074 [+0.052, +0.117] |
| behaviour = low | 97 | -0.018 | 0.185 | 0.226 | 0.471 | 76 | 62 | +0.397 [+0.207, +0.610] |
| behaviour = mixed | 78 | 0.553 | 0.322 | 0.682 | 0.731 | 59 | 73 | +0.081 [+0.040, +0.135] |
| behaviour = rand | 90 | 0.701 | 0.363 | 0.809 | 0.831 | 82 | 82 | +0.080 [+0.051, +0.097] |
| H = 1 | 77 | 0.605 | 0.886 | 0.872 | 0.929 | 75 | 27 | +0.236 [+0.181, +0.365] |
| H = 16 | 50 | 0.577 | 0.097 | 0.616 | 0.643 | 44 | 47 | +0.029 [+0.020, +0.046] |
| H = 32 | 50 | 0.426 | 0.054 | 0.477 | 0.490 | 33 | 46 | +0.020 [+0.004, +0.040] |
| H = 4 | 91 | 0.533 | 0.478 | 0.713 | 0.751 | 82 | 80 | +0.167 [+0.130, +0.219] |
| H = 8 | 72 | 0.613 | 0.252 | 0.680 | 0.696 | 67 | 67 | +0.065 [+0.047, +0.091] |
| disturbance = episode | 129 | 0.559 | 0.310 | 0.674 | 0.699 | 116 | 101 | +0.097 [+0.068, +0.145] |
| disturbance = none | 81 | 0.626 | 0.205 | 0.713 | 0.768 | 69 | 71 | +0.082 [+0.053, +0.152] |
| disturbance = step | 130 | 0.552 | 0.462 | 0.747 | 0.784 | 118 | 96 | +0.140 [+0.103, +0.183] |
| strength = 0.0 | 81 | 0.626 | 0.204 | 0.714 | 0.768 | 71 | 71 | +0.082 [+0.055, +0.144] |
| strength = 0.1 | 78 | 0.668 | 0.238 | 0.774 | 0.797 | 71 | 72 | +0.081 [+0.045, +0.118] |
| strength = 0.3 | 86 | 0.520 | 0.369 | 0.691 | 0.741 | 77 | 71 | +0.140 [+0.090, +0.205] |
| strength = 0.6 | 95 | 0.504 | 0.378 | 0.701 | 0.724 | 90 | 67 | +0.157 [+0.109, +0.225] |
