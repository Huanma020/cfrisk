## CWM predictor, readout coordinates (twin frame through the readout) (n = 340)

**Unseen tasks (five folds inside the image population)**

| rule | median R2 | TwinPrior above | TwinPrior minus this [95% CI] |
|---|---|---|---|
| model prediction (0,1) | 0.044 | 330/340 | +0.460 [+0.421, +0.507] |
| residual reuse (1,1) | 0.507 | 325/340 | +0.083 [+0.061, +0.097] |
| (1,0) | 0.291 | 324/340 | +0.182 [+0.160, +0.214] |
| (1,0.25) | 0.385 | 315/340 | +0.109 [+0.089, +0.125] |
| (1,0.5) | 0.486 | 322/340 | +0.072 [+0.059, +0.088] |
| (1,beta(x)) beta only | 0.551 | 305/340 | +0.029 [+0.022, +0.035] |
| (alpha(x),1) alpha only | 0.571 | 238/340 | +0.005 [+0.003, +0.007] |
| two source constants | 0.553 | 302/340 | +0.029 [+0.022, +0.033] |
| TwinPrior | 0.594 | 0/340 |  |
| alpha=1, best beta (target twins) | 0.550 | 275/340 | +0.034 [+0.026, +0.043] |
| best constants (target twins) | 0.607 | 39/340 | -0.009 [-0.012, -0.007] |

control alpha = 0 (beta learned): 0.162, TwinPrior above on 337/340.
target twins (held-out queries): prior alone 0.592; k=10: twins 0.563, prior+twins 0.577 (above twins on 326/340); k=30: twins 0.585, prior+twins 0.587 (above twins on 309/340); k=100: twins 0.602, prior+twins 0.602 (above twins on 280/340)

**Transfer: all models fitted on the 240 MLP state systems of the main text**

| rule | median R2 | TwinPrior above | TwinPrior minus this [95% CI] |
|---|---|---|---|
| model prediction (0,1) | 0.044 | 319/340 | +0.419 [+0.377, +0.482] |
| residual reuse (1,1) | 0.507 | 305/340 | +0.057 [+0.042, +0.064] |
| (1,0) | 0.291 | 304/340 | +0.144 [+0.114, +0.177] |
| (1,0.25) | 0.385 | 283/340 | +0.078 [+0.052, +0.103] |
| (1,0.5) | 0.486 | 290/340 | +0.048 [+0.039, +0.061] |
| (1,beta(x)) beta only | 0.536 | 285/340 | +0.019 [+0.015, +0.025] |
| (alpha(x),1) alpha only | 0.564 | 226/340 | +0.006 [+0.003, +0.010] |
| two source constants | 0.365 | 251/340 | +0.078 [+0.054, +0.105] |
| TwinPrior | 0.567 | 0/340 |  |
| alpha=1, best beta (target twins) | 0.550 | 228/340 | +0.014 [+0.008, +0.019] |
| best constants (target twins) | 0.607 | 1/340 | -0.033 [-0.042, -0.029] |

control alpha = 0 (beta learned): 0.145, TwinPrior above on 335/340.
target twins (held-out queries): prior alone 0.564; k=10: twins 0.563, prior+twins 0.578 (above twins on 308/340); k=30: twins 0.585, prior+twins 0.588 (above twins on 288/340); k=100: twins 0.602, prior+twins 0.602 (above twins on 251/340)

**Leave one value out**

| held-out value | n | residual reuse | two source constants | TwinPrior | best constants | above reuse | above constants | TwinPrior minus reuse [95% CI] |
|---|---|---|---|---|---|---|---|---|
| behaviour = high | 75 | 0.542 | 0.554 | 0.603 | 0.613 | 74 | 62 | +0.046 [+0.036, +0.067] |
| behaviour = low | 97 | 0.304 | 0.379 | 0.452 | 0.554 | 85 | 75 | +0.169 [+0.107, +0.238] |
| behaviour = mixed | 78 | 0.522 | 0.561 | 0.574 | 0.608 | 62 | 59 | +0.042 [+0.036, +0.068] |
| behaviour = rand | 90 | 0.571 | 0.559 | 0.627 | 0.652 | 86 | 87 | +0.061 [+0.047, +0.086] |
| H = 1 | 77 | 0.687 | 0.723 | 0.715 | 0.754 | 56 | 30 | +0.018 [+0.009, +0.024] |
| H = 16 | 50 | 0.510 | 0.477 | 0.555 | 0.581 | 40 | 44 | +0.068 [+0.031, +0.104] |
| H = 32 | 50 | 0.519 | 0.475 | 0.582 | 0.613 | 40 | 40 | +0.049 [+0.035, +0.067] |
| H = 4 | 91 | 0.408 | 0.527 | 0.549 | 0.573 | 89 | 69 | +0.131 [+0.101, +0.150] |
| H = 8 | 72 | 0.425 | 0.485 | 0.515 | 0.528 | 72 | 63 | +0.099 [+0.075, +0.144] |
| disturbance = episode | 129 | 0.495 | 0.534 | 0.573 | 0.580 | 124 | 114 | +0.080 [+0.061, +0.094] |
| disturbance = none | 81 | 0.549 | 0.548 | 0.610 | 0.627 | 78 | 72 | +0.084 [+0.049, +0.111] |
| disturbance = step | 130 | 0.529 | 0.593 | 0.604 | 0.624 | 124 | 108 | +0.070 [+0.049, +0.099] |
| strength = 0.0 | 81 | 0.549 | 0.547 | 0.594 | 0.627 | 77 | 73 | +0.085 [+0.050, +0.115] |
| strength = 0.1 | 78 | 0.500 | 0.549 | 0.581 | 0.590 | 73 | 71 | +0.096 [+0.054, +0.141] |
| strength = 0.3 | 86 | 0.521 | 0.561 | 0.597 | 0.618 | 81 | 72 | +0.072 [+0.062, +0.095] |
| strength = 0.6 | 95 | 0.473 | 0.554 | 0.585 | 0.598 | 93 | 80 | +0.073 [+0.050, +0.093] |

## CWM predictor, DINOv2 feature space (n = 340)

**Unseen tasks (five folds inside the image population)**

| rule | median R2 | TwinPrior above | TwinPrior minus this [95% CI] |
|---|---|---|---|
| model prediction (0,1) | 0.037 | 339/340 | +0.336 [+0.303, +0.367] |
| residual reuse (1,1) | 0.168 | 340/340 | +0.219 [+0.210, +0.235] |
| (1,0) | 0.074 | 340/340 | +0.256 [+0.237, +0.275] |
| (1,0.25) | 0.131 | 339/340 | +0.204 [+0.185, +0.220] |
| (1,0.5) | 0.168 | 340/340 | +0.190 [+0.180, +0.199] |
| (1,beta(x)) beta only | 0.196 | 340/340 | +0.170 [+0.158, +0.178] |
| (alpha(x),1) alpha only | 0.383 | 318/340 | +0.008 [+0.007, +0.012] |
| two source constants | 0.322 | 339/340 | +0.062 [+0.059, +0.067] |
| TwinPrior | 0.400 | 0/340 |  |
| alpha=1, best beta (target twins) | 0.192 | 339/340 | +0.173 [+0.165, +0.184] |
| best constants (target twins) | 0.390 | 279/340 | +0.005 [+0.004, +0.005] |

control alpha = 0 (beta learned): 0.084, TwinPrior above on 339/340.
target twins (held-out queries): prior alone 0.401; k=10: twins 0.381, prior+twins 0.385 (above twins on 332/340); k=30: twins 0.386, prior+twins 0.387 (above twins on 321/340); k=100: twins 0.388, prior+twins 0.389 (above twins on 285/340)

**Transfer: all models fitted on the 240 MLP state systems of the main text**

| rule | median R2 | TwinPrior above | TwinPrior minus this [95% CI] |
|---|---|---|---|
| model prediction (0,1) | 0.037 | 265/340 | +0.207 [+0.166, +0.239] |
| residual reuse (1,1) | 0.168 | 329/340 | +0.087 [+0.081, +0.094] |
| (1,0) | 0.074 | 326/340 | +0.130 [+0.109, +0.147] |
| (1,0.25) | 0.131 | 317/340 | +0.083 [+0.072, +0.104] |
| (1,0.5) | 0.168 | 317/340 | +0.065 [+0.060, +0.076] |
| (1,beta(x)) beta only | 0.179 | 334/340 | +0.069 [+0.064, +0.075] |
| (alpha(x),1) alpha only | 0.257 | 191/340 | +0.002 [+0.000, +0.003] |
| two source constants | 0.139 | 280/340 | +0.067 [+0.052, +0.083] |
| TwinPrior | 0.257 | 0/340 |  |
| alpha=1, best beta (target twins) | 0.192 | 305/340 | +0.054 [+0.043, +0.060] |
| best constants (target twins) | 0.390 | 0/340 | -0.113 [-0.120, -0.106] |

control alpha = 0 (beta learned): 0.058, TwinPrior above on 260/340.
target twins (held-out queries): prior alone 0.261; k=10: twins 0.381, prior+twins 0.381 (above twins on 129/340); k=30: twins 0.386, prior+twins 0.386 (above twins on 131/340); k=100: twins 0.388, prior+twins 0.389 (above twins on 148/340)

**Leave one value out**

| held-out value | n | residual reuse | two source constants | TwinPrior | best constants | above reuse | above constants | TwinPrior minus reuse [95% CI] |
|---|---|---|---|---|---|---|---|---|
| behaviour = high | 75 | 0.143 | 0.308 | 0.388 | 0.381 | 75 | 75 | +0.217 [+0.183, +0.240] |
| behaviour = low | 97 | 0.117 | 0.269 | 0.361 | 0.377 | 97 | 94 | +0.232 [+0.191, +0.293] |
| behaviour = mixed | 78 | 0.191 | 0.340 | 0.390 | 0.393 | 78 | 78 | +0.190 [+0.181, +0.209] |
| behaviour = rand | 90 | 0.160 | 0.323 | 0.407 | 0.405 | 90 | 90 | +0.229 [+0.196, +0.258] |
| H = 1 | 77 | 0.638 | 0.613 | 0.696 | 0.698 | 77 | 77 | +0.051 [+0.044, +0.056] |
| H = 16 | 50 | 0.104 | 0.271 | 0.360 | 0.349 | 50 | 50 | +0.271 [+0.245, +0.293] |
| H = 32 | 50 | 0.106 | 0.275 | 0.352 | 0.360 | 50 | 50 | +0.242 [+0.226, +0.261] |
| H = 4 | 91 | 0.184 | 0.352 | 0.399 | 0.397 | 91 | 91 | +0.208 [+0.190, +0.223] |
| H = 8 | 72 | 0.100 | 0.280 | 0.360 | 0.356 | 72 | 72 | +0.256 [+0.242, +0.271] |
| disturbance = episode | 129 | 0.181 | 0.331 | 0.391 | 0.385 | 129 | 129 | +0.212 [+0.199, +0.227] |
| disturbance = none | 81 | 0.145 | 0.312 | 0.403 | 0.391 | 81 | 80 | +0.236 [+0.198, +0.259] |
| disturbance = step | 130 | 0.167 | 0.331 | 0.403 | 0.393 | 130 | 130 | +0.224 [+0.210, +0.238] |
| strength = 0.0 | 81 | 0.145 | 0.312 | 0.403 | 0.391 | 81 | 81 | +0.235 [+0.203, +0.256] |
| strength = 0.1 | 78 | 0.151 | 0.315 | 0.390 | 0.382 | 78 | 78 | +0.232 [+0.219, +0.251] |
| strength = 0.3 | 86 | 0.183 | 0.334 | 0.392 | 0.392 | 86 | 86 | +0.217 [+0.192, +0.234] |
| strength = 0.6 | 95 | 0.183 | 0.340 | 0.402 | 0.392 | 95 | 95 | +0.211 [+0.181, +0.223] |

## MLP ensemble on simulator state, same episodes and queries (n = 340)

**Unseen tasks (five folds inside the image population)**

| rule | median R2 | TwinPrior above | TwinPrior minus this [95% CI] |
|---|---|---|---|
| model prediction (0,1) | 0.193 | 315/340 | +0.391 [+0.283, +0.493] |
| residual reuse (1,1) | 0.566 | 298/340 | +0.111 [+0.092, +0.144] |
| (1,0) | 0.256 | 288/340 | +0.231 [+0.190, +0.284] |
| (1,0.25) | 0.444 | 262/340 | +0.107 [+0.085, +0.145] |
| (1,0.5) | 0.596 | 305/340 | +0.057 [+0.046, +0.083] |
| (1,beta(x)) beta only | 0.705 | 174/340 | +0.001 [-0.002, +0.002] |
| (alpha(x),1) alpha only | 0.622 | 280/340 | +0.056 [+0.033, +0.078] |
| two source constants | 0.311 | 284/340 | +0.193 [+0.156, +0.236] |
| TwinPrior | 0.714 | 0/340 |  |
| alpha=1, best beta (target twins) | 0.733 | 138/340 | -0.005 [-0.008, -0.001] |
| best constants (target twins) | 0.754 | 39/340 | -0.011 [-0.016, -0.009] |

control alpha = 0 (beta learned): 0.334, TwinPrior above on 323/340.
target twins (held-out queries): prior alone 0.716; k=10: twins 0.724, prior+twins 0.734 (above twins on 261/340); k=30: twins 0.739, prior+twins 0.739 (above twins on 246/340); k=100: twins 0.745, prior+twins 0.746 (above twins on 236/340)

**Transfer: all models fitted on the 240 MLP state systems of the main text**

| rule | median R2 | TwinPrior above | TwinPrior minus this [95% CI] |
|---|---|---|---|
| model prediction (0,1) | 0.193 | 317/340 | +0.395 [+0.294, +0.531] |
| residual reuse (1,1) | 0.566 | 308/340 | +0.106 [+0.092, +0.133] |
| (1,0) | 0.256 | 293/340 | +0.240 [+0.193, +0.307] |
| (1,0.25) | 0.444 | 268/340 | +0.121 [+0.086, +0.150] |
| (1,0.5) | 0.596 | 308/340 | +0.067 [+0.049, +0.084] |
| (1,beta(x)) beta only | 0.732 | 163/340 | -0.001 [-0.003, +0.001] |
| (alpha(x),1) alpha only | 0.620 | 274/340 | +0.062 [+0.044, +0.090] |
| two source constants | 0.367 | 269/340 | +0.151 [+0.119, +0.201] |
| TwinPrior | 0.738 | 0/340 |  |
| alpha=1, best beta (target twins) | 0.733 | 161/340 | -0.002 [-0.007, +0.001] |
| best constants (target twins) | 0.754 | 56/340 | -0.011 [-0.014, -0.009] |

control alpha = 0 (beta learned): 0.343, TwinPrior above on 321/340.
target twins (held-out queries): prior alone 0.740; k=10: twins 0.724, prior+twins 0.735 (above twins on 268/340); k=30: twins 0.739, prior+twins 0.740 (above twins on 251/340); k=100: twins 0.745, prior+twins 0.745 (above twins on 238/340)

**Leave one value out**

| held-out value | n | residual reuse | two source constants | TwinPrior | best constants | above reuse | above constants | TwinPrior minus reuse [95% CI] |
|---|---|---|---|---|---|---|---|---|
| behaviour = high | 75 | 0.627 | 0.279 | 0.736 | 0.791 | 63 | 70 | +0.062 [+0.041, +0.110] |
| behaviour = low | 97 | -0.018 | 0.185 | 0.198 | 0.471 | 74 | 48 | +0.400 [+0.235, +0.539] |
| behaviour = mixed | 78 | 0.553 | 0.322 | 0.669 | 0.731 | 54 | 71 | +0.059 [+0.026, +0.116] |
| behaviour = rand | 90 | 0.701 | 0.363 | 0.819 | 0.831 | 82 | 82 | +0.082 [+0.055, +0.102] |
| H = 1 | 77 | 0.605 | 0.886 | 0.854 | 0.929 | 76 | 28 | +0.235 [+0.173, +0.384] |
| H = 16 | 50 | 0.577 | 0.097 | 0.621 | 0.643 | 41 | 48 | +0.027 [+0.014, +0.043] |
| H = 32 | 50 | 0.426 | 0.054 | 0.473 | 0.490 | 36 | 48 | +0.023 [+0.010, +0.047] |
| H = 4 | 91 | 0.533 | 0.478 | 0.709 | 0.751 | 80 | 73 | +0.171 [+0.125, +0.206] |
| H = 8 | 72 | 0.613 | 0.252 | 0.678 | 0.696 | 62 | 68 | +0.062 [+0.049, +0.095] |
| disturbance = episode | 129 | 0.559 | 0.310 | 0.677 | 0.699 | 109 | 103 | +0.095 [+0.062, +0.142] |
| disturbance = none | 81 | 0.626 | 0.205 | 0.714 | 0.768 | 69 | 73 | +0.085 [+0.061, +0.142] |
| disturbance = step | 130 | 0.552 | 0.462 | 0.743 | 0.784 | 122 | 97 | +0.132 [+0.095, +0.183] |
| strength = 0.0 | 81 | 0.626 | 0.204 | 0.713 | 0.768 | 69 | 73 | +0.084 [+0.064, +0.149] |
| strength = 0.1 | 78 | 0.668 | 0.238 | 0.776 | 0.797 | 68 | 73 | +0.066 [+0.039, +0.107] |
| strength = 0.3 | 86 | 0.520 | 0.369 | 0.698 | 0.741 | 76 | 71 | +0.140 [+0.079, +0.201] |
| strength = 0.6 | 95 | 0.504 | 0.378 | 0.696 | 0.724 | 88 | 67 | +0.145 [+0.099, +0.227] |
