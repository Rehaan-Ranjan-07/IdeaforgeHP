### 1. AUC right vs wrong inside the refused zone, 95% bootstrap CI (* = in-sample, plane fitted on this set)

| Score | Rajasthan 182 (this pipeline) | Changsha 360 | Netherlands 874 |
|---|---|---|---|
| relgap | 0.83 [0.71, 0.93] | 0.81 [0.66, 0.93] | 0.90 [0.82, 0.95] |
| rel14 | 0.78 [0.65, 0.90] | 0.77 [0.61, 0.90] | 0.92 [0.85, 0.97] |
| fine_margin | 0.73 [0.60, 0.86] | 0.79 [0.63, 0.91] | 0.96 [0.93, 0.99] |
| neg_crop_sig | 0.78 [0.65, 0.89] | 0.59 [0.43, 0.74] | 0.90 [0.80, 0.98] |
| plane(relgap,rel14,fine_margin) | 0.84 [0.73, 0.93]* | 0.81 [0.65, 0.93] | 0.96 [0.92, 0.99] |

### 2. Fixed rules (thresholds fitted on Rajasthan only): what they release and what it is worth

Break-even precision: a release must be right about 67% of the time to pay when it wins +10, about 77% when it wins +6.

| Rule | Dataset | Right released | Wrong released | Precision [95% CI] | Score gain [95% CI] | Share of ceiling | P(gain>0) bootstrap |
|---|---|---|---|---|---|---|---|
| fine_margin > 0.146 | Rajasthan 182 (this pipeline) | 9/31 | 2/26 | 0.82 [0.56, 1.00] | +0.025 [-0.019, +0.066] | 16% | 86% |
| fine_margin > 0.146 | Changsha 360 | 9/20 | 1/28 | 0.90 [0.67, 1.00] | +0.029 [+0.001, +0.055] | 33% | 98% |
| fine_margin > 0.146 | Netherlands 874 | 15/20 | 2/73 | 0.88 [0.71, 1.00] | +0.011 [+0.001, +0.021] | 53% | 98% |
| rel14 > 0.232 | Rajasthan 182 (this pipeline) | 16/31 | 3/26 | 0.84 [0.67, 1.00] | +0.045 [-0.008, +0.097] | 29% | 95% |
| rel14 > 0.232 | Changsha 360 | 8/20 | 1/28 | 0.89 [0.62, 1.00] | +0.025 [-0.003, +0.050] | 28% | 96% |
| rel14 > 0.232 | Netherlands 874 | 11/20 | 1/73 | 0.92 [0.73, 1.00] | +0.009 [+0.001, +0.016] | 41% | 98% |
| fine_margin > 0.146 OR rel14 > 0.232 | Rajasthan 182 (this pipeline) | 22/31 | 4/26 | 0.85 [0.69, 0.97] | +0.063 [-0.002, +0.120] | 41% | 97% |
| fine_margin > 0.146 OR rel14 > 0.232 | Changsha 360 | 10/20 | 2/28 | 0.83 [0.58, 1.00] | +0.024 [-0.010, +0.055] | 28% | 92% |
| fine_margin > 0.146 OR rel14 > 0.232 | Netherlands 874 | 16/20 | 3/73 | 0.84 [0.67, 1.00] | +0.010 [-0.001, +0.020] | 47% | 96% |
| relgap > 0.115 | Rajasthan 182 (this pipeline) | 19/31 | 3/26 | 0.86 [0.70, 1.00] | +0.057 [+0.001, +0.107] | 37% | 98% |
| relgap > 0.115 | Changsha 360 | 12/20 | 2/28 | 0.86 [0.64, 1.00] | +0.036 [-0.000, +0.070] | 41% | 97% |
| relgap > 0.115 | Netherlands 874 | 14/20 | 7/73 | 0.67 [0.46, 0.87] | -0.001 [-0.016, +0.013] | -6% | 42% |

### 3. Headroom: best single threshold chosen on each dataset itself (oracle, in-sample) vs the ceiling

| Score | Dataset | Oracle threshold | Oracle gain | Ceiling |
|---|---|---|---|---|
| relgap | Rajasthan 182 (this pipeline) | 0.102 | +0.063 | +0.154 |
| relgap | Changsha 360 | 0.125 | +0.052 | +0.087 |
| relgap | Netherlands 874 | 0.187 | +0.006 | +0.021 |
| fine_margin | Rajasthan 182 (this pipeline) | 0.143 | +0.034 | +0.154 |
| fine_margin | Changsha 360 | 0.122 | +0.041 | +0.087 |
| fine_margin | Netherlands 874 | 0.160 | +0.015 | +0.021 |
| rel14 | Rajasthan 182 (this pipeline) | 0.227 | +0.048 | +0.154 |
| rel14 | Changsha 360 | 0.223 | +0.030 | +0.087 |
| rel14 | Netherlands 874 | 0.230 | +0.009 | +0.021 |
