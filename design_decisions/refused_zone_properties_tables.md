### 1. The refused zone (relgap <= 0.227)

| Dataset | Frames | Refused | right (<=2s) | between (2-8s) | wrong (>8s) |
|---|---|---|---|---|---|
| Rajasthan 182 (this pipeline) | 182 | 59 | 31 | 2 | 26 |
| Changsha 360 | 240 | 62 | 20 | 14 | 28 |
| Netherlands 874 | 874 | 95 | 20 | 2 | 73 |
| Rajasthan 182 (base CFOG, 16 cand.) | 182 | 53 | 24 | 1 | 28 |

### 2. Medians inside the zone

| Dataset | outcome | n | relgap | rel14 | fine_margin | crop_sig |
|---|---|---|---|---|---|---|
| Rajasthan 182 (this pipeline) | right | 31 | 0.144 | 0.233 | 0.081 | 0.775 |
| Rajasthan 182 (this pipeline) | wrong | 26 | 0.041 | 0.123 | -0.014 | 1.138 |
| Changsha 360 | right | 20 | 0.139 | 0.201 | 0.137 | 0.929 |
| Changsha 360 | wrong | 28 | 0.054 | 0.096 | 0.062 | 1.859 |
| Netherlands 874 | right | 20 | 0.146 | 0.241 | 0.179 | 0.274 |
| Netherlands 874 | wrong | 73 | 0.044 | 0.125 | 0.036 | 3.862 |
| Rajasthan 182 (base CFOG, 16 cand.) | right | 24 | 0.144 | 0.251 | 0.127 | 0.706 |
| Rajasthan 182 (base CFOG, 16 cand.) | wrong | 28 | 0.058 | 0.144 | -0.010 | 1.571 |

### 3. AUC inside the zone: P(a right frame has a higher value than a wrong frame); `neg_crop_sig` = minus crop spread in sigma

| Statistic | Rajasthan 182 (this pipeline) | Changsha 360 | Netherlands 874 | Rajasthan 182 (base CFOG, 16 cand.) |
|---|---|---|---|---|
| relgap | 0.83 | 0.81 | 0.90 | 0.75 |
| rel14 | 0.78 | 0.77 | 0.92 | 0.71 |
| z1 | 0.74 | 0.67 | 0.70 | 0.63 |
| fine_margin | 0.73 | 0.79 | 0.96 | 0.85 |
| neg_crop_sig | 0.78 | 0.59 | 0.90 | 0.76 |
| s1 | 0.71 | 0.80 | 0.80 | 0.72 |
| f1 | 0.71 | 0.76 | 0.83 | 0.80 |

### 4. Rules fitted on Rajasthan (this pipeline) only, applied unchanged. Cell = right released / right in zone, wrong released / wrong in zone -> score gain

Ceiling (every right and in-between refused frame answered, every wrong one refused): +0.154 | +0.087 | +0.021 | +0.118

| Rule | Thresholds fitted on Rajasthan | Rajasthan 182 (this pipeline) | Changsha 360 | Netherlands 874 | Rajasthan 182 (base CFOG, 16 cand.) | Rajasthan leave-one-out gain |
|---|---|---|---|---|---|---|
| relgap > t | relgap > 0.115 | 19/31 right, 3/26 wrong -> +0.057 | 12/20 right, 2/28 wrong -> +0.036 | 14/20 right, 7/73 wrong -> -0.001 | 16/24 right, 7/28 wrong -> -0.003 | +0.046 |
| fine_margin > t | fine_margin > 0.146 | 9/31 right, 2/26 wrong -> +0.025 | 9/20 right, 1/28 wrong -> +0.029 | 15/20 right, 2/73 wrong -> +0.011 | 11/24 right, 3/28 wrong -> +0.018 | -0.063 |
| rel14 > t | rel14 > 0.232 | 16/31 right, 3/26 wrong -> +0.045 | 8/20 right, 1/28 wrong -> +0.025 | 11/20 right, 1/73 wrong -> +0.009 | 15/24 right, 7/28 wrong -> -0.008 | -0.032 |
| crop_sig < t | crop_sig < 0.775 | 16/31 right, 4/26 wrong -> +0.041 | 8/20 right, 9/28 wrong -> -0.040 | 17/20 right, 11/73 wrong -> -0.008 | 16/24 right, 9/28 wrong -> -0.016 | +0.008 |
| fine_margin > a OR rel14 > b | fine_margin > 0.146 OR rel14 > 0.232 | 22/31 right, 4/26 wrong -> +0.063 | 10/20 right, 2/28 wrong -> +0.024 | 16/20 right, 3/73 wrong -> +0.010 | 16/24 right, 9/28 wrong -> -0.025 | +0.041 |
| relgap > a AND fine_margin > b AND crop_sig < c | relgap > 0.0443 AND fine_margin > 0.0374 AND crop_sig < 1.12 | 24/31 right, 1/26 wrong -> +0.113 | 9/20 right, 7/28 wrong -> -0.021 | 17/20 right, 5/73 wrong -> +0.006 | 19/24 right, 1/28 wrong -> +0.084 | +0.080 |

### 5. Threshold sweep, release if fine_margin > t (cell = right/between/wrong released -> gain; diagnostic, not used to fit)

| t | Rajasthan 182 (this pipeline) | Changsha 360 | Netherlands 874 | Rajasthan 182 (base CFOG, 16 cand.) |
|---|---|---|---|---|
| 0.000 | 26/1/11 -> +0.010 | 19/14/24 -> -0.117 | 20/2/53 -> -0.100 | 23/1/12 -> -0.019 |
| 0.050 | 20/1/8 -> +0.013 | 16/13/16 -> -0.060 | 20/2/31 -> -0.050 | 22/1/8 -> +0.019 |
| 0.100 | 14/1/5 -> +0.017 | 14/4/5 -> +0.017 | 19/1/9 -> -0.001 | 14/1/5 -> +0.010 |
| 0.120 | 13/1/5 -> +0.012 | 12/4/2 -> +0.034 | 16/0/7 -> +0.000 | 12/1/4 -> +0.013 |
| 0.145 | 9/1/2 -> +0.025 | 9/1/1 -> +0.029 | 15/0/2 -> +0.011 | 11/1/3 -> +0.018 |
| 0.170 | 5/1/1 -> +0.016 | 9/1/0 -> +0.037 | 13/0/0 -> +0.014 | 6/0/1 -> +0.013 |
| 0.200 | 3/1/1 -> +0.005 | 8/1/0 -> +0.035 | 9/0/0 -> +0.009 | 5/0/0 -> +0.021 |
| 0.250 | 2/0/0 -> +0.009 | 5/0/0 -> +0.021 | 7/0/0 -> +0.008 | 3/0/0 -> +0.012 |
| 0.300 | 1/0/0 -> +0.005 | 3/0/0 -> +0.013 | 4/0/0 -> +0.005 | 1/0/0 -> +0.005 |

### 5. Threshold sweep, release if rel14 > t (cell = right/between/wrong released -> gain; diagnostic, not used to fit)

| t | Rajasthan 182 (this pipeline) | Changsha 360 | Netherlands 874 | Rajasthan 182 (base CFOG, 16 cand.) |
|---|---|---|---|---|
| 0.150 | 28/2/10 -> +0.027 | 13/11/6 -> +0.011 | 19/1/19 -> -0.024 | 22/1/14 -> -0.047 |
| 0.190 | 23/2/8 -> +0.024 | 11/3/3 -> +0.022 | 15/1/9 -> -0.005 | 20/1/12 -> -0.036 |
| 0.210 | 20/2/7 -> +0.019 | 9/3/2 -> +0.022 | 13/1/8 -> -0.005 | 17/1/11 -> -0.041 |
| 0.230 | 17/2/3 -> +0.048 | 9/2/1 -> +0.029 | 11/1/1 -> +0.009 | 15/1/7 -> -0.008 |
| 0.250 | 9/2/3 -> +0.011 | 6/1/1 -> +0.018 | 9/0/1 -> +0.007 | 12/1/7 -> -0.023 |
| 0.280 | 5/1/3 -> -0.010 | 3/1/1 -> +0.005 | 4/0/0 -> +0.005 | 9/1/5 -> -0.013 |
| 0.320 | 2/0/3 -> -0.026 | 1/0/0 -> +0.004 | 3/0/0 -> +0.003 | 2/0/4 -> -0.037 |
