# Fixed Fourier basis vs fitted PCA for the 9-direction refusal plane

Rajasthan 182: 182 frames, 35 areas, 148 right / 26 wrong. Score = points / (10 x frames).


## Coarse scores of candidates 1-2

| rule | fitted | Raj182 LOO AUC | Raj182 LOO score | right refused | wrong answered | Raj182 area held out | right refused | wrong answered | Changsha AUC | Changsha score | Changsha wrong | Raj108 score | Raj108 wrong |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| old relgap <= 0.227 | - | 0.964 | 0.536 | 31 | 0 | 0.536 | 31 | 0 | 0.979 | 0.677 | 0 | 0.753 | 4 |
| fitted PCA, 2 PCs + relgap (current) | PCA (2x9 + 18 z-score) + logistic, 4 weights | 0.954 | 0.599 (t=0.63) | 9 | 4 | **0.577** | 11 | 5 | 0.978 | 0.700 | 3 | 0.753 | 4 |
| Fourier [F1, F2] (4 ch) + relgap | logistic only, 6 weights | 0.953 | 0.590 (t=0.68) | 11 | 4 | **0.552** | 18 | 4 | 0.973 | 0.706 | 2 | 0.753 | 4 |
| Fourier [F2c, F2s] (4phi) + relgap | logistic only, 4 weights | 0.956 | 0.610 (t=0.60) | 7 | 4 | **0.566** | 15 | 4 | 0.974 | 0.674 | 7 | 0.753 | 4 |
| Fourier |F1|, |F2| + relgap | logistic only, 4 weights | 0.956 | 0.604 (t=0.74) | 13 | 2 | **0.550** | 14 | 6 | 0.969 | 0.700 | 1 | 0.753 | 4 |
| Fourier |F2| + relgap | logistic only, 3 weights | 0.954 | 0.593 (t=0.56) | 6 | 6 | **0.587** | 14 | 3 | 0.977 | 0.685 | 6 | 0.753 | 4 |


The rotation-invariant rules written as a moving relgap bar (|F1|, |F2| = amplitudes of the 2phi / 4phi waves of D):

- Fourier |F1|, |F2| + relgap (coarse), fitted on all of Rajasthan 182, t = 0.742: **answer iff relgap >= 0.0671 +4.1889*|F1| -0.1909*|F2|**
- Fourier |F2| + relgap (coarse), fitted on all of Rajasthan 182, t = 0.557: **answer iff relgap >= 0.1051 -0.2013*|F2|**


## Fine scores of candidates 1-2

| rule | fitted | Raj182 LOO AUC | Raj182 LOO score | right refused | wrong answered | Raj182 area held out | right refused | wrong answered | Changsha AUC | Changsha score | Changsha wrong | Raj108 score | Raj108 wrong |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| old relgap <= 0.227 | - | 0.964 | 0.536 | 31 | 0 | 0.536 | 31 | 0 | 0.979 | 0.677 | 0 | 0.753 | 4 |
| fitted PCA, 2 PCs + relgap (current) | PCA (2x9 + 18 z-score) + logistic, 4 weights | 0.957 | 0.614 (t=0.68) | 9 | 3 | **0.576** | 14 | 4 | 0.976 | 0.718 | 2 | 0.753 | 4 |
| Fourier [F1, F2] (4 ch) + relgap | logistic only, 6 weights | 0.953 | 0.586 (t=0.57) | 5 | 7 | **0.541** | 16 | 6 | 0.975 | 0.677 | 7 | 0.753 | 4 |
| Fourier [F2c, F2s] (4phi) + relgap | logistic only, 4 weights | 0.958 | 0.610 (t=0.61) | 7 | 4 | **0.577** | 13 | 4 | 0.971 | 0.676 | 7 | 0.753 | 4 |
| Fourier |F1|, |F2| + relgap | logistic only, 4 weights | 0.959 | 0.608 (t=0.67) | 9 | 3 | **0.607** | 12 | 2 | 0.970 | 0.686 | 5 | 0.753 | 4 |
| Fourier |F2| + relgap | logistic only, 3 weights | 0.954 | 0.588 (t=0.57) | 7 | 6 | **0.582** | 14 | 3 | 0.978 | 0.685 | 6 | 0.753 | 4 |


The rotation-invariant rules written as a moving relgap bar (|F1|, |F2| = amplitudes of the 2phi / 4phi waves of D):

- Fourier |F1|, |F2| + relgap (fine), fitted on all of Rajasthan 182, t = 0.666: **answer iff relgap >= 0.0505 +3.8354*|F1| -0.2253*|F2|**
- Fourier |F2| + relgap (fine), fitted on all of Rajasthan 182, t = 0.571: **answer iff relgap >= 0.1031 -0.1315*|F2|**


## Paired over the 35 areas (Rajasthan 182, area held out)

| stage | rule | against | points | score diff | 95% CI (area bootstrap) | areas better / same / worse |
|---|---|---|---|---|---|---|
| coarse | Fourier [F1, F2] (4 ch) + relgap | fitted PCA | -46 | -0.025 | [-0.082, +0.019] | 1 / 30 / 4 |
| coarse | Fourier [F1, F2] (4 ch) + relgap | old relgap 0.227 | 28 | +0.015 | [-0.024, +0.053] | 8 / 24 / 3 |
| coarse | Fourier [F2c, F2s] (4phi) + relgap | fitted PCA | -20 | -0.011 | [-0.060, +0.033] | 2 / 31 / 2 |
| coarse | Fourier [F2c, F2s] (4phi) + relgap | old relgap 0.227 | 54 | +0.030 | [-0.020, +0.084] | 9 / 22 / 4 |
| coarse | Fourier |F1|, |F2| + relgap | fitted PCA | -49 | -0.027 | [-0.104, +0.038] | 3 / 27 / 5 |
| coarse | Fourier |F1|, |F2| + relgap | old relgap 0.227 | 25 | +0.014 | [-0.074, +0.095] | 7 / 25 / 3 |
| coarse | Fourier |F2| + relgap | fitted PCA | 18 | +0.010 | [-0.013, +0.041] | 3 / 30 / 2 |
| coarse | Fourier |F2| + relgap | old relgap 0.227 | 92 | +0.051 | [-0.012, +0.119] | 9 / 23 / 3 |
| fine | Fourier [F1, F2] (4 ch) + relgap | fitted PCA | -64 | -0.035 | [-0.076, -0.005] | 0 / 31 / 4 |
| fine | Fourier [F1, F2] (4 ch) + relgap | old relgap 0.227 | 8 | +0.004 | [-0.047, +0.054] | 8 / 22 / 5 |
| fine | Fourier [F2c, F2s] (4phi) + relgap | fitted PCA | 2 | +0.001 | [-0.037, +0.038] | 3 / 30 / 2 |
| fine | Fourier [F2c, F2s] (4phi) + relgap | old relgap 0.227 | 74 | +0.041 | [-0.010, +0.096] | 10 / 22 / 3 |
| fine | Fourier |F1|, |F2| + relgap | fitted PCA | 57 | +0.031 | [-0.016, +0.088] | 6 / 25 / 4 |
| fine | Fourier |F1|, |F2| + relgap | old relgap 0.227 | 129 | +0.071 | [-0.001, +0.162] | 8 / 25 / 2 |
| fine | Fourier |F2| + relgap | fitted PCA | 12 | +0.007 | [-0.021, +0.040] | 3 / 29 / 3 |
| fine | Fourier |F2| + relgap | old relgap 0.227 | 84 | +0.046 | [-0.012, +0.112] | 9 / 23 / 3 |


## Where the variance of D sits (Fourier frequency j; 9 channels over 180 deg, so j = 1 is cos/sin 2phi)

| vectors D | frames | j=0 const % | j=1 2phi % | j=2 4phi % | j=3 6phi % | j=4 8phi % | 5 Fourier ch. keep % | best 5 PCs keep % | PC1/PC2/PC3 inside the 5 Fourier ch. |
|---|---|---|---|---|---|---|---|---|---|
| Rajasthan 182 coarse | 182 | 33.4 | 4.3 | 61.8 | 0.5 | 0.0 | 99.5 | 99.6 | 0.999 / 1.000 / 0.999 |
| Changsha coarse | 240 | 33.6 | 4.2 | 60.4 | 1.6 | 0.1 | 98.3 | 98.7 | 1.000 / 1.000 / 1.000 |
| Rajasthan 182 fine | 182 | 34.4 | 3.9 | 61.1 | 0.6 | 0.0 | 99.4 | 99.6 | 0.999 / 1.000 / 0.999 |
| Changsha fine | 240 | 34.9 | 3.9 | 59.6 | 1.4 | 0.1 | 98.5 | 98.8 | 1.000 / 1.000 / 1.000 |

