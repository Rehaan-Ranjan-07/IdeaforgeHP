Restormer thermal denoiser - deployment package
weights: restormer_thermal_merged.pth (official key names, 1-channel, bias-free) | validation 32.56 dB (degraded 25.29)
training preprocessing: devignette=True destripe=True  (thermal_prep.py applies the same)
usage: see thermal_prep.py docstring. Order: raw 16-bit -> ThermalPrep -> PPT/rectify -> matching.
