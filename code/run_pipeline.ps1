# sobel3 CFOG + top-K coarse candidates + height-scale sweep (10-50 C) + tile-consensus refusal (>= 4 of 9 tiles within 2 sigma) - whole-area (5 km) preset.
# Usage (from this folder):
#   .\run_pipeline.ps1 -Images <frames folder> -Meta <metadata csv> -Maps "<map1.tif>,<map2.tif>" -Dem <dem folder> -Out pred.csv
#   -TopK 8                 check more coarse candidates precisely (default 4)
#   -Reject relgap|absgap|off  other refusal rule (default tile, 4/9); -RejectThr to change the threshold
#   -HeightTemps "20,30"    air temperatures (C) of the height-scale sweep (default 10,20,30,40,50; "none" = off)
#   -NoDem                  no DEM (metadata altitude, flat ground; how Changsha / Netherlands were run)
#   -Baseline               RAW-CFOG-like settings for a before/after run: Sobel 3x3, 16 candidates, refusal off, no height sweep
param([Parameter(Mandatory)][string]$Images, [Parameter(Mandatory)][string]$Meta, [Parameter(Mandatory)][string]$Maps,
      [string]$Dem = "", [string]$Out = "pred.csv", [int]$TopK = 4, [string]$Reject = "tile", [string]$RejectThr = "",
      [int]$N = 0, [string]$HeightTemps = "", [switch]$NoDem, [switch]$Baseline)
$env:KMP_DUPLICATE_LIB_OK = "TRUE"      # torch + rasterio load two OpenMP runtimes on the conda env; harmless elsewhere
$a = @("scripts/run_frame.py", "--images", $Images, "--meta", $Meta, "--map", $Maps, "--area-radius", "5000", "--out", $Out)
if (-not $NoDem) {
    if (-not $Dem) { Write-Error "give -Dem <folder> or -NoDem"; exit 1 }
    $a += @("--dem", $Dem)
}
if ($N -gt 0) { $a += @("--n", "$N") }
if ($HeightTemps -and -not $Baseline) { $a += @("--height-temps", $HeightTemps) }
if ($Baseline) { $a += @("--edge-ksize", "3", "--topk", "16", "--reject", "off", "--height-temps", "none") }
else {
    $a += @("--topk", "$TopK", "--reject", $Reject)
    if ($RejectThr) { $a += @("--reject-thr", $RejectThr) }
}
python @a
