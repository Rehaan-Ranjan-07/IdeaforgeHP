# relgap pipeline (whole-area, 5 km): sobel3 CFOG -> coarse rank 1 -> precise check (+-60 m, 11 turns) -> +-250 m re-check ->
# tilt + position refinement; refused if (s1 - s2) / s1 <= 0.227 of the two best coarse scores. No height sweep.
# Usage (from this folder):
#   .\run_pipeline.ps1 -Images <frames folder> -Meta <metadata csv> -Maps "<map1.tif>,<map2.tif>" -Dem <dem folder> -Out pred.csv
#   -TopK 8                 check more coarse candidates precisely (default 4)
#   -Reject tile|absgap|off  other refusal rule (default relgap, 0.227); -RejectThr to change the threshold
#   -HeightTemps "10,20,30,40,50"  height-scale sweep temperatures (tile rule only; default off)
#   -NoDem                  no DEM (metadata altitude, flat ground; how Changsha / Netherlands were run)
#   -Baseline               RAW-CFOG-like settings for a before/after run: Sobel 3x3, 16 candidates, refusal off, no height sweep
param([Parameter(Mandatory)][string]$Images, [Parameter(Mandatory)][string]$Meta, [Parameter(Mandatory)][string]$Maps,
      [string]$Dem = "", [string]$Out = "pred.csv", [int]$TopK = 4, [string]$Reject = "relgap", [string]$RejectThr = "",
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
