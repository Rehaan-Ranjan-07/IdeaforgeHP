#!/usr/bin/env bash
# Build the whole mid-term submission in one command.
#
#   scripts/midterm_package.sh --team 0000 [options]
#
# It runs the official harness on the development set, freezes the solution,
# assembles <team_code>_midterm_submission.zip in the structure the mid-term
# guidelines (docs/ideaForge_mid_revised.pdf section 2) require, and then
# audits the result. Every step prints what it did; nothing is silent.
#
# Options
#   --team CODE        registered team code; every file is named after it (required)
#   --public-datasets S  the datasets freeze.json declares; must match
#                      DECLARATIONS.md  (default "Copernicus DEM GLO-30")
#   --image TAG        arm64 team image to freeze      (default idea4g:dev2)
#   --eval-image TAG   optional second image for a supplementary native accuracy
#                      run, alongside the graded one. The x86 development twin
#                      that used to fill this role is retired, so there is no
#                      default: without this option the supplementary run is
#                      skipped. It is extra evidence, not a required artefact.
#   --dataset DIR      development set, holds images/ and metadata.csv
#   --map DIR          folder of map GeoTIFFs
#   --limit N          only the first N images (a smoke run, not evidence)
#   --run DIR          use this finished harness run as the evidence (implies
#                      --skip-eval); the four required files must be in it
#   --skip-eval        reuse the newest finished runs/ folder instead
#   --skip-preprocess  do not run code/preprocess; use preprocess/ as it is
#   --skip-freeze      do not call freeze.sh (frozen/ cannot be remade; see below)
#   --out DIR          where to assemble            (default build/midterm)
#
# ON THE JETSON. The guidelines require the evidence to come from the frozen
# solution run with harness/evaluate.py --submission on a Jetson Orin NX 16 GB
# in 15 W mode. runtime_profile.csv's power and energy columns and
# summary.json's idle figures only exist on the device. Run this script THERE
# for the real evidence. Run anywhere else and it still produces every file,
# but it writes HARDWARE.txt saying which machine measured them, and the audit
# warns. A PC number is not a Jetson number.
#
# FROZEN/ IS WRITE-ONCE. A rebuilt image gets a different digest, so a freeze
# cannot be recreated. Back frozen/ up to a second disk the moment it exists.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_lib.sh"

step() { printf '\n\033[1;36m==> %s\033[0m\n' "$*" >&2; }
warn2() { printf '\033[33m  !  %s\033[0m\n' "$*" >&2; }
# " (arm64)" for an image that is loaded, nothing for one that is not, so the
# declaration never claims an architecture it could not read.
arch_suffix() {
    local a
    a="$(docker image inspect "$1" --format '{{.Architecture}}' 2>/dev/null)" || return 0
    [[ -n "$a" ]] && printf ' (%s)' "$a"
    return 0
}

TEAM=""; IMAGE="idea4g:dev2"; EVAL_IMAGE=""; DATASET=""; MAP=""
LIMIT=""; OUT="$ROOT/build/midterm"; SKIP_EVAL=0; SKIP_FREEZE=0; SKIP_PREPROCESS=0; RUN_DIR=""
DATASETS="Copernicus DEM GLO-30"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --team) TEAM="$2"; shift 2 ;;
        --public-datasets) DATASETS="$2"; shift 2 ;;
        --image) IMAGE="$2"; shift 2 ;;
        --eval-image) EVAL_IMAGE="$2"; shift 2 ;;
        --dataset) DATASET="$2"; shift 2 ;;
        --map) MAP="$2"; shift 2 ;;
        --limit) LIMIT="$2"; shift 2 ;;
        --out) OUT="$2"; shift 2 ;;
        --skip-eval) SKIP_EVAL=1; shift ;;
        --skip-freeze) SKIP_FREEZE=1; shift ;;
        --skip-preprocess) SKIP_PREPROCESS=1; shift ;;
        --run) RUN_DIR="$2"; SKIP_EVAL=1; shift 2 ;;
        -h|--help) sed -n '2,38p' "$0"; exit 0 ;;
        *) die "unknown option $1" ;;
    esac
done
[[ -n "$TEAM" ]] || die "--team is required: every file in the ZIP is named <team_code>_..."
[[ "$TEAM" =~ ^[A-Za-z0-9_-]+$ ]] || die "--team must be plain alphanumerics, got '$TEAM'"
# A placeholder here ends up in freeze.json, which is the submission, and a
# freeze cannot be remade. It happened once already: see docs/submissions.md.
[[ "$TEAM" == "TEAMCODE" ]] && die "--team is the placeholder TEAMCODE. Pass the registered team code."
DATASET="${DATASET:-$ROOT/data/x/images}"
MAP="${MAP:-$ROOT/data/x/map}"


# ---------------------------------------------------------------- 0. checks
step "checking what we have"
need_docker
# The graded run comes from frozen/, so the only image this script needs is the
# arm64 one it freezes. --eval-image is optional and checked only if it is given.
if (( SKIP_FREEZE )); then
    have_image "$IMAGE" || warn2 "$IMAGE is not loaded: --skip-freeze, so it is only the audit that suffers."
else
    have_image "$IMAGE" || die "image $IMAGE not found. Build it: scripts/build_arm64.sh"
fi
if [[ -n "$EVAL_IMAGE" ]]; then
    have_image "$EVAL_IMAGE" || die "--eval-image $EVAL_IMAGE not found. Omit it to skip the supplementary run."
fi
[[ -d "$DATASET" ]] || die "no dataset at $DATASET (pass --dataset)"
[[ -d "$MAP" ]]     || die "no map at $MAP (pass --map)"
META="$DATASET/metadata.csv"; [[ -f "$META" ]] || META="$DATASET/images/metadata.csv"
[[ -f "$META" ]] || die "no metadata.csv under $DATASET"
if grep -q "STUB" "$ROOT/code/geoloc/locate.py" 2>/dev/null; then
    warn2 "code/geoloc/locate.py is still the STUB: every image will answer no_match and the score will be 0."
fi
ON_JETSON=0
if [[ "$(uname -m)" == "aarch64" ]] && [[ -f /etc/nv_tegra_release ]]; then ON_JETSON=1; fi
(( ON_JETSON )) || warn2 "not running on a Jetson Orin: runtime_profile.csv will have no real power or energy, and the numbers are NOT Jetson numbers."
if (( ON_JETSON )) && command -v nvpmodel >/dev/null 2>&1; then
    nvpmodel -q 2>/dev/null | grep -q "NV Power Mode" && nvpmodel -q 2>/dev/null | sed 's/^/     /' >&2
fi

# --------------------------------------------- 0. preprocess BEFORE the freeze
# SPEC section 4: the frozen preprocess/ must be exactly what the frozen
# code/preprocess produces from the frozen models/ and the released map. The
# organisers re-run it on their own hardware to check it is automatic and to
# time it, and that second run is the THIRD TIE-BREAKER. So preprocess/ has to
# be filled before freeze.py packs it, not after.
#
# The 2026-11-09 freeze went out with preprocess/ at 0 bytes while code/run
# already tried to load a prepared map at start-up. kit/tools/freeze.py printed
# the warning for it -- "code/preprocess exists but preprocess/ is empty or
# missing: did you run it?" -- and nobody acted on it. Hence this step, and the
# hard check in the audit below.
if (( SKIP_PREPROCESS )); then
    step "skipping the map preparation (--skip-preprocess)"
elif [[ ! -f "$ROOT/code/preprocess" ]]; then
    step "no code/preprocess, nothing to prepare"
elif [[ -d "$ROOT/frozen" ]]; then
    step "frozen/ already exists, leaving preprocess/ as it is"
elif [[ -n "$(ls -A "$ROOT/preprocess" 2>/dev/null)" ]]; then
    step "preprocess/ is already populated, keeping it"
    warn2 "it must be the output of THIS code/preprocess on THIS map; delete it to rebuild."
else
    step "preparing the map (SPEC section 4: automatic, deterministic, timed by the organisers)"
    mkdir -p "$ROOT/preprocess"
    "${PY:-python3}" "$ROOT/kit/harness/evaluate.py" \
        --image "$IMAGE" --code "$ROOT/code" --models "$ROOT/models" \
        --preprocess "$ROOT/preprocess" --run-preprocess \
        --map "$MAP" --dataset "$DATASET" --limit 1 \
        --out "$ROOT/runs/preprocess_$(date +%Y%m%d_%H%M%S)" \
        || die "code/preprocess failed; see the newest runs/preprocess_* folder"
    printf '  prepared  %s\n' "$(du -sh "$ROOT/preprocess" 2>/dev/null | cut -f1)" >&2
fi

# ------------------------------------------------------- 1. freeze FIRST
# Guidelines section 2 orders it this way: freeze, THEN run the frozen
# solution with --submission, THEN copy its outputs in unchanged. The
# organisers' no-Jetson route repeats it: run --submission on the closest
# hardware available and include the outputs unchanged.
if (( SKIP_FREEZE )); then
    step "skipping the freeze (--skip-freeze)"
else
    step "freezing the solution (SPEC section 5) -- frozen/ CANNOT be remade"
    if [[ -d "$ROOT/frozen" ]]; then
        warn2 "frozen/ already exists; keeping it. Delete it yourself if you really mean to refreeze."
    else
        bash "$ROOT/scripts/freeze.sh" --team "$TEAM" --image "$IMAGE" \
             --public-datasets "$DATASETS"
        warn2 "BACK UP frozen/ TO A SECOND DISK NOW. A rebuilt image gets a different digest."
    fi
fi
FREEZE_VALUE=""
if [[ -f "$ROOT/frozen/freeze.json" ]]; then
    FREEZE_VALUE=$(python3 -c "import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" \
                   "$ROOT/frozen/freeze.json")
    printf '  freeze value: %s\n' "$FREEZE_VALUE" >&2
fi

# ------------------------------- 2. the graded run: the FROZEN solution
# This is the artefact the guidelines grade. It runs frozen/image.tar, which
# is the arm64 team image, so on an x86 machine it runs under QEMU. The
# per-image timeout stays at the contract's 30 s: emulation costs 15-31 s per
# frame here, so some answers may be recorded late and scored no_match. That
# is a property of the emulator, not of the method, and evidence/README.md
# and the design note say so. Its outputs are copied in UNCHANGED.
RUN=""
if [[ -n "$RUN_DIR" ]]; then
    RUN="$RUN_DIR"
    [[ -d "$RUN" ]] || die "--run $RUN does not exist"
    for f in results.csv score.json runtime_profile.csv summary.json; do
        [[ -f "$RUN/$f" ]] || die "--run $RUN has no $f; that is not a finished harness run"
    done
    step "reusing the graded run $RUN (named explicitly)"
elif (( SKIP_EVAL )); then
    # Newest finished run of any naming scheme, not just submission_*: a run
    # folder named anything else would otherwise be skipped and an older,
    # superseded run picked up silently.
    RUN=$(ls -1dt "$ROOT"/runs/*/ 2>/dev/null \
          | while read -r d; do [[ -f "$d/summary.json" && -f "$d/results.csv" ]] && echo "${d%/}"; done \
          | head -1) || true
    [[ -n "$RUN" ]] || die "--skip-eval but no finished run folder exists under runs/"
    step "reusing the graded run $RUN"
    warn2 "pass --run DIR if that is not the run you mean."
elif [[ -d "$ROOT/frozen" ]]; then
    step "graded run: the FROZEN solution via evaluate.py --submission"
    RUN="$ROOT/runs/submission_$(date +%Y%m%d_%H%M%S)"
    EV=(python3 "$KIT/harness/evaluate.py" --submission "$ROOT"
        --map "$MAP" --dataset "$DATASET" --out "$RUN")
    [[ -n "$FREEZE_VALUE" ]] && EV+=(--freeze-value "$FREEZE_VALUE")
    [[ -n "$LIMIT" ]] && { EV+=(--limit "$LIMIT"); warn2 "--limit $LIMIT: a smoke run, NOT submission evidence."; }
    (( ON_JETSON )) || EV+=(--platform linux/arm64 --cpu)
    "${EV[@]}" || warn2 "the graded run reported a failure -- inspect $RUN before you submit"
else
    warn2 "no frozen/ folder, so no --submission run. Use --skip-freeze only when you already have one."
fi

# ---------------------- 2b. supplementary: accuracy without the emulator
# Same code, same pinned libraries, same Python 3.10, native speed. This is
# where the method's real accuracy is visible. Clearly separated from the
# graded run so nothing is passed off as something it is not.
SUP_RUN=""
if [[ -n "$EVAL_IMAGE" ]] && have_image "$EVAL_IMAGE" && [[ "$EVAL_IMAGE" != "$IMAGE" ]]; then
    step "supplementary accuracy run: $EVAL_IMAGE (native, no emulation)"
    SUP_RUN="$ROOT/runs/supplementary_$(date +%Y%m%d_%H%M%S)"
    SV=(python3 "$KIT/harness/evaluate.py" --image "$EVAL_IMAGE"
        --code "$ROOT/code" --models "$ROOT/models"
        --map "$MAP" --dataset "$DATASET" --out "$SUP_RUN")
    [[ -d "$ROOT/preprocess" ]] && SV+=(--preprocess "$ROOT/preprocess")
    [[ -n "$LIMIT" ]] && SV+=(--limit "$LIMIT")
    command -v nvidia-smi >/dev/null 2>&1 || SV+=(--cpu)
    "${SV[@]}" || warn2 "the supplementary run failed -- see $SUP_RUN"
else
    step "no supplementary accuracy run (no --eval-image)"
    printf '     optional evidence, not a required artefact. The x86 development twin\n' >&2
    printf '     that used to provide it is retired; pass --eval-image TAG to restore it.\n' >&2
fi

# ----------------------------------------------------------- 3. assemble zip
step "assembling the submission in $OUT"
rm -rf "$OUT"; mkdir -p "$OUT"/{report,evidence,container,frozen}

copy() {  # copy SRC DST, loudly
    if [[ -e "$1" ]]; then cp -a "$1" "$2"; printf '     + %s\n' "${2#$OUT/}" >&2
    else printf '\033[31m     - %s  (MISSING: %s)\033[0m\n' "${2#$OUT/}" "$1" >&2; MISSING=$((MISSING+1)); fi
}
MISSING=0

# the graded run, copied UNCHANGED as the organisers require
for f in results.csv score.json runtime_profile.csv summary.json; do
    copy "$RUN/$f" "$OUT/evidence/$f"
done
# The guidelines (section 2) name seven files for evidence/ and this is not
# one of them. The run log stays in runs/ where it was written.
# [[ -e "$RUN/serve.stderr.log" ]] && copy "$RUN/serve.stderr.log" "$OUT/evidence/serve.stderr.log"

if [[ -n "$SUP_RUN" && -d "$SUP_RUN" ]]; then
    mkdir -p "$OUT/evidence/supplementary_x86"
    for f in results.csv score.json runtime_profile.csv summary.json timing.csv; do
        [[ -e "$SUP_RUN/$f" ]] && copy "$SUP_RUN/$f" "$OUT/evidence/supplementary_x86/$f"
    done
    {   echo "# Supplementary run: accuracy without the emulator"
        echo
        echo "\`../results.csv\` and \`../score.json\` are the graded run: the frozen"
        echo "arm64 solution (\`evaluate.py --submission\`), emulated with QEMU on the"
        echo "machine declared in \`../system_specs.md\`, with the contract's 30 s"
        echo "per-image timeout. Emulation costs 15-31 s per frame there, so some"
        echo "answers can be recorded late and scored \`no_match\`. That is the"
        echo "emulator, not the method."
        echo
        echo "This folder is the same solution run with \`$EVAL_IMAGE\` at native"
        echo "speed: identical code, identical pinned libraries (numpy 1.26.4,"
        echo "OpenCV 4.10.0.84, scipy 1.15.3, rasterio 1.4.4, pyproj 3.7.1),"
        echo "Python 3.10. It shows the method's accuracy with the emulation"
        echo "artefact removed."
        echo
        echo "**Neither run is a Jetson Orin NX 16 GB measurement at 15 W.** The"
        echo "design note's Edge Feasibility section declares the hardware used."
    } > "$OUT/evidence/supplementary_x86/README.md"
    printf '     + evidence/supplementary_x86/\n' >&2
fi
for f in ablation_study.csv failure_analysis.md failure_analysis.pdf reproduce.sh reproduce.py; do
    [[ -e "$ROOT/evidence/$f" ]] && copy "$ROOT/evidence/$f" "$OUT/evidence/$f"
done
[[ -e "$OUT/evidence/reproduce.sh" ]] || [[ -e "$OUT/evidence/reproduce.py" ]] \
    || { printf '\033[31m     - evidence/reproduce.sh  (MISSING)\033[0m\n' >&2; MISSING=$((MISSING+1)); }
[[ -e "$OUT/evidence/failure_analysis.md" ]] || [[ -e "$OUT/evidence/failure_analysis.pdf" ]] \
    || { printf '\033[31m     - evidence/failure_analysis  (MISSING)\033[0m\n' >&2; MISSING=$((MISSING+1)); }
copy "$ROOT/evidence/ablation_study.csv" "$OUT/evidence/ablation_study.csv" 2>/dev/null || true

copy "$ROOT/container/Dockerfile"      "$OUT/container/Dockerfile"
copy "$ROOT/container/requirements.txt" "$OUT/container/requirements.txt"
copy "$ROOT/container/gpu_check.py"    "$OUT/container/gpu_check.py"
copy "$ROOT/DECLARATIONS.md"        "$OUT/DECLARATIONS.md"

NOTE=$(ls -1 "$ROOT"/report/*midterm_design_note.pdf 2>/dev/null | head -1) || true
if [[ -n "$NOTE" ]]; then copy "$NOTE" "$OUT/report/${TEAM}_midterm_design_note.pdf"
else printf '\033[31m     - report/%s_midterm_design_note.pdf  (MISSING)\033[0m\n' "$TEAM" >&2; MISSING=$((MISSING+1)); fi

for f in solution.tar image.tar freeze.json preprocess_image.tar; do
    [[ -e "$ROOT/frozen/$f" ]] && copy "$ROOT/frozen/$f" "$OUT/frozen/$f"
done
for f in solution.tar image.tar freeze.json; do
    [[ -e "$OUT/frozen/$f" ]] || { printf '\033[31m     - frozen/%s  (MISSING)\033[0m\n' "$f" >&2; MISSING=$((MISSING+1)); }
done

# The guidelines accept measurements from a non-Orin machine provided the
# system is declared. This is that declaration.
# The graded run is the frozen arm64 solution, so $IMAGE is the image that
# actually ran and the one to declare. --eval-image, when it was used, only
# added the supplementary run, and it gets a row of its own below.
bash "$ROOT/scripts/system_specs.sh" "$IMAGE" > "$OUT/evidence/system_specs.md"
{   echo
    echo "## This measurement"
    echo
    echo "| Item | Value |"
    echo "|---|---|"
    printf '| %-22s | %s |\n' "on a Jetson Orin" "$( ((ON_JETSON)) && echo yes || echo 'NO -- these are not Jetson numbers')"
    printf '| %-22s | %s |\n' "frozen image" "$IMAGE$(arch_suffix "$IMAGE")"
    printf '| %-22s | %s |\n' "graded run" "frozen/ via evaluate.py --submission$( ((ON_JETSON)) || echo ', QEMU linux/arm64, --cpu')"
    if [[ -n "$SUP_RUN" ]]; then
        printf '| %-22s | %s |\n' "supplementary image" "$EVAL_IMAGE$(arch_suffix "$EVAL_IMAGE")"
    fi
    printf '| %-22s | %s |\n' "harness run" "${RUN#$ROOT/}"
    printf '| %-22s | %s |\n' "images" "$( [[ -f "$RUN/results.csv" ]] && echo "$(( $(wc -l < "$RUN/results.csv") - 1 ))" || echo '?' )"
    printf '| %-22s | %s |\n' "dataset" "development set (ground truth present)"
} >> "$OUT/evidence/system_specs.md"
printf '     + evidence/system_specs.md\n' >&2

# ---------------------------------------------------------------- 4. audit
step "auditing the package"
BAD=0
SCRATCH="$(mktemp -d)"; trap 'rm -rf "$SCRATCH"' EXIT

# The institute must appear nowhere (CRITICAL RULE, guidelines section 3).
# Three sweeps, because the package holds three kinds of file and only one
# of them can be read with a plain recursive grep.
#
# What we deliberately do NOT do: grep frozen/image.tar. That reports a hit
# every single time, and the hit is always noise. The layer blobs are gzip,
# and a case-insensitive search for a 4-letter string finds about as many
# matches in 2.8 GB of compressed bytes as a search for any random 4-letter
# string does -- measured on our own image.tar: 'iitg' 7, 'qzxv' 6,
# 'mnbp' 6, 'plfs' 11 -- and every 'iitg' match reads IiTG, iItg, iiTg:
# scrambled case, i.e. not a word. Compressed bytes cannot answer the
# question, so we ask it of the image the way the guidelines tell us to:
# its metadata, with docker history and docker inspect.
INSTITUTE='iitg|iit[ _-]?guwahati|guwahati|techboard'
HITS=""
add_hit() { HITS+="        $1"$'\n'; }

# (a) every text artefact in the package, except the two freeze tars.
#     -I skips binary files, so the design note is checked as text below.
while IFS= read -r f; do add_hit "${f#$OUT/}"; done < <(
    grep -rlIiE "$INSTITUTE" "$OUT" --exclude-dir=frozen 2>/dev/null || true)
if [[ -n "$NOTE" ]] && command -v pdftotext >/dev/null 2>&1; then
    pdftotext "$NOTE" "$SCRATCH/note.txt" 2>/dev/null || true
    grep -qiE "$INSTITUTE" "$SCRATCH/note.txt" 2>/dev/null && add_hit "report/ design note (PDF text)"
fi

# (b) frozen/solution.tar: our code, models and preprocess output. The tar
#     is uncompressed, so member names and text members are real strings.
if [[ -f "$OUT/frozen/solution.tar" ]]; then
    while IFS= read -r m; do add_hit "frozen/solution.tar: member $m"; done < <(
        tar -tf "$OUT/frozen/solution.tar" 2>/dev/null | grep -iE "$INSTITUTE" || true)
    mkdir -p "$SCRATCH/sol"
    tar -xf "$OUT/frozen/solution.tar" -C "$SCRATCH/sol" 2>/dev/null || true
    while IFS= read -r f; do add_hit "frozen/solution.tar: ${f#$SCRATCH/sol/}"; done < <(
        grep -rlIiE "$INSTITUTE" "$SCRATCH/sol" 2>/dev/null || true)
fi

# (c) frozen/image.tar: its METADATA -- the index, the manifests and the
#     config blobs, which are plain JSON and hold the labels, the build
#     commands, the env, the user and the working directory.
if [[ -f "$OUT/frozen/image.tar" ]]; then
    mkdir -p "$SCRATCH/img"
    tar -tvf "$OUT/frozen/image.tar" 2>/dev/null \
        | awk '$3 ~ /^[0-9]+$/ && $3 < 1048576 && $NF !~ /\/$/ {print $NF}' \
        > "$SCRATCH/small" || true
    if [[ -s "$SCRATCH/small" ]]; then
        tar -xf "$OUT/frozen/image.tar" -C "$SCRATCH/img" -T "$SCRATCH/small" 2>/dev/null || true
    fi
    while IFS= read -r f; do add_hit "frozen/image.tar: ${f#$SCRATCH/img/} (image metadata)"; done < <(
        grep -rlIiE "$INSTITUTE" "$SCRATCH/img" 2>/dev/null || true)
fi
if have_image "$IMAGE"; then
    docker history --no-trunc "$IMAGE" 2>/dev/null > "$SCRATCH/history" || true
    docker inspect "$IMAGE" 2>/dev/null > "$SCRATCH/inspect" || true
    grep -qiE "$INSTITUTE" "$SCRATCH/history" 2>/dev/null && add_hit "docker history --no-trunc $IMAGE"
    grep -qiE "$INSTITUTE" "$SCRATCH/inspect" 2>/dev/null && add_hit "docker inspect $IMAGE"
    printf '  checked  docker history --no-trunc and docker inspect on %s\n' "$IMAGE" >&2
else
    warn2 "$IMAGE is not loaded on this machine, so docker history / docker inspect were NOT run."
    warn2 "Run them yourself before uploading; guidelines section 3 names them."
fi

if [[ -n "$HITS" ]]; then
    printf '\033[31m  FAIL  the package names the institute (CRITICAL RULE, guidelines section 3):\033[0m\n' >&2
    printf '%s' "$HITS" >&2
    BAD=1
else printf '  pass  no institute name in the text artefacts, in solution.tar, or in the image metadata\n' >&2; fi

# The same sweeps for the placeholder team code. It is never acceptable in
# a package: a freeze made with --team TEAMCODE carries it into freeze.json,
# which IS the submission, and a freeze cannot be relabelled afterwards.
PHITS=""
while IFS= read -r f; do PHITS+="        ${f#$OUT/}"$'\n'; done < <(
    grep -rlI 'TEAMCODE' "$OUT" --exclude-dir=frozen 2>/dev/null || true)
for d in "$SCRATCH/sol" "$SCRATCH/img"; do
    [[ -d "$d" ]] || continue
    while IFS= read -r f; do PHITS+="        ${f#$SCRATCH/}"$'\n'; done < <(
        grep -rlI 'TEAMCODE' "$d" 2>/dev/null || true)
done
if [[ -n "$PHITS" ]]; then
    printf '\033[31m  FAIL  the placeholder TEAMCODE is still in the package (--team is %s):\033[0m\n' "$TEAM" >&2
    printf '%s' "$PHITS" >&2
    BAD=1
else printf '  pass  no TEAMCODE placeholder left\n' >&2; fi

# freeze.json carries the team code and the image tag into the submission.
if [[ -s "$OUT/frozen/freeze.json" ]]; then
    FT=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('team',''))" \
         "$OUT/frozen/freeze.json" 2>/dev/null || echo '?')
    if [[ "$FT" != "$TEAM" ]]; then
        printf '\033[31m  FAIL  frozen/freeze.json says team "%s", but this package is for team %s.\033[0m\n' "$FT" "$TEAM" >&2
        printf '        The freeze IS the submission and cannot be relabelled: refreeze with --team %s.\n' "$TEAM" >&2
        BAD=1
    else printf '  pass  frozen/freeze.json is team %s\n' "$TEAM" >&2; fi

    # SPEC section 4: the frozen preprocess/ must be what the frozen
    # code/preprocess produces. A solution that loads a prepared map at
    # start-up and ships an empty preprocess/ has nothing to load, and the
    # organisers' re-run -- the third tie-breaker -- has nothing to compare
    # against. This went out once already; it is a FAIL now, not a warning.
    PB=$("${PY:-python3}" -c "import json,sys;print(json.load(open(sys.argv[1]))['storage_bytes'].get('preprocess',0))" \
         "$OUT/frozen/freeze.json" 2>/dev/null || echo 0)
    if [[ -f "$ROOT/code/preprocess" && "$PB" == "0" ]]; then
        printf '\033[31m  FAIL  code/preprocess exists but the freeze records preprocess/ at 0 bytes.\033[0m\n' >&2
        printf '        SPEC section 4: the frozen preprocess/ must be what the frozen code/preprocess\n' >&2
        printf '        makes from the frozen models/ and the released map. Run the preparation, then refreeze.\n' >&2
        BAD=1
    elif [[ -f "$ROOT/code/preprocess" ]]; then
        printf '  pass  the freeze carries %s bytes of preprocess/ output\n' "$PB" >&2
    fi
fi

if [[ -s "$OUT/evidence/results.csv" ]]; then
    python3 "$KIT/interface/validate_output.py" "$OUT/evidence/results.csv" --metadata "$META" >&2 \
        && printf '  pass  results.csv validates against the interface\n' >&2 || BAD=1
fi
if [[ -s "$OUT/frozen/freeze.json" ]]; then
    printf '  freeze value: %s\n' "$FREEZE_VALUE" >&2
    python3 "$KIT/tools/freeze.py" "$ROOT" --check "$FREEZE_VALUE" >&2 \
        && printf '  pass  freeze.py --check (guidelines section 2 step 4)\n' >&2 || BAD=1
fi
if [[ -n "$NOTE" ]] && command -v pdfinfo >/dev/null 2>&1; then
    P=$(pdfinfo "$NOTE" 2>/dev/null | awk '/^Pages:/{print $2}')
    [[ -n "$P" ]] && { printf '  design note: %s pages\n' "$P" >&2
        (( P > 12 )) && warn2 "main content must be 10 pages or fewer (title page and appendices excluded)"; }
fi
(( MISSING == 0 )) && printf '  pass  every required artefact present\n' >&2 \
                   || printf '\033[31m  FAIL  %d required artefact(s) missing\033[0m\n' "$MISSING" >&2

# ------------------------------------------------------------------ 5. zip
step "writing the ZIP"
ZIP="$ROOT/${TEAM}_midterm_submission.zip"
rm -f "$ZIP"
# Only the five parts the guidelines name, so a stray folder in the staging
# directory cannot ship. zip is given the parts explicitly rather than ".".
( cd "$OUT" && zip -qr "$ZIP" report evidence container frozen DECLARATIONS.md -x '.*' -x '*/.*' )
printf '\n  %s  (%s)\n' "$ZIP" "$(du -h "$ZIP" | cut -f1)" >&2
unzip -l "$ZIP" | sed 's/^/     /' >&2

if (( BAD || MISSING )); then
    printf '\n\033[31m  NOT READY TO SUBMIT -- fix the FAIL lines above.\033[0m\n' >&2
    exit 1
fi
printf '\n\033[32m  ready: upload %s\033[0m\n' "${ZIP##*/}" >&2
