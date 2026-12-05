#!/bin/bash
# Memory map of the Jetson, one CSV row every INTERVAL s (default 2), appended to OUT (default ~/mem_map.csv). Stop: kill the pid it prints.
# MB columns. serve_rss / bworker_rss = resident memory of the `run serve` python process and of B's worker (host view of the container's processes).
OUT=${OUT:-$HOME/mem_map.csv}; INTERVAL=${INTERVAL:-2}
[ -s "$OUT" ] || echo "time,mem_total,mem_used,mem_avail,cached,swap_used,container,container_mem,serve_rss,bworker_rss,other_py_rss,gpu_util_pct" > "$OUT"
echo "memmap pid $$ -> $OUT every ${INTERVAL}s"
while true; do
  read -r total avail cached swt swf < <(awk '/^MemTotal/{t=$2}/^MemAvailable/{a=$2}/^Cached/{c=$2}/^SwapTotal/{st=$2}/^SwapFree/{sf=$2}END{printf "%d %d %d %d %d\n",t/1024,a/1024,c/1024,st/1024,sf/1024}' /proc/meminfo)
  cname=$(docker ps --format '{{.Names}}' 2>/dev/null | head -1)
  cmem=""; [ -n "$cname" ] && cmem=$(docker stats --no-stream --format '{{.MemUsage}}' "$cname" 2>/dev/null | awk '{print $1}')
  # rss in MB of the serve process, B's worker and any other python in the container
  read -r serve bw oth < <(ps -eo rss,args 2>/dev/null | awk '
     /run serve/ && !/awk/ && !/docker run/ {s+=$1}
     /b_backend\/worker.py/ && !/awk/ {w+=$1}
     /python/ && !/run serve/ && !/worker.py/ && !/awk/ && !/monitor.py/ && !/docker/ {o+=$1}
     END{printf "%d %d %d\n", s/1024, w/1024, o/1024}')
  gpu=$(cat /sys/devices/platform/gpu.0/load 2>/dev/null || cat /sys/devices/platform/bus@0/17000000.gpu/load 2>/dev/null || echo "")
  [ -n "$gpu" ] && gpu=$((gpu/10))
  echo "$(date +%F_%T),$total,$((total-avail)),$avail,$cached,$((swt-swf)),$cname,$cmem,$serve,$bw,$oth,$gpu" >> "$OUT"
  sleep "$INTERVAL"
done
