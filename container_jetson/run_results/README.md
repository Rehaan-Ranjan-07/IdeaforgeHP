# Jetson run results (company Jetson Orin 16 GB, Pokhran frames)

`pokhran_2026-12-06/`
- `summary_p7_mixed_750split.txt`: latest run (p7): all frames in file order, low_alt below 750 m, high_alt from 750 m, B for low_alt only. **Partial: 186 of 500 frames** (the Jetson disconnected at 01:00). Accuracy and latency per altitude band, per-stage latency for both pipelines, E0 mix, memory panel.
- `summary_D_only_baseline.txt`: earlier low_alt run without B (101 frames), the comparison baseline.
- `results/`: raw `RESULT,...` lines per run. `logs/`: raw serve logs (one line per frame with stage times), run scripts' output, memory logs.
- `mem_map.csv`: Jetson memory sampled every 2 s (`tools/memmap.sh`) across all runs.

Score = `lowalt_drive` f2_combine rule (sigma = hypot(8, 3 max(alt,100)/fx); +10/+6/+3/0/-20 at 1/2/4/8 sigma; no_match = 0), accuracy = score / (10 x frames).
The numbers are for the frames done so far, not all 500. The ground-truth metadata is not in the repo.
