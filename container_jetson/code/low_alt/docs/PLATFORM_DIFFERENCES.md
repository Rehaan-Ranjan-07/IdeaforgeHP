# PLATFORM_DIFFERENCES.md

Both platforms (Jetson Orin NX 16 GB at 15 W, and the x86_64 GPU server) run the SAME `code/` and the SAME `models/`: the same models, thresholds and
decision logic. Since 4 Dec 2026 both have run it (x86_64: `container_gpu`, RTX 5060; aarch64: Orin NX / Nano test rigs).

| # | Difference | Platform | Why | Effect on answers |
|---|---|---|---|---|
| 1 | PyTorch / torchvision 2.8.0 / 0.23.0 come from different builds: the CUDA 12.8 (cu128, sm_120) wheels on x86_64 (`container_gpu/Dockerfile`), the Jetson cu126 wheels on the Jetson (`container_jetson/Dockerfile`); `lock-x86_64-union.txt` is the older x86_64 development set | both | no CUDA wheel of the x86_64 kind exists for aarch64 | none intended; fp16 kernels and MaDCoW's last-bit rounding (Jetson torch numerics only on aarch64) can move an answer slightly |
| 2 | Per-frame time guard: `constants.json: max_seconds` (default 30 s since low_alt 3.1.0; 25.5 s before). If the stages before the matcher already used that long, or the matcher loop passes it, the frame is answered `no_match` instead of late | both, but only ever triggers on the slower one | the evaluation counts an answer later than 30 s as `no_match` anyway; we decline cleanly instead of risking the 60 s hard timeout | a slow platform may decline frames the fast one answers |
| 3 | Half-precision (fp16 autocast) in the SAMF embedder is used when CUDA is present | both | speed; identical code path | none intended |

Nothing else differs. No separate `x86/` package is shipped. TensorRT engines are NOT used yet (allowed by the organisers on the Jetson, with a fallback):
if we add them later each one is listed here with its accuracy check.
