# PLATFORM_DIFFERENCES.md

Both platforms (Jetson Orin NX 16 GB at 15 W, and the x86_64 GPU server) run the SAME `code/` and the SAME `models/`: the same models, thresholds and
decision logic. Status 1 Dec 2026: only the x86_64 development machine has run it; nothing has run on aarch64 / JetPack yet.

| # | Difference | Platform | Why | Effect on answers |
|---|---|---|---|---|
| 1 | PyTorch / torchvision come from different builds: CUDA 12.6 wheels on x86_64, NVIDIA's JetPack build on the Jetson (`requirements/lock-x86_64-union.txt` lists the x86_64 set) | both | no CUDA wheel of the x86_64 kind exists for aarch64 | none intended; to be checked on the Jetson |
| 2 | Per-frame time guard: `constants.json: max_seconds` (default 30 s since low_alt 3.1.0; 25.5 s before). If the stages before the matcher already used that long, or the matcher loop passes it, the frame is answered `no_match` instead of late | both, but only ever triggers on the slower one | the evaluation counts an answer later than 30 s as `no_match` anyway; we decline cleanly instead of risking the 60 s hard timeout | a slow platform may decline frames the fast one answers |
| 3 | Half-precision (fp16 autocast) in the SAMF embedder is used when CUDA is present | both | speed; identical code path | none intended |

Nothing else differs. No separate `x86/` package is shipped. TensorRT engines are NOT used yet (allowed by the organisers on the Jetson, with a fallback):
if we add them later each one is listed here with its accuracy check.
