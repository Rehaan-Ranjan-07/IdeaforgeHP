# Assets: what to download from the Drive, or how to make each one yourself

The code and the results are in this repository; the Config A checkpoint (9 MB) and the moved starts are not (see README). The files below are large and live on the project's Google Drive
(`MyDrive/newdataet1/` plus the D1 checkpoint under `MyDrive/samf-colab/`). If you copy them to your own Drive keep the folder names, or change the paths in the first
cell of the notebooks, or pass your paths to `scripts/final_pipeline.py config`.

## 1. Models

| asset | size | Drive path | make it yourself |
|---|---|---|---|
| SAMF-D1 checkpoint `best_model.pth` | 598,910,745 bytes (571 MB), md5 `cb75dbc96616d122e2cf369049790edc` | `samf-colab/runs/D1/thermal-uav-paired/best_model.pth` | retrain D1 (outside this package) |
| Config A checkpoint | 9,360,338 bytes, md5 `a3d23526d9aa10d770b64cebbe7c7162` | `newdataet1/models/configA_ckpt_best.zip` | the other team's training code |
| Restormer weights `restormer_thermal_merged.pth` | 104,572,335 bytes (100 MB), md5 `df58c4295a631110b3bfd308acc2fa7a` | `newdataet1/restormer_thermal_merged.pth` | from `restormer_deploy.zip` of the preprocessing authors; only for `prep_mode = "madcow"` |
| DINOv2 ViT-B/14 | downloaded | `torch.hub` (needs internet the first time; Config A loads `facebookresearch/dinov2 dinov2_vitb14`) | - |

Config A: DINOv2 ViT-B/14, 224 px input, LoRA rank 16 on blocks 8-11 (qkv, proj), SALAD head (64 clusters x 32 + 256 class = 2304-d). Queries and tiles go through the same backbone.
Requires `peft`; on Colab run `pip uninstall -y torchao` first (Colab's torchao is older than peft needs).

## 2. Per site (Dahisar, Pokaran)

| asset | Drive path | make it yourself |
|---|---|---|
| satellite maps (GeoTIFF `BAND.tif` inside each zip) | Dahisar `newdataet1/dahisar/268234931.zip`, `268234921.zip`; Pokaran `newdataet1/2684532111.zip`, `2684532121.zip`, `2684532171.zip`, `268453231.zip` | the site's imagery; the order of the maps is the index's order |
| raw frames + `images/metadata.csv` | `newdataet1/dahisar/d1.zip` (500 frames), `newdataet1/d1.zip` (Pokaran, 500 frames, 309 below 1000 m) | - |
| moved starts | not in the repository (they hold the truth); `newdataet1/` on the Drive | `final_pipeline.py offset --meta ... --offset-m 5000 --seed 0` |
| **D1 tile index** (8192-d fp16 per tile) | Dahisar `newdataet1/dahisar/index_r5000/` (150,948 tiles, 5 sizes, about 2.5 GB); Pokaran `newdataet1/index_r5000/` (489,156 tiles, 8 sizes, about 8 GB) | `final_pipeline.py index --only d1 ...` |
| **Config A tile index** (2304-d) | Dahisar `newdataet1/dahisar/index_r5000_configA/`; Pokaran `newdataet1/index_r5000_configA_lt500/` (frames below 500 m only) | `final_pipeline.py index --only configa ...` (about 25 min per site on a T4) |
| **whitening** (per model, per tile size) | `whiten_d1024.npz` inside each index folder above | `final_pipeline.py whiten --config cfg.json`, or automatic on first load |
| optional DEM tiles (Pokaran) | `newdataet1/dem_pokaran/` (two Copernicus tiles, N26 and N27, E071; 40.8 and 43.6 MB) | not used by the current code (the DEM option was removed); the runs used flat ground |

### Changsha (third area, SCC-Loc test split)
`changsha/{ref.tif (RGB map), BAND_gray.tif (grey copy with overviews, made once by the notebook), test_Thermal.json, test_Thermal_sample500.json, test_frames/ (500 JPG), index_d1, index_configA (160 and 226 m tiles, whiten_d1024.npz in each)}`; converters `pipeline/convert_changsha.py` (map / meta / frames: frames shrunk 4x to 320 x 256). Results of the old pipeline: `changsha/results_madcow/`.

### Results on the Drive
`results/final_pipeline_check/<site>/run/<variant>/{predictions.csv, candidates.jsonl}` (current pipeline, Pokaran and Dahisar), comparison tables under `results/final_pipeline_check/<site>/compare/`; frozen baselines `results/embedder_full_dahisar_madcow/run_d1_configa/default`, `results/pokaran_d1_configa/run/default`; retrieval tests `results/whiten_sweep/`.

A frame can need a tile size above the index's `--max-size` (a Pokaran frame needed 905 m while the Config A index stops at 640 m). The pipeline now searches such a frame with the models that have the size; build `--max-size 905` to cover it with all models.

## 3. The whitening in one paragraph

Both models' tile embeddings share a few dominant directions that make tiles look alike. Per model and per tile size the pipeline learns a PCA from that model's own map tiles
(mean, top 1024 directions, renormalised, from a random sample of 40,000 tiles) and applies it to the tiles and the queries. It is learned once per index and cached as `whiten_d1024.npz`
in the index folder (the learning needs the raw index to fit on the GPU). Option: `python -m pipeline.export_whitened --index-dir <raw> --out <whitened>` writes a ready-to-run whitened
index (1024-d fp16, `whitened.json`, `whiten.npz`, `W<size>.npz`): about a quarter of the size, and the pipeline loads it directly (`notebooks/export_whitened_colab.ipynb`).
The whitening of D1 and of Config A are separate files; fusion averages the two models' whitened cosines on the tiles both indexes have.

## 4. Layout the notebooks assume

```
MyDrive/
  samf-colab/runs/D1/thermal-uav-paired/best_model.pth
  newdataet1/
    samf_cfog_code.zip                     (build it with code/samf_cfog/tools/make_notebook.py)
    restormer_thermal_merged.pth
    models/configA_ckpt_best.zip
    d1.zip  2684532111.zip  2684532121.zip  2684532171.zip  268453231.zip            (Pokaran)
    index_r5000/                           (Pokaran D1 index + whiten_d1024.npz)
    index_r5000_configA_lt500/             (Pokaran Config A index + whiten_d1024.npz)
    dem_pokaran/                           (optional)
    results/pokaran_madcow_v1/desert/default/        (D1 alone, the reference of the paired table)
    dahisar/
      268234931.zip  268234921.zip  d1.zip  dahisar_meta_off5000_s0.csv
      index_r5000/  index_r5000_configA/   (each with whiten_d1024.npz)
    results/dahisar_madcow_v1/dahisar/default/       (D1 alone, the reference)
```

## 5. Software and time

`requirements_final.txt`; Colab T4 (a GPU is needed for D1, Config A and Restormer; MaDCoW runs on the CPU). OpenCV >= 4.5.1 (MaDCoW needs `cv2.createLineSegmentDetector`).
Per frame on a T4 (current pipeline): about 4.8-5.2 s median, 10-11 s p90 (preprocessing about 2 s of it; the check budget of 8.5 s starts after it; most answered frames stop after 1-2 checks, refused frames use the whole budget). The earlier pipeline took about 7 s median. Config A costs about 0.1 s per frame more than D1 alone for the query side.
