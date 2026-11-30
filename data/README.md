# Data

## Included in this repository

| Path | Contents |
|---|---|
| `sample/green_tape_8_13dec24_65_44.ply` | 60 000-point random subsample of the exported green-tape crop for scene `8_13dec24_65_44` (115 DAT, pots 65 and 44), before scaling |
| `sample/rescaled_cropped_plants_pot_8_13dec24_65_44.ply` | 150 000-point random subsample of the same scene's plants after denoising and metric rescaling (metres) |
| `sample/scale_info.json` | Scale factor computed on the full-resolution tape cloud |
| `measurements/*.xlsx` | Destructive and manual reference measurements used by `analysis/` (height, leaf area, length and width, above-ground, root and total biomass, SPAD and PAR) |

## Full dataset (not in git)

The complete 2024 greenhouse dataset is about 500 GB. It holds smartphone videos, COLMAP outputs,
Nerfstudio checkpoints and evaluations, and raw, cropped and rescaled point clouds. Two parts are
published on Zenodo under CC BY 4.0:

> **Training point clouds** (`SAT_train_<class>.zip`; 422 per-class clouds for background, barnyardgrass,
> cotton and Palmer amaranth): [doi:10.5281/zenodo.24642758](https://doi.org/10.5281/zenodo.24642758)
>
> **Smartphone videos** (canopy videos by imaging stage 1–10, plus post-harvest washed dry-root videos): [doi:10.5281/zenodo.24663699](https://doi.org/10.5281/zenodo.24663699)

The COLMAP outputs, Nerfstudio models and intermediate point clouds are not on Zenodo. Regenerate
them from the videos with `scripts/run_pipeline.py`.

Expected layout (`--data-root` in `scripts/run_pipeline.py`):

```
GH2024/
├── raw_videos/<pot>/<session>_<ddmonyy>_<potA>[_<potB>...].mp4
├── colmap_processed_data/<pot>_ns_colmap/<video>_ns_colmap/{images*,colmap,transforms.json}
├── ns_train_3d_models/<pot>_ns_train/<video>_ns_train/<method>/<timestamp>/{config.yml,nerfstudio_models}
├── ns_eval_3d_models/<pot>_ns_eval/<method>_eval/<video>.json
├── ns_export_3d_pcd/<pot>_ns_export/nerfacto_pcd/<video>_pcd/
│     ├── green_tape_<video>.ply
│     ├── cropped_plants_pot_<video>.ply
│     ├── scale_info.json
│     └── rescaled_cropped_plants_pot_<video>.ply
└── ns_render_RGB_depth/<pot>_ns_render/<video>_ns_render/
```

**Video names** encode `<session>_<date>_<pots>`. For example, `8_13dec24_65_44.mp4` is session 8
(13 Dec 2024), filmed over pots 65 and 44. Transplanting was on 20 Aug 2024. Sessions 1–9 fall at
33, 40, 47, 61, 68, 87, 98, 115 and 129 days after transplanting (DAT).

**Videos** are 1920 × 1080 at about 29.8 fps.

## License

The data are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Please cite the paper (see the main README) when you use them.
