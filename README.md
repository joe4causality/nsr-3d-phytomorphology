# Neural Scene Reconstruction for 3D Phytomorphology of Crop–Weed Mixtures

Code for the paper

> **Neural scene reconstruction and 3D spatial analysis for high-throughput phytomorphology of shoot and root structures in complex mixed-species systems.**
> Joe Johnson, Purushottam Gyawali, Muthukumar Bagavathiannan.
> *Smart Agricultural Technology* (2026), 102669. [doi:10.1016/j.atech.2026.102669](https://doi.org/10.1016/j.atech.2026.102669)

The pipeline turns a 25–130 s handheld smartphone video of a potted plant
mixture into a **metric, denoised 3D point cloud**. It then extracts shoot and root traits (height,
projected area, 2.5D and 3D volume, leaf colour) that agree with destructive measurements.

```
smartphone video ─► COLMAP poses ─► nerfacto / splatfacto ─► dense point cloud (10 M pts)
                                                     │
                     green-tape HSV segmentation ◄───┘
                     + PCA length  ─►  scale S = 0.91 m / L_digital
                                                     │
                     2× statistical outlier removal ─┴─► metric cloud ─► traits
```

| Step | Tool | Key settings |
|---|---|---|
| Pose estimation | `ns-process-data video` (COLMAP) | ~300–400 frames per video, 4-level image pyramid |
| Reconstruction | `ns-train nerfacto` / `splatfacto` | 30 000 iterations |
| Evaluation | `ns-eval` | PSNR, SSIM, LPIPS, FPS |
| Export | `ns-export pointcloud` | 10 M points (plants), 1 M (tape), oriented crop boxes |
| Scale calibration | `nsr_phyto.scale_calibration` | HSV H 0.22–0.45, S ≥ 0.2, V ≥ 0.3; PCA major axis; L_real = 0.91 m |
| Denoising | Open3D SOR | 2 passes, 20 neighbours, σ = 1.0 |
| Traits | `nsr_phyto.traits` / CloudCompare | 1 mm grid / voxel |

## Repository layout

```
configs/pipeline.yaml        all pipeline parameters (paths, crop boxes, HSV, SOR)
src/nsr_phyto/               library: Nerfstudio runner, scale calibration, denoising, traits
scripts/run_pipeline.py      end-to-end CLI (process → train → eval → export → scale → rescale → render)
scripts/compute_traits.py    traits for a batch of metric .ply files → CSV
scripts/summarize_eval.py    collect ns-eval JSONs → CSV + mean ± SD per method
analysis/                    statistical analyses behind the paper's figures (01–10)
data/measurements/           destructive and manual ground-truth spreadsheets used by analysis/
data/sample/                 one downsampled scene (tape + plants + scale_info.json) for testing
tests/                       unit tests on synthetic data
```

## Installation

Tested on Ubuntu 24.04, Python 3.11, CUDA 12.8 and an RTX 5070 Ti (16 GB).

```bash
conda env create -f environment.yml
conda activate nsr-phyto
```

The environment covers point-cloud processing and analysis. Reconstruction also needs
[Nerfstudio](https://docs.nerf.studio/quickstart/installation.html) (with `tiny-cuda-nn`
and `gsplat`) and [COLMAP](https://colmap.github.io/install.html). Install them by following their
guides for your GPU. Blackwell (sm_120) GPUs needed a PyTorch nightly build with CUDA 12.8 at the
time of the study, and `tiny-cuda-nn` and `gsplat` had to be built from source.

## Quick start (no GPU needed)

```bash
pytest -q                                            # unit tests

python -c "import sys; sys.path.insert(0,'src'); \
from nsr_phyto.scale_calibration import calibrate_ply; \
print(calibrate_ply('data/sample/green_tape_8_13dec24_65_44.ply'))"

python scripts/compute_traits.py data/sample/rescaled_*.ply -o sample_traits.csv
```

The sample clouds are random subsamples of the released scene. Calibrating on the 60 k-point
sample tape gives S ≈ 2.33, against 2.309 on the full 1 M-point export (`data/sample/scale_info.json`).

## Full pipeline

Arrange (or download, see [`data/README.md`](data/README.md)) the videos as
`<data_root>/raw_videos/<pot>/<video>.mp4`, then:

```bash
# everything, all pots
python scripts/run_pipeline.py --data-root /path/to/GH2024

# one pot, only nerfacto, print commands first
python scripts/run_pipeline.py --data-root /path/to/GH2024 --pots pot_24 --methods nerfacto --dry-run

# re-run scale calibration and rescaling on already-exported clouds
python scripts/run_pipeline.py --data-root /path/to/GH2024 --steps scale rescale

# reconstruction metrics
python scripts/summarize_eval.py /path/to/GH2024/ns_eval_3d_models -o reconstruction_metrics.csv
```

Each step is resumable and skips outputs that already exist. Output folders follow the released
dataset: `<pot>_ns_colmap/`, `<pot>_ns_train/`, `<pot>_ns_eval/`, `<pot>_ns_export/nerfacto_pcd/<video>_pcd/`.

Species and organ segmentation of the metric clouds was done by hand in CloudCompare (v2.14), as
described in Section 2 of the paper. `src/nsr_phyto/traits.py` gives scripted equivalents of the
CloudCompare trait steps. For automatic segmentation, see the follow-up model
[FloraMPT](https://github.com/joe4causality/FloraMPT).

## Statistical analyses

`analysis/01–10` reproduce the validation and ANOVA figures from the spreadsheets in
`data/measurements/`. They cover height (2D vs 2.5D vs 3D), leaf area, length and width, above-ground,
total and root biomass, and leaf colour against SPAD and PAR. Run them from inside `analysis/`.

## Data

The 2024 greenhouse study covers cotton, Palmer amaranth and barnyardgrass in monoculture and
mixtures, imaged at nine dates from 33 to 129 days after transplanting. Raw videos, COLMAP outputs,
trained models and point clouds total about 500 GB and are not stored in this repository. See
[`data/README.md`](data/README.md) for the layout and download instructions.

## Citation

```bibtex
@article{johnson2026nsr,
  author  = {Johnson, Joe and Gyawali, Purushottam and Bagavathiannan, Muthukumar},
  title   = {Neural scene reconstruction and {3D} spatial analysis for high-throughput phytomorphology
             of shoot and root structures in complex mixed-species systems},
  journal = {Smart Agricultural Technology},
  year    = {2026},
  pages   = {102669},
  doi     = {10.1016/j.atech.2026.102669}
}
```

GitHub's "Cite this repository" button uses [`CITATION.cff`](CITATION.cff).

## License

Code: [MIT](LICENSE). Data in `data/`: CC BY 4.0 (see [`data/README.md`](data/README.md)).

## Acknowledgements

Built on [Nerfstudio](https://github.com/nerfstudio-project/nerfstudio),
[COLMAP](https://github.com/colmap/colmap), [Open3D](https://github.com/isl-org/Open3D)
and [CloudCompare](https://www.cloudcompare.org/).
