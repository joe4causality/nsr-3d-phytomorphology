# Figure 3 – Representative benchmark scenes and point-level labels

This folder holds the script and outputs for Figure 3 of the CEA manuscript.

## What the figure shows

**(a)** Four pots, each a different planting, shown in true colour (RGB) at 40, 87 and 129 days after transplanting (DAT):

| Row | Composition (crop + weeds) | Pot | Stages shown |
|---|---|---|---|
| Cotton | 1 cotton | 6 | 40, 87, 129 DAT |
| Cotton + PA | 1 cotton + 1 Palmer amaranth | 55 | 40, 87, **115\*** DAT |
| Cotton + BG | 1 cotton + 2 barnyardgrass | 77 | 40, **98\***, 129 DAT |
| Cotton + PA + BG | 1 + 1 + 2 | 96 | 40, 87, 129 DAT |

\* Nearest available imaging date. Pot 77 was not scanned at 87 DAT. At 129 DAT, pot 55's plant points sit about 0.4 m above its pot (an alignment error), so 115 DAT is shown instead.

**(b)** Pot 96 at 129 DAT, shown four ways: true colour, species labels, organ labels and species-organ labels (9 classes). The colours are colour-blind safe.

Each panel shows only one pot's plant sub-clouds plus that pot's background. The scene's background cloud is cropped to the fitted pot circle + 5 cm. Every panel uses the same oblique orthographic camera (elevation 20°, azimuth −60°). Clouds are randomly downsampled to at most 200,000 points per panel. Each row of (a), and panel (b), has its own 10 cm scale bar. `fig3_sources.json` lists every input file, the point counts before and after downsampling, and the fitted pot centre and diameter (0.23–0.29 m).

## Input data

The inputs are the annotated FloraMPT organ-level sub-clouds (`<species>_<organ>_<stage>_<date>_<pot>_Cloud.ply` plus one `background_*` cloud per scene). They are in Zenodo record [10.5281/zenodo.24642758](https://doi.org/10.5281/zenodo.24642758). Unpack the record so that `DATA_ROOT` contains the stage folders `1_22_sept_24/` … `9_27_dec_24/`.

## How to run

```bash
python make_fig3.py DATA_ROOT OUT_DIR
```

The only dependencies are `numpy` and `matplotlib`; the script reads the PLY files itself. It writes `fig_benchmark_scenes.pdf`, `fig_benchmark_scenes.png` (190 mm wide, 300 dpi) and `fig3_sources.json` to `OUT_DIR`. The random seed is fixed, so repeated runs give the same figure.
