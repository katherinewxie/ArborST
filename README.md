# ArborST · Stage I

Open [the comparison](reports/index.html) in a browser. Keep all three HTML files in the same directory for offline navigation. [Review 26 matched fields](reports/index.html#walls), [explore vessel section shapes](reports/index.html#shapes) or [compare held-out donors](reports/index.html#performance).

* [Method A · Geometry](reports/method-a.html) shows how a gap between two cell outlines becomes a bridge or stays open. Change the gap limit and inspect each decision on five Steele skin examples.
* [Method H · Morphology](reports/method-h.html) shows the residual U-Net architecture. Select a layer to see its response to one skin tile, examine the six inputs or compare learning curves by donor.

| Method | Inputs and output | Evidence |
| --- | --- | --- |
| [A · Geometry](method_a/predict.py) | Endothelial calls, cell polygons and nuclear obstacles. Outputs observed cell support and inferred bridges separately on a 1 µm grid. | No trained network. The archived evaluation chose 8 µm gaps in all nine training folds. |
| [H · Morphology](method_h_morphology/README.md) | Six channels from cell and nucleus shapes, DAPI and a blood endothelial score. Outputs wall, lumen and connected profiles at 0.5 µm. | Residual U-Net fitted on Steele human skin using registered protein-derived training targets. |

Across 16 scored sections from nine donors, H had higher wall recall and lower precision. Its donor-mean wall Dice was 0.753, compared with 0.564 for A. A used atlas cell calls and H used an upstream RNA classifier, so the comparison includes both cell identification and mapping. The reference is a protein proxy. A connected outline in one section does not establish anatomical vessel identity.

All tissue images come from Steele et al. human skin. In the field viewer, choose 0.5, 1, 2 or 4 µm per pixel and zoom all four panels together to see a 320, 160 or 80 µm field. The measurements always use the full field on the 0.5 µm evaluation grid.

The shape gallery adds 12 selected examples of rings, ovals, long sections, thin ribbons, arcs and apparent forks. Inspect the protein stain or DAPI alongside the protein mask and both predictions. [Change the cutting plane](reports/index.html#cut-plane) through an ideal tube to see one possible explanation for each of the first four outlines. The actual angles in tissue are unknown. The illustrations add no observations to the benchmark.

## Run on a new section

Use Python 3.11–3.13 with the dependencies in [pyproject.toml](pyproject.toml). On this workstation use `.venv/bin/python` for network inference and `runs/cache/vascular/env/bin/python` for the report and mask replay. Both commands below accept ordered Xenium boundary tables with cell_id, vertex_x and vertex_y in µm and a calls CSV with unique cell_id and boolean blood. A also accepts a section-specific Steele atlas table with `cell_id` and `lvl5_annotation` in place of the boolean flags. The five blood labels are listed in [the implementation](method_a/predict.py). H also needs a score between zero and one. The cell calls are supplied inputs. For the compatible human 5K panel, [make_calls.py](method_h_morphology/make_calls.py) computes H's upstream score.

```bash
python -m method_a.predict --cells cell_boundaries.parquet --nuclei nucleus_boundaries.parquet \
  --calls calls.csv --shape 3000 4000 --origin 0 0 --gap 8 --out blood_a.npz
python -m method_h_morphology.predict bundle --cells cell_boundaries.parquet --nuclei nucleus_boundaries.parquet \
  --calls calls.csv --dapi dapi.npy --um 0.2125 --out blood_h.npz
```

Set the image shape, physical origin and DAPI pixel size to match the section. Method A takes height then width in 1 µm pixels and an optional boolean support mask. The default gap is 4 µm. Method H needs the local final weights. Avoid applying a human cell classifier across panels or species without validation.

## Verification

```bash
python -B reporting/build.py
python -B reporting/build.py --check --screenshots
python -B scripts/check_preview.py --write
python -B -m pytest -q
```

See the [report guide](reporting/README.md), [frozen decisions](results/decision.json) and [historical reproduction notes](provenance/README.md). Data, model checkpoints, predictions and reader material are private working files outside Git. Stage II analyses and results now live in the separate private repository at `~/disk/git/VesselBiology`.
