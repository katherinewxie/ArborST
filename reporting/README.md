# Rebuild the offline reports

Open [the comparison](../reports/index.html), [Method A](../reports/method-a.html) or [Method H](../reports/method-h.html) directly in a browser. Each HTML file embeds its data, images, scripts, styles and plots. Keep the three files together for page navigation. Source links use the rest of the checkout.

Use Python 3.11–3.13, the dependencies in the repository guide and Firefox. Run from the checkout root. A routine build uses the stored display files, labels, parameters and scores. It requires neither private raw images nor a GPU.

```bash
python -B reporting/build.py
python -B reporting/build.py --check --screenshots
python -B scripts/check_preview.py --write
```

On HPC3, use the module and compatible project environment in `scripts/env.sh` and create the Slurm log folder first.

```bash
mkdir -p runs/logs
sbatch --parsable --wait visual_review/review.sbatch reporting/build.py
```

The build recalculates the study summaries and checks the figures before embedding the data, local CSS, scripts and pinned Plotly.js basic 2.35.2. It verifies local source files and anchors. External references are syntax checked only. The browser opens each temporary copy in private headless Firefox profiles at 1440, 390 and 768 pixels. The probes exercise navigation, disclosures, plots and image controls and reject resource requests or page overflow. Capture runs use the unchanged page. Review the desktop and narrow PNGs in `runs/cache/illustrated/browser`. Use `FIREFOX` for a custom executable or `ARBORST_BROWSER_TMP` for browser-visible private scratch space.

Only a complete set of successful candidates replaces the reports. The browser also follows all six directions between the three files and checks that each target is visible. The `pages` entries in `runs/illustrated/report.json` and `runs/illustrated/browser.json` give the SHA-256 value for each page. The top-level value identifies the overview. Use `--check` in a clean checkout without private screenshots. A failed build can leave the previous verified pages in place. Prior receipts are archived in `provenance/535eb37/runs/illustrated` and `provenance/1b6a8bc/runs/illustrated`. The browser runner is adapted from ArborST revision 43458ea.

For a remote preview run `python3 reporting/serve.py --port 8765` in the repository on the server. From a local terminal forward just the loopback port with `ssh -N -L 127.0.0.1:8765:127.0.0.1:8765 xhx@simons-1.ics.uci.edu` and open [the preview](http://127.0.0.1:8765/reports/index.html). The server accepts only the verified pages and linked files, and checks each digest. Do not serve the entire repository.

## Steele skin viewer

[Open the viewer](../reports/index.html#walls) to compare the Akoya stain, DAPI or the protein mask, Method A and Method H. Each field spans 320 × 320 µm. Resolution selects a raster for all panels. Zoom selects the visible tissue width independently. Switching resolutions keeps the same field, center, annotations and measurements. The [BK51 overview](../reports/index.html#w-whole) links to two marked fields.

| Display grid | Full field | At 2× zoom | At 4× zoom |
| --- | --- | --- | --- |
| 0.5 µm/px | 640 × 640 | 320 × 320 | 160 × 160 |
| 1 µm/px | 320 × 320 | 160 × 160 | 80 × 80 |
| 2 µm/px | 160 × 160 | 80 × 80 | 40 × 40 |
| 4 µm/px | 80 × 80 | 40 × 40 | 20 × 20 |

These dimensions count source pixels within the view. The browser fits each view to the screen. Method A's 1 µm pixels occupy 2 × 2 cells on the 0.5 µm evaluation grid. Each coarser level averages square blocks of that grid before encoding. Maps are lossless WebP. The stain and DAPI use WebP quality 90. A coarse pixel can mix several colors. Use the finest level to inspect thin walls. All field counts and Dice scores use the full evaluation grid.

The [field index](../outputs/steele_skin/fields.json) identifies 26 fields from 13 physical sections, 12 registered samples and nine donors in [Steele et al.](https://doi.org/10.1038/s41591-026-04738-3). Some samples contain multiple tissue pieces. The section ID resolves the piece containing the crop. The field origin is given in Xenium µm and registered grid pixels. The display archives in `outputs/steele_skin` contain only the seven rendered layers at each of the four levels. They contain no raw slides, probability grids or blinded review material.

### Optional replay from original images

An ordinary HTML build needs only the tracked files. For an independent replay, use the environment with OpenCV, the private reference store, reviewed labels, out-of-fold predictions, geometry masks, registration records and the local [BioImage Archive](https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD3788) metadata. Point `REGISTERED_IMAGE_CACHE` to the original cache directory containing both `align/*.xenium_dapi.npy` and `protein/*/CD31.npy`. The verified encoder was opencv-python-headless 5.1.0.95 with NumPy 2.3.5.

```bash
python -B -m reporting.prepare_fields --cache "$REGISTERED_IMAGE_CACHE" --check
python -B -m pytest -q tests/test_skin_report.py
```

The original example index lacked crop locations. The replay finds candidate origins by DAPI template matching, then requires exact reproduction of the seven original 480 × 480 WebPs for each field. It checks the donor and block against the accession's Xenium file list, the complete field against [section bounds](../manifests/physical_sections.tsv), and the masks against the recorded crop scores. It also reconstructs the BK30 input illustration and the three BK51 overview images. The full-resolution fields come directly from registered arrays.

Omit `--check` to regenerate the field archives, index and A/H tables. Investigate digest changes before updating `FIGURE_SHA256` in `reporting/wall_records.py`. The normal build validates that digest, the section bounds and the table contents, then embeds all display levels.

## Shape examples and cutting planes

The [section gallery](../reports/index.html#shapes) follows the shape-based presentation of the illustrated atlas at revision `43458ea`. The current examples are fresh crops from the matched Steele study. Within the 16 scored samples, we inspected tier A blood profiles with at most one enclosed lumen and at least 150 µm² of area. The final choices were made by eye from the protein stain and reference outlines before comparing the two methods. They cover six donors and eight samples. The 12 selected shapes can overlap the 26 fields and have no role in scoring or model selection.

[The fixed selection](profile_records.py) records two profile IDs per teaching category. [The index](../outputs/steele_profiles/profiles.json) retains the automated reference shape under `shape`, independently of the gallery label in `name`. Each 192 µm square centers on the bounding box of one protein instance. The detail view is a smaller square at the same 0.5 µm pitch. Its width is constant within a pair. The axis ratio is the square root of the ratio of the larger to smaller eigenvalue of the filled mask’s coordinate covariance. The regular build checks that the entire target is present, its area and lumen area match the recorded instance and the entire square lies in the verified physical skin section.

[The cutting-plane illustration](../reports/index.html#cut-plane) projects a straight circular tube onto a plane using analytic intersections. Both views draw the same intersection. This diagram uses dimensionless model coordinates. It illustrates four possible section shapes. No angle in a patient sample is inferred. Arcs and apparent forks demonstrate additional ambiguity.

The optional private replay needs the registration cache described above and a local tab-separated review-window index with `section`, `x_um` and `y_um` columns. Each origin is the upper-left corner of a 400 µm review square relative to the registered grid. The replay rejects overlap with any such window and checks the donor and block in the original Steele accession. The output bundle contains only rendered crops. Keep the review-window index private.

```bash
python -B -m reporting.prepare_profiles --cache "$REGISTERED_IMAGE_CACHE" --exclusions "$REVIEW_WINDOWS" --check
```

## Method pages

[The geometry walkthrough](../reports/method-a.html#geometry) reruns the blood-only implementation on five sets of local cell boundaries. At 2, 4 and 8 µm the display shows decisions on the same candidate gaps. The 8 µm maps must match the previously released field layers pixel for pixel. The optional replay uses the original Steele atlas H5AD and Xenium boundary directory. It checks all 15 native windows against the archived segmentation and against a larger reconstruction. The diagnostic sensitivity study uses all 48 Method A section and gap records.

```bash
python -B -m reporting.method_a_page --atlas "$STEELE_ATLAS" --xenium "$STEELE_XENIUM" --check
```

[The network diagram](../reports/method-h.html#h-network) uses a real CPU forward pass on a 512 × 512 tile from BK30 field 1, fold 4, seed 11. [The trace](method_h_trace.json) stores display maps, stage shapes, counts and source hashes. The build checks them against the frozen network records and the expected architecture. Training histories come from the archived validation curves. The scored masks use the full held-out ensemble. To replay this illustrative pass, use the recorded PyTorch build with the authorized input arrays and checkpoint.

```bash
python -B -m reporting.method_h_page --check-trace
python -B -m pytest -q tests/test_skin_report.py tests/test_shape_atlas.py tests/test_method_a_page.py tests/test_method_h_page.py tests/test_report_pages.py
```
