# Method H · Morphology

This is the six-channel morphology model from the 3D branch. Its 512 × 512 tiles span 256 µm. A residual U-Net receives the filled outlines of blood endothelial cells and their nuclei, the inner rims of all cells, all nuclei, DAPI and an endothelial score. The model never opens transcripts or a protein image when predicting a new section. The upstream human cell classifier uses RNA. Protein stains supplied the training reference and an auxiliary loss.

## Apply a fitted model

Use only trusted weights. The final three seeds were fitted on all nine development donors and have no held-out score of their own. The input tables use physical coordinates. Every polygon's vertices must be contiguous, with label_id for multiple nuclei per cell. Use an image with accurate physical spacing and the matching origin.

```bash
python -m method_h_morphology.make_calls /absolute/path/to/hAtlas_Xenium calls.csv
python -m method_h_morphology.predict bundle --dapi dapi.npy --um 0.2125 \
  --cells cell_boundaries.parquet --nuclei nucleus_boundaries.parquet \
  --calls calls.csv --x0 0 --y0 0 --out vessels.npz
```

The optional first step needs cells.parquet, transcripts.parquet and gene_panel.json for the hAtlas v1.1 human 5K panel. Its 16-class profiles come from nine separate donors. The graded score is the product of min(1, n/10) and sigmoid(margin/(0.2 × max(n, 1))). The likelihood margin is in natural log units. An eligibility cap and conflicting-lineage veto keep ineligible cells at or below 0.5. Scores express evidence and lack probability calibration. Supply compatible external calls for other panels.

The predictor also accepts a TIFF first page. The result includes 8-bit probabilities scaled by 255, network disagreement, masks, connected profile IDs, physical origin and a profiles TSV. It looks for the final three checkpoints and threshold in `outputs/method_h_morphology/checkpoints/final`. For other weights specify both `--weights` and `--threshold`. Inspect DAPI, boundaries and maps together before interpretation.

## Reproducibility

The archived [plan](configs/plan.yaml) and [amendment](configs/amendment1.yaml) retain the original method names, path references and comparator. [Shared settings](configs/shared.yaml), [network blocks](layers.py) and [decoding rules](metrics.py) are local to H. The tables and image assets in [outputs](../outputs/method_h_morphology) remain unchanged.

- Use `python -m method_h_morphology.freeze` on the local checkout to verify saved inputs, labels, checkpoints and predictions. Historical code hashes refer to the original revisions.
- Use `python -m method_h_morphology.compare` to replay all scored masks. Large sections require substantial RAM.
- For training, start in an isolated copy with the registered section metadata, reference planes at `runs/cache/reference`, the reviewed target tables and raw Xenium bundles. Update external data roots in a separate copy of the settings. Build the morphological inputs with `python -m method_h_morphology.store`. Use `python -m method_h_morphology.jobs list` and [the array launcher](slurm.sbatch) with a compatible GPU environment. Restore interrupted checkpoints and keep the recorded results separate. The original full workflow and figure export are preserved in revision d0a51ed.
