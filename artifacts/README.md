# Generated data and checkpoints

The submission workflows produce several files that are not stored in the Git
repository because of their size. These include PINN and finite-difference
field arrays, Schwarzschild and Kerr training corpora, and trained model
checkpoints. The corresponding Colab notebook creates these files
automatically in `train` mode.

A completed run can be saved to Google Drive or another persistent directory.
That directory may later be supplied to `reported` mode to repeat evaluation
and plotting without retraining. Before starting a downstream stage, each
workflow checks that its required files are present and validates their
expected structure. No pretrained checkpoint is required for a complete
`train` run from a clean checkout.

| Workflow | Large generated files |
|---|---|
| PINN reproduction | Zerilli and Regge–Wheeler field arrays and checkpoints |
| Enhanced PINN | Zerilli field arrays and trained checkpoint |
| Schwarzschild hFNO | Two-resolution training corpora and `model_best.pt` |
| Kerr hFNO | Training, validation and test corpora and `model.pt` |

The machine-readable `manifest.yaml` records the paths used by the optional
status and restore commands. Run order, configuration files and output
directories are documented in
[PIPELINES.md](../docs/PIPELINES.md).
