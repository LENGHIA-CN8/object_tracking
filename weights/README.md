# Weights

Place trained SiamFC weights here.

Preferred exported TorchScript file:

```text
weights/siamfc.torchscript.pt
```

Training checkpoints produced by `src.train_siamfc` are also supported:

```text
weights/siamfc_best.pth
weights/siamfc_last.pth
```

The project expects a TorchScript model with this call signature:

```python
response = model(exemplar, search)
```

where `exemplar` has shape `[1, 3, 127, 127]` and `search` has shape `[1, 3, 255, 255]`.
If this file is missing, `SiamFCTracker` falls back to normalized template matching so the rest of the benchmark pipeline can still run.
