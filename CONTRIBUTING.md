# Contributing

The compensation hypothesis is testable on any hardware with a power meter.

1. Prune heads from any transformer model using `code/surgery/head_pruner.py`
2. Measure power with your own instrument
3. Capture per-layer timing using PyTorch forward hooks
4. Look for compensation patterns using `code/analysis/compensation_detector.py`
5. Submit to `data/community/` via PR — especially if you find **no** compensation (that's equally valuable)
