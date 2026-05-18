# Dataset Placement

The PlanesNet dataset is not included in this repository because the local coursework copy is large.

Place the dataset locally in one of these layouts before running the training scripts:

```text
data/planesnet/planesnet.json
```

or:

```text
data/planesnet/planesnet/*.png
```

The loader first checks for `planesnet.json`. If that file is missing, it falls back to the PNG folder and infers labels from filenames beginning with `0` or `1`.
