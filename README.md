# Fashion-MNIST: Dimensionality Reduction & Clustering

How much does the representation matter when you cluster images without labels? This compares **6 representations**
(raw pixels, PCA, a stacked autoencoder, a convolutional autoencoder, t-SNE and UMAP) against **5 clustering
algorithms** on Fashion-MNIST, scored with 4 metrics: 30 combinations in all.

Report: [`report/main.pdf`](report/main.pdf)

![UMAP embedding of Fashion-MNIST](figures/umap_2d.png)

## Results

Best combinations by Adjusted Rand Index (agreement with the true labels), out of the 30 in [`results.csv`](results.csv):

| Representation | Clustering | ARI | Silhouette |
|---|---|---:|---:|
| UMAP | MiniBatchKMeans | **0.494** | **0.541** |
| CNN autoencoder | Gaussian Mixture | 0.463 | 0.126 |
| UMAP | Birch | 0.463 | 0.540 |
| UMAP | Agglomerative (Ward) | 0.459 | 0.508 |
| t-SNE | MiniBatchKMeans | 0.441 | 0.421 |
| *Raw pixels (baseline)* | *MiniBatchKMeans* | *0.343* | *0.146* |

UMAP gives the best and most consistent clusters: ARI rises 44% over raw pixels and silhouette almost quadruples.
The convolutional autoencoder matches label structure well with a Gaussian mixture but forms less separated clusters.

![Silhouette heatmap](figures/heatmap_silhouette.png)

## What's compared

| Representations | Clustering | Metrics |
|---|---|---|
| Raw pixels (784 dims) | MiniBatchKMeans (k = 10) | Calinski–Harabasz (higher is better) |
| PCA → 64 | DBSCAN (eps from the 90th-percentile 5-NN distance) | Davies–Bouldin (lower is better) |
| Stacked autoencoder 784→512→256→64 | Agglomerative, Ward linkage | Silhouette |
| Convolutional autoencoder → 64 | Gaussian Mixture (10 components) | Adjusted Rand Index (uses true labels) |
| t-SNE → 2 (openTSNE, PCA-50 first) | Birch | |
| UMAP → 64 | | |

The autoencoders train with early stopping (patience 5), and only the encoder is used for clustering. t-SNE is fitted on
training data and maps test images with `transform`. Except for k-means, clustering runs on a PCA-50 projection when
the representation has more than 50 dimensions.

Data: [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist), 70,000 grayscale 28×28 images in 10 clothing
classes, split 54k train / 6k validation / 10k test.

## Run it

Python 3.10 or newer.

```bash
./run_pipeline.sh          # full run: creates .venv, installs requirements when they change, runs main.py
./run_pipeline.sh quick    # smoke test: 3 epochs, 500 samples, a couple of minutes
./run_pipeline.sh -b       # run in the background, logging to logs/
```

Outputs: `results.csv` and the plots in `figures/`. Trained models are cached in `saved_models/` and reused while the
settings match.

| Env | Default | Effect |
|---|---|---|
| `FASHION_MNIST_QUICK_RUN` | `0` | `1` for the quick mode |
| `FMNIST_FORCE_RETRAIN` | `0` | `1` to ignore the cache and retrain |
| `FMNIST_SAVE_MODELS` / `FMNIST_REUSE_MODELS` | `1` | Turn caching off |
| `FMNIST_MODEL_DIR` | `saved_models` | Cache directory |

| File | What it does |
|---|---|
| `main.py` | Runs the pipeline |
| `models.py` | Builds the representations |
| `clustering.py` | Clustering algorithms and metrics |
| `visualization.py` | Plots |
| `persist.py` | Saves and loads trained models |
| `config.py` | Settings |

## About

Machine Learning and Computer Vision assignment, MSc in AI and Data Analytics (AIDA), University of Macedonia.
MIT licensed.
