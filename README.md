<img src="Images/welding.jpg" alt="Industrial Welding Machine" width="100%">

# Welding Sequence Analysis

This project was developed as part of the **Data Science 2** course at **Hochschule Hannover (University of Applied Sciences and Arts)**. Its objective is to detect anomalies in production data using dimensionality reduction, unsupervised clustering.

## Data

The dataset consists of **14** daily Parquet files (`EV__*.parquet`) containing **63** features, sampled at 1 kHz. Consecutive time intervals during which the `Schweißen EIN` (welding ON) signal is active are grouped into individual welding sequences, resulting in **383** sequences.

## Methodology

1. **Sequence extraction**: Identify welding sequences using the binary `Schweißen EIN` signal. Consecutive active intervals are treated as one continuous welding sequence.
2. **Standardisation**: Apply z-score standardisation (statistics computed over welding rows only) and remove constant features.
3. **Common representation**: Resample each welding sequence using linear interpolation to a fixed length of `N_SAMPLES = 300` equidistant time points per feature.
4. **Dimensionality reduction**: Apply Principal Component Analysis (PCA). Retain enough principal components to explain at least **95%** of the total variance (**160** components for `N = 300`).
5. **Clustering**: K-Means on the reduced data. The elbow method and the silhouette score estimate `k`, and `k = 2, 3, 4` are compared.
6. **Density-based clustering**: DBSCAN with `eps` derived from the k-distance plot, scanned over a grid of `eps` and `min_samples`. Configurations are selected by number of clusters, noise fraction, stability with respect to neighbouring parameters and silhouette score.
7. **Anomaly detection**: Isolation Forest and Local Outlier Factor are applied to the PCA-reduced data (different numbers of components) and compared by the overlap of their top-ranked sequences (Jaccard index).
8. **Inspection**: Examine the original signals of typical sequences of each cluster and of the sequences flagged as anomalous.

