# Welding Sequence Analysis

<p align="center">
  <img src="Images/welding.jpg" alt="Industrial Welding Machine" width="100%"><br>
</p

This repository contains code for my university project base on anomaly detection for time series data.

The data set is provided by **Salzgitter Flachstahl GmbH** and consists of the measures of the welding machine, recorded over 14 days (one Parquet file per day). Each file contains 63 signals sampled at 1 kHz, which yields time series measured at in total $1.8 \cdot 10^9$ time points or about 300 hours of recording.

The data contains no labels, so the analysis is fully unsupervised. Anomalies are ranked by the GMM negative log-likelihood and the autoencoder reconstruction error. Detected ones are validated by inspecting the raw signals.

Note that the dataset was provided by Salzgitter Flachstahl GmbH and is not part of this repository, as it may not be shared.

## Repository Structure

```text
.
├── main.py                 # Entry point
├── config.yaml             # Configuration
├── data.py                 # Data loading and preprocessing
├── model.py                # ConvAE architecture
├── train.py                # Training loop
├── plot_manager.py         # Visualization and plotting
├── requirements.txt
│
├── data/                   # Datasets (not included)
├── cache/                  # Cached data
├── outputs/
│   ├── models/             # Model checkpoints
│   └── plots/              # Generated plots
│
└── Images/                 # Images for README
```

## Model

My approach was to implement a Convolutional Autoencoder(CAE) following:
> Markus Thill, Wolfgang Konen, Hao Wang, Thomas Bäck. [Temporal convolutional autoencoder for unsupervised anomaly detection in time series](https://www.sciencedirect.com/science/article/pii/S1568494621006724?via%3Dihub). Applied Soft Computing 112 (2021), 107751.

The idea is to use one encoder and one decoder with two 1D convolutional layers each.

![Industrial Welding Machine](Images/arch.jpg)

## Hyperparameters

For hyperparameter, please refer to `config.yaml`.

## Preprocessing

Before implementation in order to have a lower computation cost, preprocessing was applied on each time series:
- **Sequence extraction**: Consecutive time intervals during which the `welding ON` signal is active are grouped into individual welding sequences, resulting in 383 sequences.
- **Standardisation**: Each feature is z-score standardised. Constant features are removed.
- **Resampling**: Each sequence is resampled to a fixed number of `N_SAMPLES` using linear interpolation.

Then those sequences are split into training set of 307 (80\%) and validation set of 76 sequences (20\%). Smaller window slpits are not considered.

## Anomaly score
After training, sequences with high reconstruction errors can be identified as potential anomalies. The anomaly score is calculated as the mean squared error (MSE) between the input and its reconstruction, averaged over all time steps and signal channels for each sequence.

Since the weight initialisation is random, 5 models with different seeds were trained and the scores of the 5 models were averaged to obtain a stable anomaly score. A sequence is flagged as an anomaly if its score exceeds a robust threshold on the log-scores (median + 3 · MAD, i.e. a robust z-score of 3). In addition, the top 5% of the sequences with the highest score are inspected.


## Training and Validation Loss
![Industrial Welding Machine](outputs/assets/results.png)

The training curves show consistent convergence across all 5 random seeds. After approximately 60 epochs, the mean validation loss reaches a plateau, while the training loss continues to decrease. Despite the large gap between mean validation and training loss, the median validation loss remains close to the training loss. In other words, the model is doing exactly what it is supposed to do.

## Results
![Industrial Welding Machine](outputs/assets/results_seq.png)

## Further Work

- Model evaluation on synthetic augmented data.
- Validation of the detected anomalies together with process experts to obtain at least a small labelled set (precision@k).
- Per-channel reconstruction error to identify which signals are responsible for an anomaly.
- Keeping the original sequence length as an additional feature, since resampling to `N_SAMPLES` removes duration information.
- Sliding-window training to detect short, local anomalies inside long sequences.
- Comparison with baselines such as Isolation Forest, LSTM-Autoencoder or a GMM on the latent space.
- Hyperparameter search (e.g. latent size, `N_SAMPLES`) and an ablation study.
- Extension of the dataset beyond 14 days to check the stability of the model over time.
- Online / near real-time anomaly detection on the running machine.









