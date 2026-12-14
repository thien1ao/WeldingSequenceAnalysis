# Welding Sequence Analysis

<p align="center">
  <img src="Images/welding.jpg" alt="Industrial Welding Machine" width="100%"><br>
</p>

This repository contains code for my university project based on unsupervised anomaly detection in in industrial time series data.

The data set is provided by **Salzgitter Flachstahl GmbH** and consists of the measures of the welding machine, recorded over 14 days (one Parquet file per day). Each file contains 63 signals sampled at 1 kHz, which yields time series measured at in total $1.8 \cdot 10^9$ time points.

Note that the dataset was provided by Salzgitter Flachstahl GmbH and is not part of this repository, as it may not be shared.

## Repository Structure

```text
.
├── main.py                            # Entry point: python main.py [train|plot|all] [--no-show]
├── config.yaml                        # Configuration
├── data.py                            # Preprocessing
├── model.py                           # ConvAE architecture
├── train.py                           # Training loop
├── util.py                            
├── plot_manager.py                     
├── requirements.txt
│
├── data/                              # Parquet files EV__*.parquet (not included)
├── cache/                            
├── models/
│   └── N_{300,600,1200}/
│       └── models_latent{4,8,16}/
│           ├── conv_ae_seed{0-4}.pt   # Model checkpoints
│           ├── history.json           # Train/val loss curv
│           └── preprocessing.npz      # Standardisation params
├── assets/                            
├── Images/                            # README Images
```

## Model

My approach was to implement a 1D-Convolutional Autoencoder(CAE) inspired by:
> Markus Thill, Wolfgang Konen, Hao Wang, Thomas Bäck. [Temporal convolutional autoencoder for unsupervised anomaly detection in time series](https://www.sciencedirect.com/science/article/pii/S1568494621006724?via%3Dihub). Applied Soft Computing 112 (2021), 107751.

The idea is to use one encoder and one decoder with two 1D convolutional layers each.

![ConvAE](Images/conv_ae_architecture.png)

## Preprocessing

Before implementation in order to have a lower computation cost, preprocessing was applied on each time series:
- **Sequence extraction**: Consecutive time intervals during which the `welding ON` signal is active are grouped into individual welding sequences, resulting in 383 sequences.
- **Standardisation**: Each feature is z-score standardised. Constant features are removed.
- **Resampling**: Each sequence is resampled to a fixed number of `N_SAMPLES` using linear interpolation.

Then those sequences are split into training (80\%) and validation (20\%) sets.

## Anomaly score
<<<<<<< HEAD
After training, sequences with high reconstruction errors can be identified as potential anomalies. The anomaly score is calculated as the mean squared error (MSE) between the input and models reconstruction.

To obtain stabilty, the model was trined with 5 different random seeds. A sequence is flagged as an anomaly if its score exceeds a robust threshold on the log-scores (median + 3 · MAD, i.e. a robust z-score of 3). In addition, the top 5% of the sequences with the highest score are inspected.
=======

After training, sequences with high reconstruction errors are flaged as potential anomalies. The anomaly score is the mean squared error (MSE) between the input and its reconstruction.

Since the weight initialisation is random, 5 models with different seeds were trained and their scores were averaged to obtain a stable anomaly score. A sequence is flagged as an anomaly if its score exceeds a robust threshold on the log-scores (median + 3 · MAD, i.e. a robust z-score of 3).
>>>>>>> 3c66d23 (hydra plots ...)


## Training and Validation Loss
![Curves](/assets/curves.png)

The training curves show consistent convergence across all 5 random seeds. After approximately 60 epochs, the mean validation loss reaches a plateau, while the training loss continues to decrease. Despite the large gap between mean validation and training loss, the median validation loss remains close to the training loss. In other words, the model is doing exactly what it is supposed to do.

## Results
![Industrial Welding Machine](outputs/assets/results_seq.png)

## Further Work

- Evaluation on synthetically augmented data (Rotation, Scaling, Slicing, etc.).
- Per-channel reconstruction error to detect most contributing features.
- Benchmarking against other models (Isolation Forest, LSTM Autoencoder, GMM, PCA, etc.).
- Hyperparamer optimization