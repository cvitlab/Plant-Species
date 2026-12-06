# Plant Species-Specific Anomaly Detection Based on Electrophysiological Signals

Code for the APSIPA ASC 2025 paper by Andy Desman Lo, Elvin Nur Furqon, Junaidul Islam, Isack Farady,
Kahlil Muchtar, Ronnie Concepcion II and Chih-Yang Lin.

We train one autoencoder per plant species on the normal (non-stimulus) parts of its electrophysiological
recordings. At test time, each 3 s window that the model reconstructs poorly is flagged as an anomaly,
and the flagged time span is compared with the stimulus markers by Intersection over Union (IoU).

## Abstract

Early detection of plant responses to stress and pathogen stimuli is essential for maintaining crop health and optimizing yield. Electrophysiological signals provide a noninvasive, real-time method for monitoring plant response. This study explores the application of a one-dimensional autoencoder for detecting abnormal patterns in electrophysiological signals recorded from plant branches. The autoencoder achieves this by learning to compress the input signals and reconstruct them from the compressed signal. Signals that show high reconstruction errors are considered to significantly differ from the learned normal patterns and are flagged as potential anomalies. Signals from multiple plant species such as Araucaria, Cyperus, Hedera, Mentha, Ocimum, Plectranthus, Ruta, Salvia, Solanum were preprocessed digitally using detrending, temporal shifting, and normalization techniques. Model performance was evaluated using Mean Absolute Error (MAE) and Intersection over Union (IoU) metrics. Results indicate that reliable anomaly detection was achieved for four species Ocimum (IoU: 0.615), Plectranthus (0.701), Ruta (0.631), and Solanum (0.670), while other species exhibited lower IoU scores, likely due to weaker or less distinguishable electrophysiological responses. The result also shows that while autoencoder approach can detect abnormalities in some plant species, their performance is highly correlated on species-specific signal pattern.

## Method

1. **Preprocessing.** Each recording is detrended (a least-squares line is removed) and scaled to zero mean
   and unit variance.
2. **Augmentation.** Each training recording gets one copy shifted in time by a random offset of up to 1 s.
3. **Training data.** Only windows outside the stimulus (between marker 1 and marker 2) are used, so the
   model learns what a normal signal looks like. Windows are 3 s long and do not overlap.
4. **Model.** A fully connected autoencoder, `n -> 256 -> 64 -> 16 -> 64 -> 256 -> n`, where `n` is the
   number of samples in 3 s. It is trained with an L1 (MAE) loss, Adam (lr 1e-3), batch size 16, for up to
   500 epochs with early stopping after 20 epochs without improvement.
5. **Threshold.** The anomaly threshold is the mean plus 3 standard deviations of the per-window
   reconstruction error (MSE) on the training windows.
6. **Evaluation.** A window whose MSE exceeds the threshold is flagged. The IoU between the flagged samples
   and the marked stimulus region is computed per recording, and a recording counts as detected when
   IoU >= 0.5.

## Repository layout

| File | What it does |
|------|--------------|
| `common.py` | Signal loading, detrending and normalization, marker parsing, time shift, autoencoder model |
| `check_markers.py` | Lists recordings with a missing marker file, a single marker ID, or several stimulus pairs |
| `plot_dataset.py` | Plots each raw recording with its stimulus region shaded |
| `train.py` | Trains one species model and saves its weights (`.pth`) and threshold (`.json`) |
| `evaluate.py` | Scores a trained model on the `train/` and `test/` recordings by IoU and plots the detections |

## Installation

```bash
git clone <this repository>
cd Plant-Species-main
pip install -r requirements.txt
```

Tested with Python 3.11, PyTorch 2.14, NumPy 2.4, SciPy 1.16 and Matplotlib 3.10. Training uses a GPU when
one is available and runs on the CPU otherwise.

## Dataset

We use the open library of plant electrophysiological recordings by Madariaga et al. (2024),
*Plant Signaling & Behavior*, [doi:10.1080/15592324.2024.2310977](https://doi.org/10.1080/15592324.2024.2310977)
([PubMed](https://pubmed.ncbi.nlm.nih.gov/38493508/)). Each recording is a Backyard Brains WAV file with a
`-events.txt` marker file, where marker 1 is the stimulus start and marker 2 the stimulus end:

```
# Marker IDs can be arbitrary strings.
# Marker ID,	Time (in s)
1,	18.8064
2,	28.1511
```

The scripts expect one folder per species, split into `train/` and `test/`:

```
Dataset/Edited_plant_split/
├── Salvia/
│   ├── train/   BYB_Recording_....wav, BYB_Recording_...-events.txt
│   └── test/
├── Ocimum/
└── ...
```

We kept species whose recordings have both markers. Dionaea, Mimosa, Polypodiopsida and Origanum have only
one or two usable recordings, and Drosera and Peperomia have incomplete marker files, so they are left out.
The train/test split itself is not produced by these scripts (Salvia, for example, has 24 training and 6
test recordings).

## Usage

```bash
# Check the marker files of a folder
python check_markers.py Dataset/Edited_plant_split/Salvia/train

# Plot the raw recordings with their stimulus regions
python plot_dataset.py Dataset/Edited_plant_split/Salvia/train Dataset/Edited_plant_split/Salvia/test --out figures/dataset

# Train one species model (writes models/Salvia.pth and models/Salvia.json)
python train.py --train-dir Dataset/Edited_plant_split/Salvia/train --model-out models/Salvia.pth

# Evaluate it and save one detection plot per recording
python evaluate.py --model models/Salvia.pth --data-dir Dataset/Edited_plant_split/Salvia --out figures/Salvia
```

`evaluate.py` prints the IoU of every recording, then the mean IoU and the share of recordings with
IoU >= 0.5 for the train split, the test split and both together.

## Pretrained models

The trained models (`<Species>.pth` with its threshold in `<Species>.json`) are in this
[Google Drive folder](https://drive.google.com/drive/folders/14C6k5QcEKaQT_Obbb465hgUancQReZoD?usp=sharing).
Place the `.pth` and `.json` of a species in the same folder and pass the `.pth` to `evaluate.py --model`.

## Results

Mean IoU over all recordings (train and test) of each species, with the pretrained models. A higher IoU
means the flagged windows match the stimulus region more closely.

| Species | Best training loss (MAE) | Mean IoU |
|---------|-------------------------:|---------:|
| Araucaria | 0.0476 | 0.435 |
| Cyperus | 0.0185 | 0.426 |
| Hedera | 0.0511 | 0.050 |
| Mentha | 0.0681 | 0.245 |
| Ocimum | 0.0635 | **0.615** |
| Plectranthus | 0.0662 | **0.701** |
| Ruta | 0.0374 | **0.631** |
| Salvia | 0.0500 | 0.348 |
| Solanum | 0.0563 | **0.670** |

The four species in bold reach a mean IoU above 0.6. The others show weaker stimulus responses, or
stimulus-like peaks outside the marked region, so the threshold either misses the stimulus or also flags
normal windows.

## Citation

```bibtex
@inproceedings{lo2025plant,
  title     = {Plant Species-Specific Anomaly Detection Based on Electrophysiological Signals},
  author    = {Lo, Andy Desman and Furqon, Elvin Nur and Islam, Junaidul and Farady, Isack and
               Muchtar, Kahlil and Concepcion II, Ronnie and Lin, Chih-Yang},
  booktitle = {Asia Pacific Signal and Information Processing Association Annual Summit and Conference (APSIPA ASC)},
  year      = {2025}
}
```
