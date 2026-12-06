"""Shared signal loading, marker parsing and the autoencoder model."""
import numpy as np
import torch.nn as nn
from scipy.io import wavfile
from scipy.signal import detrend

SEGMENT_SEC = 3.0  # window length fed to the autoencoder


def read_wav(wav_path):
    """Return (sample_rate, first channel) of a WAV file."""
    sr, data = wavfile.read(wav_path)
    if data.ndim > 1:
        data = data[:, 0]
    return sr, data


def load_signal(wav_path):
    """Read a recording, remove its linear trend and scale it to zero mean, unit variance."""
    sr, data = read_wav(wav_path)
    data = detrend(data)
    return sr, (data - np.mean(data)) / np.std(data)


def read_markers(txt_path):
    """Return [(marker_id, time_sec), ...] from a Backyard Brains '-events.txt' file."""
    markers = []
    with open(txt_path, 'r') as f:
        for line in f:
            if line.strip() and line[0].isdigit():  # skips the '# Marker ID' header lines
                m_id, m_time = line.split(',')
                markers.append((int(m_id.strip()), float(m_time.strip())))
    return markers


def stimulus_pairs(markers):
    """Pair each marker 1 (stimulus start) with the next marker 2 (stimulus end)."""
    pairs, start = [], None
    for m_id, m_time in markers:
        if m_id == 1:
            start = m_time
        elif m_id == 2 and start is not None:
            pairs.append((start, m_time))
            start = None
    return pairs


def normal_regions(anomaly_regions, length):
    """Sample ranges that lie outside every (start, end) anomaly region."""
    regions, last_end = [], 0
    for start, end in anomaly_regions:
        if last_end < start:
            regions.append((last_end, start))
        last_end = end
    if last_end < length:
        regions.append((last_end, length))
    return regions


def shift_with_edge_pad(x, shift):
    """Shift x in time by `shift` samples and fill the gap with the edge value."""
    if shift > 0:
        return np.concatenate([np.full(shift, x[0]), x[:-shift]])
    if shift < 0:
        return np.concatenate([x[-shift:], np.full(-shift, x[-1])])
    return x


class Autoencoder(nn.Module):
    """Fully connected autoencoder: n -> 256 -> 64 -> 16 -> 64 -> 256 -> n."""

    def __init__(self, n):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n, 256), nn.ReLU(),
            nn.Linear(256, 64), nn.ReLU(),
            nn.Linear(64, 16), nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(16, 64), nn.ReLU(),
            nn.Linear(64, 256), nn.ReLU(),
            nn.Linear(256, n),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))
