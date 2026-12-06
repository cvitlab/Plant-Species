"""Train the autoencoder on the normal (non-stimulus) segments of one species.

Usage: python train.py --train-dir Dataset/Edited_plant_split/Salvia/train --model-out models/Salvia.pth
Saves the best weights to --model-out and the anomaly threshold to the same name with .json.
"""
import argparse
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from common import (SEGMENT_SEC, Autoencoder, load_signal, normal_regions, read_markers,
                    shift_with_edge_pad, stimulus_pairs)

SHIFT_SEC = 1.0  # maximum random time shift for augmentation
EPOCHS = 500
PATIENCE = 20  # early stopping: epochs without a lower training loss
BATCH_SIZE = 16
LR = 1e-3
SEED = 0


def cut_segments(x, regions, seg_len):
    """All full, non-overlapping windows of seg_len samples inside the given regions."""
    return [x[i:i + seg_len] for s, e in regions for i in range(s, e - seg_len + 1, seg_len)]


def build_normal_segments(folder):
    """Normal windows from each recording and from one randomly shifted copy of it."""
    originals, shifted = [], []
    for wav in sorted(f for f in os.listdir(folder) if f.endswith('.wav')):
        txt_path = os.path.join(folder, wav.replace('.wav', '-events.txt'))
        if not os.path.exists(txt_path):
            continue
        sr, x = load_signal(os.path.join(folder, wav))
        seg_len = int(SEGMENT_SEC * sr)
        stim = [(int(s * sr), int(e * sr)) for s, e in stimulus_pairs(read_markers(txt_path))]
        originals += cut_segments(x, normal_regions(stim, len(x)), seg_len)

        max_shift = int(SHIFT_SEC * sr)
        shift = random.randint(-max_shift, max_shift)
        x_shift = shift_with_edge_pad(x, shift)
        clip = lambda i: max(0, min(len(x_shift) - 1, i + shift))
        stim_shift = [(clip(s), clip(e)) for s, e in stim]
        shifted += cut_segments(x_shift, normal_regions(stim_shift, len(x_shift)), seg_len)

    print(f'Normal segments: {len(originals) + len(shifted)} '
          f'(original {len(originals)}, shifted {len(shifted)})')
    return np.array(originals + shifted, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--train-dir', required=True)
    parser.add_argument('--model-out', required=True)
    args = parser.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    segments = torch.from_numpy(build_normal_segments(args.train_dir))
    loader = DataLoader(TensorDataset(segments), batch_size=BATCH_SIZE, shuffle=True)
    model = Autoencoder(segments.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.L1Loss()
    os.makedirs(os.path.dirname(args.model_out) or '.', exist_ok=True)

    best_loss, no_improve = float('inf'), 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        for (x,) in loader:
            x = x.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(x), x)
            loss.backward()
            optimizer.step()
            total += loss.item() * x.size(0)
        avg = total / len(segments)
        if avg < best_loss:
            best_loss, no_improve = avg, 0
            torch.save(model.state_dict(), args.model_out)
        else:
            no_improve += 1
        print(f'Epoch {epoch}/{EPOCHS}  loss {avg:.6f}  best {best_loss:.6f}')
        if no_improve >= PATIENCE:
            print(f'Early stopping at epoch {epoch}')
            break

    # Threshold = mean + 3 std of the per-segment MSE of the saved (best) model on its training data.
    model.load_state_dict(torch.load(args.model_out, map_location=device))
    model.eval()
    with torch.no_grad():
        errors = torch.cat([((model(x.to(device)) - x.to(device)) ** 2).mean(dim=1).cpu()
                            for (x,) in DataLoader(TensorDataset(segments), batch_size=256)]).numpy()
    threshold = float(np.mean(errors) + 3 * np.std(errors))
    with open(os.path.splitext(args.model_out)[0] + '.json', 'w') as f:
        json.dump({'threshold': threshold}, f)
    print(f'Best loss {best_loss:.4f}, anomaly threshold {threshold:.6f}')


if __name__ == '__main__':
    main()
