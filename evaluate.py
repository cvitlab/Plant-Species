"""Flag anomalous 3 s windows with a trained autoencoder and score them by IoU against the stimulus markers.

Usage: python evaluate.py --model models/Salvia.pth --data-dir Dataset/Edited_plant_split/Salvia --out figures/Salvia
--data-dir holds train/ and test/ folders; the threshold is read from the .json next to --model.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from common import SEGMENT_SEC, Autoencoder, load_signal, read_markers

SUCCESS_IOU = 0.5  # a recording counts as detected when IoU >= this


def evaluate_file(model, threshold, wav_path, txt_path):
    """Return (iou, plot data) for one recording, or None if its marker file has no 1 or 2."""
    sr, x = load_signal(wav_path)
    # shortcut: keeps only the last marker 1 and last marker 2, as in the paper runs;
    # recordings with several stimuli need stimulus_pairs() here instead.
    markers = dict(read_markers(txt_path))
    if 1 not in markers or 2 not in markers:
        return None

    seg_len = int(SEGMENT_SEC * sr)
    n_seg = len(x) // seg_len
    trimmed = x[:n_seg * seg_len]
    segments = trimmed.reshape(n_seg, seg_len)
    with torch.no_grad():
        recon = model(torch.from_numpy(segments).float()).numpy()
    errors = np.mean((segments - recon) ** 2, axis=1)  # per-window MSE, same score as the threshold

    pred = np.repeat(errors > threshold, seg_len)
    gt = np.zeros(len(trimmed), dtype=bool)
    start = max(0, min(len(trimmed) - 1, int(markers[1] * sr)))
    end = max(0, min(len(trimmed) - 1, int(markers[2] * sr)))
    gt[start:end] = True
    iou = np.sum(pred & gt) / (np.sum(pred | gt) + 1e-8)
    return iou, (sr, trimmed, pred, gt, errors)


def save_plot(path, threshold, sr, trimmed, pred, gt, errors):
    """Signal with detected and ground-truth regions on top, per-window error below."""
    t = np.arange(len(trimmed)) / sr
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 6), sharex=True,
                                   gridspec_kw={'height_ratios': [2, 1]})
    ax1.plot(t, trimmed, label='Plant signal')
    ax1.fill_between(t, trimmed.min(), trimmed.max(), where=pred, color='red', alpha=0.2, label='Detected anomaly')
    ax1.fill_between(t, trimmed.min(), trimmed.max(), where=gt, color='green', alpha=0.2, label='Ground truth')
    ax1.set_ylabel('Normalized amplitude')
    ax1.legend(loc='upper left')
    ax2.bar(np.arange(len(errors)) * SEGMENT_SEC, errors, width=SEGMENT_SEC, align='edge',
            label='Reconstruction error (MSE)')
    ax2.axhline(threshold, color='red', linestyle='--', label='Threshold')
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('MSE')
    ax2.set_xlim(t[0], t[-1])
    ax2.legend(loc='upper left')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--model', required=True)
    parser.add_argument('--data-dir', required=True)
    parser.add_argument('--out', default=None, help='folder for per-recording plots (none if omitted)')
    args = parser.parse_args()

    with open(os.path.splitext(args.model)[0] + '.json') as f:
        threshold = json.load(f)['threshold']
    state = torch.load(args.model, map_location='cpu')
    model = Autoencoder(state['encoder.0.weight'].shape[1])
    model.load_state_dict(state)
    model.eval()
    print(f'Threshold: {threshold:.6f}')

    ious = {}
    for split in ('train', 'test'):
        folder = os.path.join(args.data_dir, split)
        ious[split] = []
        for wav in sorted(f for f in os.listdir(folder) if f.endswith('.wav')):
            txt_path = os.path.join(folder, wav.replace('.wav', '-events.txt'))
            result = evaluate_file(model, threshold, os.path.join(folder, wav), txt_path) \
                if os.path.exists(txt_path) else None
            if result is None:
                print(f'Skipping {wav}: no valid marker file')
                continue
            iou, plot_data = result
            ious[split].append(iou)
            print(f'[{split}] {wav}  IoU {iou:.3f}')
            if args.out:
                os.makedirs(os.path.join(args.out, split), exist_ok=True)
                save_plot(os.path.join(args.out, split, wav.replace('.wav', '.png')), threshold, *plot_data)

    ious['train + test'] = ious['train'] + ious['test']
    for name, vals in ious.items():
        if vals:
            print(f'{name}: mean IoU {np.mean(vals):.3f}, '
                  f'IoU >= {SUCCESS_IOU}: {np.mean(np.array(vals) >= SUCCESS_IOU) * 100:.1f}% ({len(vals)} files)')


if __name__ == '__main__':
    main()
