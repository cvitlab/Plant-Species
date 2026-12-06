"""Plot each raw recording with its stimulus regions (marker 1 to marker 2) shaded.

Usage: python plot_dataset.py <folder> [<folder> ...] --out figures/dataset
Each folder holds .wav files and '-events.txt' marker files; one PNG is saved per recording.
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from common import read_markers, read_wav, stimulus_pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('folders', nargs='+')
    parser.add_argument('--out', default='figures/dataset')
    args = parser.parse_args()

    for folder in args.folders:
        out_dir = os.path.join(args.out, os.path.basename(os.path.normpath(folder)))
        os.makedirs(out_dir, exist_ok=True)
        for wav in sorted(f for f in os.listdir(folder) if f.endswith('.wav')):
            marker_path = os.path.join(folder, wav.replace('.wav', '-events.txt'))
            pairs = stimulus_pairs(read_markers(marker_path)) if os.path.exists(marker_path) else []
            if not pairs:
                print(f'Skipping {wav}: no complete (1, 2) marker pair')
                continue

            sr, y = read_wav(os.path.join(folder, wav))
            t = np.arange(len(y)) / sr
            plt.figure(figsize=(10, 3))
            plt.plot(t, y, color='black', linewidth=0.8)
            for i, (start, end) in enumerate(pairs):
                plt.axvline(start, color='red', linestyle='--', alpha=0.8)
                plt.axvline(end, color='green', linestyle='--', alpha=0.8)
                plt.axvspan(start, end, color='orange', alpha=0.2, label='Stimulus region' if i == 0 else None)
            plt.xlabel('Time (s)')
            plt.ylabel('Amplitude')
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(out_dir, wav.replace('.wav', '.png')), dpi=150)
            plt.close()
        print(f'Saved plots for {folder} to {out_dir}')


if __name__ == '__main__':
    main()
