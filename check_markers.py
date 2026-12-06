"""Report recordings with missing, single-ID or multi-pair marker files.

Usage: python check_markers.py <folder with .wav and marker .txt files>
"""
import argparse
import os

from common import read_markers


def find_marker(folder, wav):
    """Marker file for a recording: '<name>-events.txt' or '<name>.txt', else None."""
    base = os.path.splitext(wav)[0]
    for name in (base + '-events.txt', base + '.txt'):
        if os.path.exists(os.path.join(folder, name)):
            return os.path.join(folder, name)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('folder')
    folder = parser.parse_args().folder

    wav_files = sorted(f for f in os.listdir(folder) if f.endswith('.wav'))
    missing, single_id, multi_pair = [], [], []
    for wav in wav_files:
        path = find_marker(folder, wav)
        if path is None:
            missing.append(wav)
            print(f'Missing marker file: {wav}')
            continue
        ids = [m_id for m_id, _ in read_markers(path)]
        if len(set(ids)) == 1:
            single_id.append(wav)
            print(f'Only 1 marker ID ({ids[0]}): {wav}')
        if ids.count(1) > 1 and ids.count(2) > 1:
            multi_pair.append(wav)
            print(f'Multiple pairs ({ids.count(1)} x ID 1, {ids.count(2)} x ID 2): {wav}')

    print(f'\nRecordings: {len(wav_files)}')
    print(f'Without marker file: {len(missing)}')
    print(f'With only 1 marker ID: {len(single_id)}')
    print(f'With more than one (1, 2) pair: {len(multi_pair)}')


if __name__ == '__main__':
    main()
