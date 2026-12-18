"""Извлечь из официального архива Практики 3 большой набор и модель bc_10k."""
import argparse
import io
import json
from pathlib import Path
import shutil
import zipfile


def extract_nested(outer, member, target):
    with outer.open(member) as source, io.BytesIO(source.read()) as buffer:
        with zipfile.ZipFile(buffer) as archive:
            archive.extractall(target)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('archive', help='practice3-pr-files.zip с Яндекс Диска')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    dataset = root / 'dataset/train_10k'
    logs = root / 'logs/bc_10k'
    ckpt = logs / 'checkpoints'
    if dataset.exists() or logs.exists():
        raise FileExistsError('dataset/train_10k или logs/bc_10k уже существуют')
    ckpt.mkdir(parents=True)
    prefix = 'practice3-pr-files/'
    with zipfile.ZipFile(args.archive) as source:
        extract_nested(source, prefix + 'datasets/train_10k.zip', dataset)
        extract_nested(source, prefix + 'checkpoints/bc_10k/tb_logs.zip', logs)
        for name in ('best.pt', 'last.pt'):
            with source.open(prefix + 'checkpoints/bc_10k/' + name) as src, (ckpt / name).open('wb') as dst:
                shutil.copyfileobj(src, dst)
    info = json.loads((dataset / 'meta/info.json').read_text())
    if info['codebase_version'] != 'v3.0' or info['total_episodes'] != 10_000:
        raise ValueError('Неверные метаданные train_10k')
    print(f"Loaded {info['total_episodes']} episodes, {info['total_frames']} frames")


if __name__ == '__main__':
    main()
