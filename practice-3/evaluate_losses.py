"""Единый MSE (FP32) для двух best.pt на собственном eval-датасете."""
import argparse
import json
from pathlib import Path

import torch
from inference import load_bc_policy
from train_cached import read_frames


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--eval-dir', default='dataset/eval')
    parser.add_argument('--output', default='results/common-eval-loss.json')
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    frames, targets = read_frames(args.eval_dir, device)
    metrics = {}
    for exp in ('bc_1k', 'bc_10k'):
        model = load_bc_policy(f'logs/{exp}/checkpoints/best.pt', device)
        losses = []
        with torch.no_grad():
            for images, actions in zip(frames.split(64), targets.split(64), strict=True):
                observations = images.permute(0, 3, 1, 2).float().div_(255.0)
                losses.append(torch.nn.functional.mse_loss(model(observations), actions).item())
        metrics[exp] = sum(losses) / len(losses)
        print(exp, metrics[exp])
    Path(args.output).write_text(json.dumps({'frames': len(frames), 'batch_size': 64, 'mse': metrics}, indent=2))


if __name__ == '__main__':
    main()
