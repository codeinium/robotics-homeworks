"""Проверка содержимого NPZ и визуализация камеры/действий эксперта."""
import argparse
from pathlib import Path

import imageio.v2 as iio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def visualize(path, output_dir):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with np.load(path) as data:
        obs = data['obs']
        actions = data['actions']
        dones = data['dones']
        success = int(data['success'])
    n = len(obs)
    assert obs.shape == (n, 84, 84, 3) and obs.dtype == np.uint8
    assert actions.shape == (n, 8) and actions.dtype == np.float32
    assert dones.shape == (n,) and dones[-1] == 1
    print(f'obs: {obs.shape}, {obs.dtype}')
    print(f'actions: {actions.shape}, {actions.dtype}')
    print(f'dones: {dones.shape}, {dones.dtype}; success: {success}')
    print(f'Actions range: [{actions.min():.3f}, {actions.max():.3f}]')

    frames = np.linspace(0, n - 1, 5, dtype=int)
    fig, axes = plt.subplots(1, len(frames), figsize=(10, 2.4), layout='constrained')
    for ax, idx in zip(axes, frames, strict=True):
        ax.imshow(obs[idx])
        ax.set_title(f'Шаг {idx}')
        ax.axis('off')
    fig.savefig(out / 'demo-frames.png', dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4), layout='constrained')
    for j in range(8):
        ax.plot(np.arange(n) / 20, actions[:, j], label=f'Сустав {j+1}' if j < 7 else 'Захват')
    ax.set(title='Записанные действия по шагам', xlabel='Время, с', ylabel='Нормализованное действие', ylim=(-1.1, 1.1))
    ax.grid(alpha=.2)
    ax.legend(ncol=4, fontsize=8)
    fig.savefig(out / 'demo-actions.png', dpi=150)
    plt.close(fig)

    iio.mimwrite(out / 'demo-camera.mp4', np.repeat(np.repeat(obs, 4, axis=1), 4, axis=2),
                 fps=20, codec='libx264', macro_block_size=1)
    np.savetxt(out / 'demo-actions.csv', np.column_stack([np.arange(n), actions]), delimiter=',',
               header='step,joint_1,joint_2,joint_3,joint_4,joint_5,joint_6,joint_7,gripper',
               comments='', fmt=['%d']+['%.8f']*8)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('episode', default='dataset/demo/episode_0000.npz', nargs='?')
    parser.add_argument('--output', default='results')
    args = parser.parse_args()
    visualize(args.episode, args.output)
