"""Сводка и графики из реальных TensorBoard-событий и rollout-метрик."""
import collections
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def write_csv(path, rows):
    with path.open('w', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    root = Path(__file__).parent
    out = root / 'results'
    curves = []
    summary = []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout='constrained')
    colors = {'bc_1k': '#1976A5', 'bc_10k': '#CB6B29'}
    for exp in ('bc_1k', 'bc_10k'):
        accumulator = EventAccumulator(str(root / 'logs' / exp))
        accumulator.Reload()
        train = {v.step: v.value for v in accumulator.Scalars('train/loss')}
        eval_ = {v.step: v.value for v in accumulator.Scalars('eval/loss')}
        if set(train) != set(range(1, 101)) or set(eval_) != set(train):
            raise ValueError(f'{exp}: expected 100 complete epochs')
        best = min(eval_, key=eval_.get)
        summary.append({'model': exp, 'final_train_loss': train[100], 'final_eval_loss': eval_[100],
                        'best_eval_loss': eval_[best], 'best_epoch': best})
        curves += [{'model': exp, 'epoch': step, 'train_loss': train[step], 'eval_loss': eval_[step]} for step in sorted(train)]
        for ax, values in ((axes[0], train), (axes[1], eval_)):
            ax.plot(list(values), list(values.values()), label=exp, color=colors[exp], linewidth=1.6)
        axes[1].scatter(best, eval_[best], color=colors[exp], zorder=3)
    for axis, title in zip(axes, ('Train loss', 'Eval loss'), strict=True):
        axis.set(xlabel='Эпоха', ylabel='MSE', title=title, xlim=(1,100))
        axis.grid(alpha=.22)
        axis.legend(frameon=False)
    fig.savefig(out / 'training-curves.png', dpi=180)
    plt.close(fig)
    write_csv(out / 'training-curves.csv', curves)
    write_csv(out / 'training-summary.csv', summary)

    records = []
    outcomes = []
    seeds = None
    for label in ('rl-expert', 'bc-1k', 'bc-10k'):
        with (out / f'{label}-episodes.csv').open() as source:
            rows = list(csv.DictReader(source))
        if len(rows) != 50:
            raise ValueError(f'{label}: expected exactly 50 rollouts')
        current_seeds = [row['seed'] for row in rows]
        if seeds is not None and current_seeds != seeds:
            raise ValueError(f'{label}: rollout seeds differ')
        seeds = current_seeds
        records.extend(rows)
        counts = collections.Counter(row['diagnostic'] for row in rows)
        successes = sum(int(row['success']) for row in rows)
        assert counts['success'] == successes
        outcomes.append({'model': label, 'episodes': 50, 'successes': successes, 'sr': successes / 50,
                         'cube_not_lifted': counts['cube not lifted'], 'cube_dropped': counts['cube dropped after lift'],
                         'target_not_reached': counts['target not reached']})
    write_csv(out / 'rollout-episodes.csv', records)
    write_csv(out / 'rollout-summary.csv', outcomes)
    fig, ax = plt.subplots(figsize=(7.5, 3.8), layout='constrained')
    labels = ['RL-эксперт', 'BC · 1 000', 'BC · 10 000']
    heights = [row['sr'] * 100 for row in outcomes]
    bars = ax.bar(labels, heights, color=['#677785', colors['bc_1k'], colors['bc_10k']], width=.56)
    ax.bar_label(bars, labels=[f"{v['successes']}/50 ({h:.0f}%)" for v,h in zip(outcomes,heights)], padding=3)
    ax.set(ylabel='Success Rate, %', ylim=(0,110))
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y', alpha=.2)
    fig.savefig(out / 'success-rate.png', dpi=180)
    plt.close(fig)

    datasets = []
    for name in ('train_1k', 'train_10k', 'eval'):
        info = json.loads((root / 'dataset' / name / 'meta/info.json').read_text())
        datasets.append({'dataset': name, 'episodes': info['total_episodes'], 'frames': info['total_frames'],
                         'avg_frames': info['total_frames']/info['total_episodes'], 'fps': info['fps'],
                         'version': info['codebase_version']})
    write_csv(out / 'datasets.csv', datasets)
    print('Training:', summary)
    print('Rollouts:', outcomes)
    print('Datasets:', datasets)


if __name__ == '__main__':
    main()
