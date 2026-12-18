"""BC-обучение из тех же LeRobot v3-данных с однократным декодированием видео.

Видеокадры декодируются по порядку, кэшируются в uint8 и перемешиваются вместе
с соответствующими действиями. Модель, MSE, Adam и формат логов совпадают
с учебным train_bc.py. CUDA AMP ускоряет прямой/обратный проход на T4.
"""
import argparse
import json
from pathlib import Path
import time

import av
import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.tensorboard import SummaryWriter

from model import BCPolicy
from train_bc import EpisodeDataset, train_step


def read_frames(root, device):
    root = Path(root)
    info = json.loads((root / 'meta/info.json').read_text())
    count = info['total_frames']
    images = np.empty((count, 84, 84, 3), dtype=np.uint8)
    cursor = 0
    for path in sorted(root.glob('videos/observation.images.front/chunk-*/file-*.mp4')):
        with av.open(str(path)) as video:
            for frame in video.decode(video=0):
                if cursor >= count:
                    raise ValueError(f'{root}: excess frames')
                images[cursor] = frame.to_ndarray(format='rgb24')
                cursor += 1
    if cursor != count:
        raise ValueError(f'{root}: decoded {cursor} video frames, expected {count}')
    tables = [pq.read_table(p, columns=['index', 'action']) for p in
              sorted(root.glob('data/chunk-*/file-*.parquet'))]
    indices = np.concatenate([t['index'].to_numpy() for t in tables])
    actions = np.concatenate([np.asarray(t['action'].to_pylist(), dtype=np.float32) for t in tables])
    if not np.array_equal(indices, np.arange(count)) or actions.shape != (count, 8):
        raise ValueError(f'{root}: actions and video frames are not aligned')

    # Compare cached frames/actions with the reference reader at several indices.
    reference = EpisodeDataset(str(root))
    for i in np.linspace(0, count - 1, 5, dtype=int):
        image, action = reference[int(i)]
        cached = torch.from_numpy(images[i]).permute(2, 0, 1).float() / 255.0
        torch.testing.assert_close(action, torch.from_numpy(actions[i]), rtol=0, atol=1e-6)
        if (cached - image).abs().mean().item() > 0.015:
            raise ValueError(f'{root}: frame {i} differs from the reference decoder')
    print(f'{root}: {info["total_episodes"]} episodes, {count} paired frames', flush=True)
    return torch.from_numpy(images).to(device), torch.from_numpy(actions).to(device)


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    amp = device.type == 'cuda' and not args.fp32
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
    print('Device:', device, '| AMP:', amp, flush=True)
    train_x, train_y = read_frames(args.train_dir, device)
    eval_x, eval_y = read_frames(args.eval_dir, device)
    model = BCPolicy().to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, fused=device.type == 'cuda')
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    log_dir = Path('logs') / args.exp_name
    ckpt_dir = log_dir / 'checkpoints'
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(log_dir))
    best_loss = float('inf')
    best_epoch = 0
    history = []

    def to_image_batch(images):
        return images.permute(0, 3, 1, 2).float().div_(255.0)

    def checkpoint(epoch, train_loss, eval_loss, filename):
        torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'train_loss': train_loss, 'eval_loss': eval_loss}, ckpt_dir / filename)

    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        order = torch.randperm(len(train_x), device=device)
        order = order[:len(order) // args.batch_size * args.batch_size]
        total = torch.zeros((), device=device)
        n = len(order) // args.batch_size
        for index in order.split(args.batch_size):
            images = to_image_batch(train_x[index])
            actions = train_y[index]
            if amp:
                optimizer.zero_grad()
                with torch.autocast('cuda', dtype=torch.float16):
                    prediction = model(images)
                    loss = torch.nn.functional.mse_loss(prediction, actions)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                total += loss.detach()
            else:
                total += train_step(model, optimizer, images, actions)
        train_loss = total.item() / n
        model.eval()
        eval_total = torch.zeros((), device=device)
        eval_batches = 0
        with torch.no_grad():
            for images, actions in zip(eval_x.split(args.batch_size), eval_y.split(args.batch_size), strict=True):
                with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
                    loss = torch.nn.functional.mse_loss(model(to_image_batch(images)), actions)
                eval_total += loss
                eval_batches += 1
        eval_loss = eval_total.item() / eval_batches
        writer.add_scalar('train/loss', train_loss, epoch)
        writer.add_scalar('eval/loss', eval_loss, epoch)
        if eval_loss < best_loss:
            best_loss, best_epoch = eval_loss, epoch
            checkpoint(epoch, train_loss, eval_loss, 'best.pt')
        elapsed = time.perf_counter() - epoch_start
        history.append({'epoch': epoch, 'train_loss': train_loss, 'eval_loss': eval_loss, 'seconds': elapsed})
        (log_dir / 'history.json').write_text(json.dumps(history, indent=2))
        if epoch % 10 == 0 or epoch == args.epochs:
            checkpoint(epoch, train_loss, eval_loss, 'last.pt')
        print(f'Epoch {epoch:3d}/{args.epochs} | train_loss: {train_loss:.6f} | eval_loss: {eval_loss:.6f} | {elapsed:.1f}s', flush=True)
    writer.close()
    print(f'Best eval_loss={best_loss:.8f} epoch={best_epoch} | elapsed={time.perf_counter()-start:.1f}s', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_dir', required=True)
    parser.add_argument('--eval_dir', required=True)
    parser.add_argument('--exp_name', required=True)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--fp32', action='store_true')
    train(parser.parse_args())
