"""Оценка на единых seed и запись одного rollout в MP4 для отчёта."""
import argparse
import csv
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw

from env import PandaPickCubeEnv
from inference import load_bc_policy, load_rl_policy, run_episode_bc, run_episode_rl


class RecordingEnv(PandaPickCubeEnv):
    def start_video(self, path, label):
        self.video = imageio.get_writer(str(path), fps=20, codec='libx264', macro_block_size=1)
        self.label = label
        self.overview = mujoco.renderer.Renderer(self.model, width=480, height=360)
        self.camera = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(self.model, self.camera)
        self.camera.lookat[:] = [0.35, 0, 0.45]
        self.camera.distance = 1.65
        self.camera.azimuth = 125
        self.camera.elevation = -22

    def stop_video(self):
        if getattr(self, 'video', None) is not None:
            self.video.close()
            self.overview.close()
            self.video = None

    def save_frame(self, obs, success=False):
        if getattr(self, 'video', None) is None:
            return
        self.overview.update_scene(self.data, camera=self.camera)
        main = Image.fromarray(self.overview.render())
        wrist = Image.fromarray(obs).resize((336, 336), Image.Resampling.NEAREST)
        frame = Image.new('RGB', (816, 400), (20, 25, 30))
        frame.paste(main, (0, 32))
        frame.paste(wrist, (480, 32))
        draw = ImageDraw.Draw(frame)
        draw.text((10, 10), f'{self.label} | step {self._step_count} | {"SUCCESS" if success else "rollout"}', fill='white')
        draw.text((490, 380), 'Gripper camera / 84 x 84', fill='white')
        self.video.append_data(np.asarray(frame))

    def reset(self, seed=None):
        obs = super().reset(seed=seed)
        self.save_frame(obs)
        return obs

    def step(self, action):
        obs, success, done = super().step(action)
        self.save_frame(obs, success)
        return obs, success, done


def evaluate(args):
    torch.set_num_threads(1)
    if args.episode_seed is not None and args.episodes != 1:
        raise ValueError('--episode-seed requires --episodes 1')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if args.model == 'bc':
        policy = load_bc_policy(args.checkpoint, device)
        run = run_episode_bc
    else:
        policy = load_rl_policy(args.checkpoint, device)
        run = run_episode_rl
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    env = RecordingEnv()
    rng = np.random.RandomState(args.seed)
    successes = 0
    try:
        with (out / f'{args.label}-episodes.csv').open('w', newline='') as csvfile:
            fields = ['model', 'episode', 'seed', 'success', 'steps', 'diagnostic', 'max_cube_z', 'final_cube_z', 'target_distance']
            writer = csv.DictWriter(csvfile, fieldnames=fields)
            writer.writeheader()
            for i in range(args.episodes):
                seed = args.episode_seed if args.episode_seed is not None else int(rng.randint(0, 2**31))
                if i == 0:
                    env.start_video(out / f'{args.label}-seed{seed}.mp4', args.label)
                try:
                    success, steps = run(env, policy, device, seed)
                finally:
                    env.stop_video()
                cube = env.data.xpos[env._cube_body_id]
                target = env.model.body_pos[env._target_body_id]
                diagnostic = env.get_rollout_diagnostic()
                successes += int(success)
                writer.writerow(dict(model=args.label, episode=i+1, seed=seed, success=int(success), steps=steps,
                                     diagnostic=diagnostic, max_cube_z=float(env._max_cube_z), final_cube_z=float(cube[2]),
                                     target_distance=float(np.linalg.norm(cube-target))))
                csvfile.flush()
                print(f'{args.label} {i+1}/{args.episodes}: {diagnostic}, {steps} steps | SR {successes}/{i+1}', flush=True)
    finally:
        env.stop_video()
        env.close()
    print(f'Success rate: {successes}/{args.episodes} ({successes / args.episodes * 100:.1f}%)', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--model', choices=['rl', 'bc'], required=True)
    parser.add_argument('--label', required=True)
    parser.add_argument('--episodes', type=int, default=50)
    parser.add_argument('--seed', type=int, default=999)
    parser.add_argument('--episode-seed', type=int, help='Reproduce one specific rollout')
    parser.add_argument('--output', default='results')
    evaluate(parser.parse_args())
