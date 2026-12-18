"""Ручное управление точкой захвата на Mac через терминал и кадры MuJoCo.

Команды оператора задают только положение кисти и открытие/закрытие захвата.
Из ScriptedExpert используется геометрический IK, а не алгоритм выбора цели.
Эпизод сохраняется в учебном NPZ только после физического успеха в среде.
"""
import argparse
import json
from pathlib import Path
import time

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from env import PandaPickCubeEnv
from expert_scripted import ScriptedExpert
from teleop import save_npz_episode


def main(seed, output):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    env = PandaPickCubeEnv()
    renderer = mujoco.renderer.Renderer(env.model, width=640, height=440)
    top = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(env.model, top)
    top.lookat[:] = [0.45, 0.0, 0.42]
    top.azimuth = 90
    top.elevation = -89.9
    top.distance = 1.15
    side = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(env.model, side)
    side.lookat[:] = [0.35, 0, 0.45]
    side.azimuth = 125
    side.elevation = -22
    side.distance = 1.6
    obs = env.reset(seed=seed)
    solver = ScriptedExpert(env)
    goal = solver._grasp_point().copy()
    open_gripper = True
    observations, actions, commands = [], [], []
    start = time.monotonic()

    def snapshot():
        images = []
        for camera in (top, side):
            renderer.update_scene(env.data, camera=camera)
            images.append(Image.fromarray(renderer.render()))
        canvas = Image.new('RGB', (1280, 480), (20, 25, 30))
        canvas.paste(images[0], (0, 30))
        canvas.paste(images[1], (640, 30))
        draw = ImageDraw.Draw(canvas)
        draw.text((10, 10), 'Top view | X right, Y up', fill='white')
        draw.text((650, 10), 'Side view | green cube, red target', fill='white')
        canvas.save(out / 'manual-current.png')
        print('Gripper:', np.round(solver._grasp_point(), 4), '| desired:', np.round(goal, 4),
              '| open:', open_gripper, '| steps:', len(actions), flush=True)

    try:
        print('Commands: move X Y Z [steps]; open [steps]; close [steps]; wait [steps]; quit', flush=True)
        snapshot()
        while True:
            raw = input('teleop> ').strip()
            parts = raw.split()
            if not parts:
                continue
            if parts[0] == 'quit':
                break
            if parts[0] == 'move':
                goal[:] = [float(v) for v in parts[1:4]]
                steps = int(parts[4]) if len(parts) > 4 else 20
            elif parts[0] in ('open', 'close', 'wait'):
                if parts[0] != 'wait':
                    open_gripper = parts[0] == 'open'
                steps = int(parts[1]) if len(parts) > 1 else 12
            else:
                print('Unknown command')
                continue
            commands.append({'command': raw, 'start_step': len(actions), 'elapsed_seconds': round(time.monotonic()-start, 2)})
            for _ in range(steps):
                action = np.empty(8, dtype=np.float32)
                action[:7] = solver._ik_delta(goal, gain=2.0)
                action[7] = 1.0 if open_gripper else -1.0
                observations.append(obs)
                actions.append(action)
                obs, success, done = env.step(action)
                if done:
                    break
            snapshot()
            if done:
                print('Success:', success, '| physical diagnostic:', env.get_rollout_diagnostic(), flush=True)
                if success:
                    save_npz_episode(str(out), observations, actions, success)
                (out / 'manual-session.json').write_text(json.dumps({'seed': seed, 'success': bool(success),
                    'steps': len(actions), 'elapsed_seconds': time.monotonic()-start, 'commands': commands}, indent=2))
                break
    finally:
        renderer.close()
        env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--save_dir', default='dataset/manual')
    args = parser.parse_args()
    main(args.seed, args.save_dir)
