"""Compare cup controllers in real PhysX without recording camera data.

Run in the simulator environment, e.g.:
python tests/sim/check_cup_stability.py --headless --seed 42 --trials 10
"""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--trials", type=int, default=10)
parser.add_argument("--collection-config", default="my_specs/collection/cup_v3_cell_0_2.json")
parser.add_argument("--controller-path")
parser.add_argument("--grasp-height", type=float)
parser.add_argument("--yaw-jitter", type=float)
parser.add_argument("--release-height", type=float)
parser.add_argument("--lower-steps", type=int)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(vars(args)).app

import gymnasium as gym
import torch
from isaaclab_tasks.utils import parse_env_cfg
import simulator.tasks  # noqa: F401
from simulator.datagen.state_machine.cup_stacking import CupStackingStateMachine

if args.controller_path:
    spec = importlib.util.spec_from_file_location("comparison_controller", args.controller_path)
    controller = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(controller)
    CupStackingStateMachine = controller.CupStackingStateMachine

controller_globals = CupStackingStateMachine._phase_approach_blue.__globals__
if args.grasp_height is not None:
    controller_globals["_GRASP_Z_OFFSET"] = args.grasp_height
if args.yaw_jitter is not None:
    controller_globals["_GRIPPER_DOWN_YAW_OFFSET_RANGE"] = (-args.yaw_jitter, args.yaw_jitter)
if args.release_height is not None:
    controller_globals["_RELEASE_Z_OFFSET"] = args.release_height

sys.path.insert(0, str(Path.cwd() / "scripts/datagen"))
from collection_config import apply_collection_config, load_collection_config

collection = load_collection_config(args.collection_config)
cfg = parse_env_cfg("HCIS-CupStacking-SingleArm-v0", device=args.device, num_envs=1)
cfg.use_teleop_device("keyboard")
cfg.seed = args.seed
success_term = cfg.terminations.success
cfg.terminations.success = None
cfg.terminations.time_out = None
cfg.recorders = None
cfg.scene.front = cfg.scene.wrist = None
cfg.observations.policy.front = cfg.observations.policy.wrist = None
apply_collection_config(cfg, collection)
env = gym.make("HCIS-CupStacking-SingleArm-v0", cfg=cfg).unwrapped
sm = CupStackingStateMachine()
if args.lower_steps is not None:
    sm._events_dt[5] = args.lower_steps
sm.setup(env)
results = []

with torch.inference_mode():
    for trial in range(args.trials):
        env.reset()
        sm.reset()
        blue, pink = env.scene["blue_cup"], env.scene["pink_cup"]
        initial_z = max_z = None
        initial_in_range = True
        steps = 0
        phases = {}
        support_pos = support_up = None
        support_shift_cm = support_tilt_deg = support_peak_speed = 0.0
        held_descent_peak_speed = 0.0
        while not sm.is_episode_done:
            phase = sm._event
            if phase >= 5 and support_pos is None:
                support_pos = pink.data.root_pos_w.clone()
                q = pink.data.root_quat_w[0]
                support_up = torch.stack((2*(q[1]*q[3]+q[0]*q[2]),
                                          2*(q[2]*q[3]-q[0]*q[1]),
                                          1-2*(q[1]**2+q[2]**2)))
            env.step(sm.get_action(env))
            steps += 1
            z = float(blue.data.root_pos_w[0, 2])
            if steps == 6:
                initial_z = max_z = z
                for name, axes in collection["object_position"].items():
                    pos = env.scene[name].data.root_pos_w[0] - env.scene.env_origins[0]
                    for i, axis in enumerate(("x", "y")):
                        initial_in_range &= axes[axis][0] <= float(pos[i]) <= axes[axis][1]
            if max_z is not None:
                max_z = max(max_z, z)
            if support_pos is not None:
                shift = torch.linalg.vector_norm((pink.data.root_pos_w-support_pos)[0,:2])
                support_shift_cm = max(support_shift_cm, float(shift)*100)
                q = pink.data.root_quat_w[0]
                up = torch.stack((2*(q[1]*q[3]+q[0]*q[2]),
                                  2*(q[2]*q[3]-q[0]*q[1]),
                                  1-2*(q[1]**2+q[2]**2)))
                tilt = torch.rad2deg(torch.acos(torch.clamp(torch.dot(up,support_up),-1,1)))
                support_tilt_deg = max(support_tilt_deg,float(tilt))
                support_peak_speed = max(support_peak_speed,float(torch.linalg.vector_norm(pink.data.root_lin_vel_w[0])))
                gap = float((blue.data.root_pos_w-pink.data.root_pos_w)[0,2])
                if phase == 5 and gap < 0.12:
                    held_descent_peak_speed = max(held_descent_peak_speed,-float(blue.data.root_lin_vel_w[0,2]))
            if sm._event in (0, 1, 2) and sm._step_count == sm._events_dt[sm._event] - 1:
                hand = sm._ee_pos_w(env.scene["robot"])
                desired = blue.data.root_pos_w.clone()
                desired[:, 2] += controller_globals["_GRASP_Z_OFFSET"]
                phases[str(sm._event)] = dict(
                    hand_minus_cup_cm=[round(float(v)*100, 3) for v in (hand-blue.data.root_pos_w)[0]],
                    hand_error_cm=round(float(torch.linalg.vector_norm(hand-desired))*100, 3),
                    finger_gap_cm=round(float(env.scene["robot"].data.joint_pos[0, -2:].sum())*100, 3),
                )
            sm.advance()
            if steps > 1200:
                raise RuntimeError("Controller exceeded the 20-second budget")
        delta = (blue.data.root_pos_w - pink.data.root_pos_w)[0]
        result = dict(
            trial=trial, seed=args.seed, steps=steps,
            max_lift_cm=round(100 * (max_z - initial_z), 3),
            delta_cm=[round(float(v) * 100, 3) for v in delta],
            initial_in_range=bool(initial_in_range),
            task_success=bool(success_term.func(env, **success_term.params)[0]),
            grasp_phases=phases,
            placement=dict(support_shift_cm=round(support_shift_cm,4),
                           support_tilt_deg=round(support_tilt_deg,3),
                           support_peak_speed_m_s=round(support_peak_speed,4),
                           held_descent_peak_speed_m_s=round(held_descent_peak_speed,4)),
        )
        results.append(result)
        print("CUP_RESULT " + json.dumps(result), flush=True)
summary = dict(seed=args.seed, attempts=len(results),
               lifted=sum(r["max_lift_cm"] >= 5 for r in results),
               succeeded=sum(r["task_success"] for r in results),
               accepted=sum(r["task_success"] and r["initial_in_range"] for r in results))
print("CUP_SUMMARY " + json.dumps(summary), flush=True)
env.close()
app.close()
os._exit(0)
