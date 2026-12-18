"""Check grasp geometry and lift goals without starting Isaac Sim."""

from __future__ import annotations

import ast
import math
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

torch = pytest.importorskip("torch")


def load_state_machine():
    path = Path(__file__).resolve().parents[1] / "packages/simulator/src/simulator/datagen/state_machine/cup_stacking.py"
    tree = ast.parse(path.read_text())
    # Keep the real class and numerical helpers; replace only the simulator base.
    tree.body = [node for node in tree.body if not isinstance(node, (ast.Import, ast.ImportFrom))
                 or isinstance(node, ast.ImportFrom) and node.module == "__future__"]
    namespace = {"torch": torch, "math": math, "StateMachineBase": object}
    exec(compile(tree, str(path), "exec"), namespace)
    return namespace["CupStackingStateMachine"]


def test_closing_holds_approach_height_instead_of_diving_into_cup():
    sm = load_state_machine()()
    blue = torch.tensor([[8.83, 6.55, 0.9666], [8.92, 6.53, 0.9666]])
    original = blue.clone()
    approach, open_command = sm._phase_approach_blue(blue, 2, "cpu")
    grasp, close_command = sm._phase_grasp_blue(blue, 2, "cpu")
    torch.testing.assert_close(grasp, approach)
    torch.testing.assert_close(grasp[:, 2] - blue[:, 2], torch.full((2,), 0.08))
    assert (open_command == 1).all() and (close_command == -1).all()
    torch.testing.assert_close(blue, original)


def test_grasp_pose_stays_fixed_when_fingers_nudge_the_cup():
    sm = load_state_machine()()
    blue = torch.tensor([[8.83, 6.55, 0.9666]])
    approach, _ = sm._phase_approach_blue(blue, 1, "cpu")
    expected = approach.clone()
    blue += torch.tensor([[0.015, -0.02, 0.004]])
    grasp, _ = sm._phase_grasp_blue(blue, 1, "cpu")
    torch.testing.assert_close(grasp, expected)


def test_lift_goal_does_not_follow_rising_cup_and_is_cleared_on_reset():
    sm = load_state_machine()()
    blue = torch.tensor([[8.83, 6.55, 0.9666]])
    target, _ = sm._phase_lift_blue(blue, 1, "cpu")
    expected = target.clone()
    blue += torch.tensor([[0.02, 0.01, 0.12]])
    later_target, _ = sm._phase_lift_blue(blue, 1, "cpu")
    torch.testing.assert_close(later_target, expected)
    sm.reset()
    new_target, _ = sm._phase_lift_blue(blue, 1, "cpu")
    torch.testing.assert_close(new_target[:, 2], blue[:, 2] + 0.25)


def test_placement_accounts_for_hand_to_held_cup_offset():
    sm = load_state_machine()()
    pink = torch.tensor([[9.1, 6.48, 0.9640]])
    hand, command = sm._phase_lower_to_release(pink, 1, "cpu")
    held_blue = hand.clone()
    held_blue[:, 2] -= 0.08
    torch.testing.assert_close(held_blue[:, 2] - pink[:, 2], torch.tensor([0.10]))
    assert (command == -1).all()


def test_complete_timeline_fits_twenty_second_evaluation_window():
    sm = load_state_machine()()
    assert sum(sm._events_dt) <= sm.MAX_STEPS <= 20 * 60
    for _ in range(sum(sm._events_dt) - 1):
        sm.advance()
    assert not sm.is_episode_done
    sm.advance()
    assert sm.is_episode_done


def test_waypoint_motion_is_smooth_bounded_and_has_a_settling_period():
    sm = load_state_machine()()
    sm._event = 4
    sm._phase_start_pos_w = torch.tensor([[8.83, 6.55, 1.2]])
    target = torch.tensor([[9.10, 6.40, 1.21]])
    positions = []
    for step in range(sm._events_dt[4]):
        sm._step_count = step
        positions.append(sm._smooth_phase_target(target))
    positions = torch.stack(positions)
    progress = (positions - sm._phase_start_pos_w) / (target - sm._phase_start_pos_w)
    assert (progress >= -1e-5).all() and (progress <= 1.00001).all()
    assert (progress[1:] - progress[:-1] >= -1e-5).all()
    assert float(torch.linalg.vector_norm(positions[0] - sm._phase_start_pos_w)) < 1e-4
    for pos in positions[int(0.65 * sm._events_dt[4]):]:
        torch.testing.assert_close(pos, target)


def test_actual_grasp_offset_is_compensated_and_placement_does_not_chase_cup():
    sm = load_state_machine()()
    pink = torch.tensor([[9.1, 6.48, 0.964]])
    sm._hand_cup_offset_w = torch.tensor([[0.012, -0.008, 0.107]])
    target, _ = sm._phase_lower_to_release(pink, 1, "cpu")
    expected = pink.clone()
    expected[:, 2] += 0.10
    torch.testing.assert_close(target - sm._hand_cup_offset_w, expected)
    original = target.clone()
    later, _ = sm._phase_lower_to_release(pink + 0.01, 1, "cpu")
    torch.testing.assert_close(later, original)


def test_release_holds_hand_still_then_retreats_vertically_with_open_fingers():
    sm = load_state_machine()()
    pink = torch.tensor([[9.1, 6.48, 0.964]])
    sm._phase_start_pos_w = torch.tensor([[9.11, 6.47, 1.16]])
    release, command = sm._phase_release(pink, 1, "cpu")
    torch.testing.assert_close(release, sm._phase_start_pos_w)
    assert (command == 1).all()
    retreat, command = sm._phase_lift_away(pink, 1, "cpu")
    torch.testing.assert_close(retreat[:, :2], release[:, :2])
    assert (retreat[:, 2] > release[:, 2]).all() and (command == 1).all()


def test_reset_clears_grasp_and_motion_state_between_episodes():
    sm = load_state_machine()()
    sm._grasp_target(torch.tensor([[8.83, 6.55, 0.9666]]))
    sm._phase_start_pos_w = torch.ones(1, 3)
    sm._hand_cup_offset_w = torch.ones(1, 3)
    sm._motion_phase = 4
    sm.reset()
    assert sm._blue_grasp_target_w is None
    assert sm._phase_start_pos_w is None
    assert sm._hand_cup_offset_w is None
    assert sm._motion_phase == -1


def test_placement_refreshes_grasp_offset_after_transfer_then_freezes_goal():
    sm = load_state_machine()()
    hand = torch.tensor([[9.11, 6.47, 1.21]])
    blue = torch.tensor([[9.10, 6.48, 1.13]])
    pink = torch.tensor([[9.10, 6.48, 0.964]])
    robot = NS(data=NS(root_quat_w=torch.tensor([[1., 0., 0., 0.]])))
    env = NS(device="cpu", num_envs=1, scene={
        "robot": robot, "blue_cup": NS(data=NS(root_pos_w=blue)),
        "pink_cup": NS(data=NS(root_pos_w=pink)),
    })
    sm._ee_pos_w = lambda robot: hand
    sm._gripper_down_quat_w = lambda *args: torch.tensor([[0., 1., 0., 0.]])
    sm._joint_position_franka_action = lambda env, pos, quat, grip: pos
    sm._event = 5
    sm._motion_phase = 4
    sm._hand_cup_offset_w = torch.tensor([[0., 0., 0.12]])
    sm.get_action(env)
    torch.testing.assert_close(sm._hand_cup_offset_w, hand - blue)
    expected_cup = pink.clone()
    expected_cup[:, 2] += 0.10
    torch.testing.assert_close(sm._pink_stack_target_w - sm._hand_cup_offset_w, expected_cup)
    target = sm._pink_stack_target_w.clone()
    blue[:, 2] -= 0.005
    sm._step_count += 1
    sm.get_action(env)
    torch.testing.assert_close(sm._pink_stack_target_w, target)
