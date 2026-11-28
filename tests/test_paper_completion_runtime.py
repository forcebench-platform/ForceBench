"""Execute production outcome hooks with measured-state fixtures, without Isaac.

These checks cover Appendix A boundaries and ensure the runtime (not just an
isolated outcome dictionary) supplies every required terminal-state predicate.
"""
import ast
import importlib
import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).parents[1]


def hook(task, name="evaluate_final_state_for"):
    spec = importlib.import_module(f"forcebench.tasks.{task}.spec")
    outcome = importlib.import_module(f"forcebench.tasks.{task}.outcome")
    path = ROOT / "forcebench" / "tasks" / task / "runtime.py"
    tree = ast.parse(path.read_text())
    method = next(n for cls in tree.body if isinstance(cls, ast.ClassDef)
                  for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
    ns = {**vars(spec), "math": math, "evaluate_report": outcome.evaluate_report}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), ns)
    return ns[name], spec.SPEC


def fixture(task, *, peak=None, direction=1, offset=1.0, opening=1.0,
            clearance=0.2, speed=0.0, crossed=True, visible=True, env_id=1):
    fn, spec = hook(task)
    if task == "faucet_force_turn":
        spec = replace(spec, easy_direction_sign=direction,
                       detent_center_magnitude_deg=25.0 if peak is None else peak)
        angle = direction * (spec.detent_center_magnitude_deg + offset)
        height = spec.closed_grasp_reference_height_m + clearance
    elif task == "faucet_turn":
        spec = replace(spec, detent_center_deg=25.0 if peak is None else peak)
        angle = spec.detent_center_deg + offset
        height = spec.closed_grasp_reference_height_m + clearance
    else:
        c = 75.0 if peak is None else peak
        spec = replace(spec, detent_center_deg=c, success_angle_deg=c + 0.5)
        angle = spec.success_angle_deg + offset
        height = 0.2 + clearance
    state = {"_ensure_batch_state": lambda n: None, "_episode_specs": [spec, spec],
             "_knob_positions_m": [(0.0, 0.0, 0.2)] * 2}
    for key, value in {
        "_last_angle_rad_batch": math.radians(angle),
        "_last_velocity_rad_s_batch": speed,
        "_last_effort_nm_batch": 0.0, "_last_resistance_nm_batch": 0.0,
        "_detent_crossed_batch": crossed,
        "_correct_direction_detent_crossed_batch": crossed,
        "_wrong_direction_detent_crossed_batch": False,
        "_positive_direction_attempted_batch": direction == 1,
        "_negative_direction_attempted_batch": direction == -1,
        "_water_visible_batch": visible, "_flame_visible_batch": visible,
    }.items():
        state[key] = [value, value]
    # Different environment measurements catch accidental evaluation of env 0.
    env = SimpleNamespace(num_envs=2,
        gripper_open_fraction_tensor=np.array([0.0, opening]),
        fingertip_midpoint_pos=np.array([[0.0, 0.0, -1.0], [0.0, 0.0, height]]))
    return fn(SimpleNamespace(**state), env, env_id)


@pytest.mark.parametrize("peak", [20.0, 23.7, 30.0])
@pytest.mark.parametrize("offset,expected", [(-0.001, False), (0, True),
                         (2.1, True), (2.101, False), (6.1, False)])
def test_faucet_turn_paper_window(peak, offset, expected):
    r = fixture("faucet_turn", peak=peak, offset=offset)
    assert r["success"] is expected
    assert r["outcome"]["source_success_consistent"]


@pytest.mark.parametrize("changes", [dict(opening=0.649), dict(clearance=0.089),
    dict(speed=0.01001), dict(speed=-0.01001), dict(crossed=False), dict(visible=False)])
def test_faucet_turn_requires_all_conditions_at_submission(changes):
    assert not fixture("faucet_turn", **changes)["success"]


def test_faucet_inclusive_release_clearance_and_speed():
    assert fixture("faucet_turn", opening=0.65, clearance=0.09, speed=-0.01)["success"]
    assert not fixture("faucet_turn", env_id=0)["success"]


@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("offset,expected", [(-0.001, False), (0, True), (10, True)])
def test_direction_final_lower_bound_and_prior_crossing(direction, offset, expected):
    assert fixture("faucet_force_turn", direction=direction, offset=offset)["success"] is expected
    assert not fixture("faucet_force_turn", direction=direction, offset=offset, crossed=False)["success"]


@pytest.mark.parametrize("changes", [dict(opening=0.649), dict(clearance=0.089),
    dict(speed=0.01001), dict(visible=False)])
def test_direction_preserves_completion_gates(changes):
    assert not fixture("faucet_force_turn", **changes)["success"]


@pytest.mark.parametrize("peak", [60.0, 75.0, 90.0])
@pytest.mark.parametrize("offset,expected", [(-3.001, False), (-3, True),
                                          (3, True), (3.001, False)])
def test_stove_turn_inclusive_three_degree_window(peak, offset, expected):
    assert fixture("stove_turn_on", peak=peak, offset=offset)["success"] is expected


@pytest.mark.parametrize("changes", [dict(opening=0.799), dict(clearance=0.029),
                                    dict(crossed=False), dict(visible=False)])
def test_stove_turn_requires_release_clearance_crossing_and_flame(changes):
    assert not fixture("stove_turn_on", **changes)["success"]


def test_stove_turn_has_no_angular_speed_gate():
    assert fixture("stove_turn_on", opening=0.8, clearance=0.03, speed=2.0)["success"]
    assert not fixture("stove_turn_on", env_id=0)["success"]


def drawer_fixture(opening, *, released=0.65, frames=15, broken=False, speed=0.0):
    fn, spec = hook("radmanso_drawer_sort_table")
    state = SimpleNamespace(
        _ensure_batch_state=lambda n: None, _sync_legacy_state=lambda: None,
        _selected_drawers=["middle"], _latch_broken_batch=[broken],
        _stable_target_frames_batch=[frames], _peak_resistance_n_batch=[spec.free_resistance_n],
        _success_open_m_batch=[0.08], _resistance_start_open_m_batch=[0.06],
        _breakaway_open_m_batch=[0.09], _breakaway_resistance_n_batch=[7.0],
        _peak_axial_pull_n_batch=[0.0], _max_opening_world_m_batch=[opening],
        _breakaway_frames=[None], _wrench_biases=[0.0], _frames_armed_batch=[0],
        drawer_position_m=lambda env, i: -opening,
        drawer_opening_world_m=lambda env, i: opening,
        drawer_velocity_world_mps=lambda env, i: speed, axial_pull_n=lambda env, i: 0.0)
    env = SimpleNamespace(num_envs=1, gripper_open_fraction_tensor=np.array([released]))
    return fn, state, env


@pytest.mark.parametrize("opening,expected", [(0.05999, False), (0.06, True),
                        (0.061, True), (0.08, True), (0.0825, True), (0.08251, False)])
def test_drawer_asymmetric_paper_window(opening, expected):
    fn, state, env = drawer_fixture(opening)
    assert fn(state, env, 0)["success"] is expected


@pytest.mark.parametrize("changes", [dict(released=0.649), dict(frames=14), dict(broken=True)])
def test_drawer_requires_release_stability_and_intact_latch(changes):
    fn, state, env = drawer_fixture(0.061, **changes)
    assert not fn(state, env, 0)["success"]


def test_drawer_stability_counter_uses_paper_window():
    fn, state, env = drawer_fixture(0.061, frames=0)
    control, _ = hook("radmanso_drawer_sort_table", "on_control_step")
    for _ in range(14):
        control(state, env)
    assert not fn(state, env, 0)["success"]
    control(state, env)
    assert fn(state, env, 0)["success"]
    state.drawer_velocity_world_mps = lambda env, i: 0.02
    control(state, env)
    assert not fn(state, env, 0)["success"]
    assert state._stable_target_frames_batch == [0]


def test_drawer_missing_measurements_cannot_pass():
    from forcebench.tasks.radmanso_drawer_sort_table.spec import SPEC, evaluate_final_state
    assert not evaluate_final_state(-SPEC.success_open_m)["success"]
    assert not evaluate_final_state(-SPEC.success_open_m, stable_frames=15)["success"]
    assert not evaluate_final_state(-SPEC.success_open_m, gripper_open_fraction=1.0)["success"]


@pytest.mark.parametrize("latched", [False, True])
def test_stove_press_retains_engaged_crossing_event_without_terminal_gates(latched):
    fn, spec = hook("stove_press_turn")
    state = SimpleNamespace(_ensure_batch_state=lambda n: None, _episode_specs=[spec])
    for key, value in {
        "_last_angle_rad_batch": 0.0, "_button_pressed_batch": False,
        "_correct_direction_detent_crossed_batch": latched,
        "_wrong_direction_detent_crossed_batch": False, "_mechanism_latched_batch": latched,
        "_last_press_position_m_batch": 0.0, "_last_angular_velocity_rad_s_batch": 1.0,
        "_last_turn_effort_nm_batch": 0.0, "_last_resistance_nm_batch": 0.0,
        "_positive_direction_attempted_batch": True, "_negative_direction_attempted_batch": False,
        "_flame_visible_batch": False,
    }.items():
        setattr(state, key, [value])
    assert fn(state, SimpleNamespace(num_envs=1), 0)["success"] is latched


def test_drawer_collector_releases_and_settles_before_final_scoring():
    path = ROOT / "scripts" / "expert" / "generate_parallel_radmanso.py"
    tree = ast.parse(path.read_text())
    run = next(n for cls in tree.body if isinstance(cls, ast.ClassDef)
               for n in cls.body if isinstance(n, ast.FunctionDef)
               if any(isinstance(c, ast.Constant) and c.value == "stop_and_hold"
                      for c in ast.walk(n)))
    start = next(i for i, n in enumerate(run.body)
                 if isinstance(n, ast.Expr) and any(
                     isinstance(c, ast.Constant) and c.value == "stop_and_hold"
                     for c in ast.walk(n)))
    end = next(i for i in range(start + 1, len(run.body))
               if isinstance(run.body[i], ast.Assign)
               and any(isinstance(t, ast.Name) and t.id == "reports"
                       for t in run.body[i].targets))
    from forcebench.tasks.radmanso_drawer_sort_table.spec import SPEC
    calls = []
    ns = {"self": SimpleNamespace(hold=lambda *args: calls.append(args)),
          "command": object(), "SPEC": SPEC}
    exec(compile(ast.Module(body=run.body[start:end], type_ignores=[]), str(path), "exec"), ns)
    assert [(c[1], c[2]) for c in calls] == [
        (0.0, "stop_and_hold"), (1.0, "release"), (1.0, "release_settle")]
    assert calls[-1][3] >= 15
    phases = next(n for n in tree.body if isinstance(n, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id == "PHASES" for t in n.targets))
    assert {"release", "release_settle"} <= set(ast.literal_eval(phases.value))
