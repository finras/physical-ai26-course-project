# Data Collection

This guide describes how demonstrations are recorded for a task. The
repository provides two data-collection methods, a scripted state machine and
keyboard teleoperation. Either one is used, with its parameters and the task
settings adjusted as needed, to record a LeRobot v3 dataset. The dataset is then
inspected and verified (step 3 of [Getting Started](getting_started.md)),
used for training ([LeRobot Training](lerobot_training.md)), and later
compared with rollout results.

> **Run on:** the simulator environment
> ([Getting Started §3.4](getting_started.md#34-launch-the-simulator)). Every
> recording command needs `--enable_cameras`, because the dataset contains
> camera images.

Every section starts with one of two labels:

- **Required**: something to do or follow.
- **Background**: an explanation that the required steps depend on. It
  contains no work items.

## 1. The two methods

**Background**

| | State machine | Keyboard teleoperation |
|---|---|---|
| Script | `scripts/datagen/generate.py` | `scripts/teleop.py` |
| Who controls the robot | A scripted controller, one per task, in `packages/simulator/src/simulator/datagen/state_machine/<task>.py` | A person, through `FrankaKeyboard` (`packages/simulator/src/simulator/devices/franka_keyboard.py`) |
| Which episodes are saved | Those that pass the state machine's `check_success` | Those that the operator marks with **N** |
| Display | GUI or `--headless` | GUI only |
| Typical use | Many episodes with consistent motion | Fewer episodes with human-like variation, or a task without a state machine |

Both scripts use the same robot and action setup as rollout
(`use_joint_position_actions()`, [section 4](#4-adjusting-the-collection)), and
both record with the repository's LeRobot recorder
([section 5](#5-the-recorder-and-the-dataset)).

The three predefined tasks:

| | Cup stacking | Cutlery arrangement | Toy blocks collection |
|---|---|---|---|
| Task id | `HCIS-CupStacking-SingleArm-v0` | `HCIS-CutleryArrangement-SingleArm-v0` | `HCIS-ToyBlocksCollection-SingleArm-v0` |
| Task configuration | [`cup_stacking_env_cfg.py`](../packages/simulator/src/simulator/tasks/cup_stacking/cup_stacking_env_cfg.py) | [`cutlery_arrangement_env_cfg.py`](../packages/simulator/src/simulator/tasks/cutlery_arrangement/cutlery_arrangement_env_cfg.py) | [`toy_blocks_collection_env_cfg.py`](../packages/simulator/src/simulator/tasks/toy_blocks_collection/toy_blocks_collection_env_cfg.py) |
| Scene objects | `blue_cup`, `pink_cup` | `plate`, `fork`, `knife` | `green_block`, `blue_block`, `red_block`, `storage_box` |
| Success check (`success` term) | Blue cup within 2 cm of the pink cup in x and in y, and 8–10 cm higher | Fork and knife each inside a 10 cm × 10 cm square centred 12 cm from the plate centre: fork at smaller x (the robot's left, the right side of the front image), knife at larger x | Every block inside the storage box footprint (0.296 m × 0.209 m) shrunk by 1 cm on each side, in the box's own frame, and 0–11 cm above the box bottom |
| Task text, objects referred to by name | `pick up the blue cup and place it on the pink cup.` | `place the fork on the left and the knife on the right of the plate.` | `pick up the bridge, the cylinder and the triangle and place them into the storage box.` |
| Task text, objects referred to by color | `pick up the blue object and place it on the pink object.` | `place the pink object on the left and the orange object on the right of the plate.` | `pick up the green object, the blue object and the red object and place them into the storage box.` |

Every reset moves the objects by a few centimetres, changes the intensity and
color temperature of the scene light `rect_light`, and picks how the
episode's task text refers to the objects: by name or by color
([section 4](#4-adjusting-the-collection)). The task text is built from the
configuration's `task_description_template` and the phrases in
`object_references`; the recording configurations use the name form 99% of the time and the color form 1%. The
success check looks only at the object positions at one moment; it does not
know whether the gripper still holds an object.

## 2. Record with the state machine

**Required** when the state machine is used.

```bash
python scripts/datagen/generate.py \
    --task HCIS-CupStacking-SingleArm-v0 \
    --num_demos 50 \
    --device cuda --enable_cameras --headless \
    --record --use_lerobot_recorder \
    --lerobot_dataset_repo_id ${HF_USER}/cup-stacking-demos
```

| Option | Meaning |
|---|---|
| `--task` | One of the three task ids. |
| `--num_demos` | Number of attempts, successful or not (required, at least 1). Counted over all environments and rounded up to whole rounds of `--num_envs`. |
| `--num_envs` | Environments simulated in parallel (default 1); see below. |
| `--record --use_lerobot_recorder --lerobot_dataset_repo_id ${HF_USER}/<repo_name>` | Record into `datasets/${HF_USER}/<repo_name>`. Without `--record`, the state machine runs and nothing is saved. |
| `--resume` | Append to an existing dataset with the same id. Its episodes count toward `--num_demos`. |
| `--seed` | Random seed of the environment; by default the current time. |
| `--headless` | Run without a window, which is faster. |

In each attempt, the state machine reads the object positions after the reset,
moves through its phases (for example hover, approach, grasp, lift, move,
lower, release), and judges the result with its own `check_success`. An
attempt is aborted when an object falls below the table. The script prints
`[Data Usage] <attempt>/<num_demos> success` or `fail` per attempt and the
list of successful attempts at the end. Not every attempt succeeds, so the
dataset usually has fewer episodes than `--num_demos`.

With `--num_envs N`, the N environments run one attempt each per round, side by
side in one scene, each with its own randomized object positions, light and
task wording. The state machine steps them together, and the round ends when
it has finished its phases (or when an object falls in any environment). Each
environment is then judged on its own: the round prints
`Round done: <k>/<N> envs succeeded` and records the k successful episodes.
More environments record faster until the GPU is full; each one renders its
own cameras.

### 2.1 Target cup-v3's two missing position cells

The comparison with `outputs/rollout/20261217-003718.jsonl` under
`my_specs/object_pose_eval.ttl` found two missing blue-cup cells. Their collection
settings are in `my_specs/collection/cup_v3_cell_0_2.json` and
`my_specs/collection/cup_v3_cell_1_2.json`. Coordinates below are absolute,
env-local metres. Sampling stays 5 mm inside each cell boundary to allow for
settling before the first recorded frame.

| Blue-cup cell | Collection x | Collection y | Target saved successes |
|---|---|---|---|
| `(0, 2)` | 8.805000–8.861667 | 6.518333–6.575000 | 5 |
| `(1, 2)` | 8.871667–8.928333 | 6.518333–6.575000 | 1 |

Pink-cup positions vary over x=9.005–9.195, y=6.385–6.575; the existing
minimum-distance reset event is preserved (0.11 m). Camera, robot, light and
action settings follow the recording task configuration.

From the repository root, in the **simulator shell** (the existing Isaac Lab
container, or `source scripts/sim_env.sh` if the host simulator is installed):

```bash
bash scripts/datagen/collect_cup_v3_gaps.sh
```

Use `--dry-run` to print both commands without starting the simulator. The
script sets `HF_LEROBOT_HOME` to this repository's `datasets/` and writes two
new local datasets: `HappyEvan/cup-v3-gap-0_2` and `HappyEvan/cup-v3-gap-1_2`.
Existing cup-v3 data is not modified. Run the same command again after an
interruption; existing cell datasets are resumed, and their saved episodes
count toward their respective targets. Resume only the same cell configuration
with the same cell dataset.

If the previous recording saved zero episodes, LeRobot cannot resume the
initialization-only directory and may instead query the Hub, producing
`Repository Not Found ... /refs` for this local dataset. After the previous
process has stopped, rerun the launcher: it preserves such an empty directory
as `<dataset>.empty-backup-<unique-id>` and starts a fresh local recording.
Datasets with saved episodes still use `--resume`. Conflicting recorded files
with zero episode counts cause an error and are left untouched. `--dry-run`
reports the planned backup without moving anything. No Hub repository or login
is required to create these local recordings.

For repeated motion failures, run `bash scripts/datagen/collect_cup_v3_gaps.sh --gui`
to watch the grasp, lift, transfer and release. Stop the previous process first.
Ctrl+C in the launcher's terminal stops the whole two-cell collection and
returns status 130 after the active recorder cleans up. It does not start the
next cell, even when the recorder itself exits with status 0 after cleanup.

`--collection_config` changes the generator's stopping rule: `target_successes`
is the target **total saved episodes**, including resumed episodes. Only
episodes that satisfy both the state machine and the task's success check
(cup task: absolute XY offsets ≤0.02 m and z difference 0.08–0.10 m), whose
first recorded positions are inside the configured ranges, are saved. The
count is checked after the reset hook exports the episode. This mode requires
`--record --use_lerobot_recorder --num_envs 1`.

Each attempt prints `[Collection check] env=0 state_machine=PASS
task_geometry=PASS initial_position=PASS`. A `FAIL` identifies the rejected
condition: the state machine's XY check, the task's stricter XY/Z check, or
the first recorded positions falling outside the requested collection ranges.
Inspect this line when attempts repeatedly fail; increasing the attempt limit
does not resolve a consistently failing condition.
`[Cup motion]` also reports the blue cup's maximum root-height increase from
the first recorded frame (`max_lift_cm`) and the final blue-minus-pink XYZ
offset (`final_delta_cm`). These are measurements, not an automatic failure
classification: use them with the visible motion to identify the failing phase.
For single-environment targeted collection, the failure line also reports
`rejected_by=state_machine,task_geometry,initial_position`, listing only the
checks that failed. A geometrically correct final stack can still be rejected
if its first recorded positions were outside the requested ranges.

The cup controller samples a grasp pose 8 cm above the settled blue cup's
root at approach entry and holds that pose while closing. Moving waypoints
use a smooth trajectory followed by a settling hold for the last 35% of each
phase. Transfer and placement compensate the measured hand-to-cup offset,
refreshing it after transfer before descending. The hand releases with the
blue cup's root 10 cm above the pink cup's root, a small clearance above the
natural seated height (about 9.2 cm), so gravity seats the cup after opening.
The descent takes 170 steps to reduce placement speed and allow settling.
The downward grasp heading is fixed per episode without random yaw jitter.
The hand stays still for 60 steps while opening, then retreats vertically.
The eight phases total 1160 control steps (19.33 simulated seconds at 60 Hz).
Record the controller version alongside a new dataset to track changes in
the demonstration motion.

Each invocation allows up to 200 attempts per cell (`--num_demos 200`), ending
early when the target is met. Failure to reach the target exits with an error;
the launcher stops there so an incomplete first cell is not reported as
complete. Successful episodes already written can be resumed. The two new
datasets must subsequently be merged with cup-v3 and reverified before training
on the combined data; collecting them alone does not update the cup-v3 store.

### 2.2 Merge the completed gap datasets into cup-v4

Wait for both collection processes to finish and close their dataset writers.
Run the following in the **general environment**, from the repository root:

```bash
# Optional: check saved counts, first-frame positions, media and compatible features.
bash scripts/build_cup_v4.sh --check-only

# Merge, ingest, verify and compare in sequence.
bash scripts/build_cup_v4.sh
```

The launcher selects an available Python with the required packages, trying
`.venv/bin/python`, then `python` and `python3` on PATH. This also supports the
Isaac Lab container, where `.venv` is mounted empty and Python is installed
system-wide. It imports the local verification package directly from this
checkout. Set `GENERAL_PYTHON=/path/to/python` to select a specific interpreter;
an invalid override fails rather than falling back. Check just the environment
with `bash scripts/build_cup_v4.sh --check-env`. Isaac Sim is not needed.
If the container reports missing `rdflib` and `pyshacl`, run:

```bash
bash scripts/setup_cup_v4_tools.sh
bash scripts/build_cup_v4.sh
```

The setup installs the pinned RDF tools and their dependencies into
`outputs/cup-v4-tools/site-packages`, which this launcher adds to its own
`PYTHONPATH`. It uses the existing interpreter and existing simulator libraries;
it does not install packages into the container's global Python or change its
NumPy, PyTorch or LeRobot. The setup requires package-download access; use
`bash scripts/setup_cup_v4_tools.sh --dry-run` to print the install command.

The sources are `datasets/HappyEvan/cup-v3`, `cup-v3-gap-0_2` and
`cup-v3-gap-1_2`; the new dataset is `datasets/HappyEvan/cup-v4`. At the minimum
collection targets, the expected total is **112 + 5 + 1 = 118 episodes**.

The merge refuses incomplete sources, fewer than 5/1 saved gap episodes, gap
episodes outside the configured ranges, incompatible features/FPS/robot types,
or an existing cup-v4 destination. LeRobot's `aggregate_datasets` remaps episode
and task indices and video timestamps. The new dataset is built in a temporary
directory, checked against the source episode/frame totals, and then moved to
cup-v4. Source datasets are retained. A `merge_manifest.json` records the
source order and counts. More than 5/1 valid gap episodes are all retained.

The exact store commands used by the launcher are:

```bash
.venv/bin/python scripts/store.py ingest --dataset datasets/HappyEvan/cup-v4

.venv/bin/python scripts/store.py verify \
    --store stores/cup-v4 --spec my_specs/object_pose_eval.ttl \
    --format text --json stores/cup-v4/verification.json

.venv/bin/python scripts/store.py compare \
    --store stores/cup-v4 --spec my_specs/object_pose_eval.ttl \
    --rollout-log outputs/rollout/20261217-003718.jsonl \
    --format text --json stores/cup-v4/comparison_20261217-003718.json
```

If cup-v4 has already been merged, rerun only the store workflow with
`bash scripts/build_cup_v4.sh --verify-only`. The launcher writes the comparison
even if verification finds missing coverage, then returns a nonzero exit status
if either step failed. Four existing out-of-area cup-v3 positions may still
produce warnings; this workflow does not use `--strict`.

With at least 5/1 in-range gap episodes, the expected blue-cup counts (rows in
ascending y, columns in ascending x) are `[[7,19,17],[9,18,23],[5,5,12]]`;
both cups should meet 9/9 cells and all 50 old rollout placements should be
covered on the object-position axis. These are expectations until the actual
merge and verification run.

The comparison will retain the **training-dataset mismatch warning**, because
the old rollout used a cup-v3-trained policy. It answers whether cup-v4 now
covers those old initial positions; it does not measure performance of a policy
trained on cup-v4. Retrain and run a fresh rollout for that measurement.

## 3. Record with keyboard teleoperation

**Required** when keyboard teleoperation is used.

```bash
python scripts/teleop.py \
    --task HCIS-CupStacking-SingleArm-v0 \
    --teleop_device keyboard \
    --device cuda --enable_cameras \
    --record --use_lerobot_recorder \
    --lerobot_dataset_repo_id ${HF_USER}/cup-stacking-teleop \
    --num_demos 20
```

| Option | Meaning |
|---|---|
| `--num_demos` | Stop after this many saved episodes; `0` (default) runs until Ctrl+C. |
| `--sensitivity` | Scale of the motion per key press (default 1.0). |
| `--record`, `--use_lerobot_recorder`, `--lerobot_dataset_repo_id`, `--resume`, `--seed` | As for the state machine. Recording needs `--num_envs 1` (the default): one operator drives one robot. |

The keys move a target pose for the hand; an inverse kinematics solver turns
it into joint targets. The script prints the key table at start, and the
Isaac Sim window needs the keyboard focus.

| Key | Action |
|---|---|
| B | Start control; recording of the episode starts here |
| W / S, A / D, J / K | Move the hand in +x / −x, +y / −y, +z / −z |
| H / L, U / I, Q / E | Roll, pitch, yaw (− / +) |
| C / M | Open / close the gripper |
| N | Save the episode and reset |
| R | Discard the episode and reset |

The script does not apply the task's success check: the operator presses **N**
only when the task is solved as defined in [section 1](#1-the-two-methods),
and **R** otherwise. After every reset, **B** starts control again.
Ctrl+C in the terminal ends the session and closes the dataset.

## 4. Adjusting the collection

**Required**

The collection can be adjusted to target the data needed, for example:

- the state machine's constants at the top of
  `packages/simulator/src/simulator/datagen/state_machine/<task>.py`
  (approach and lift heights, phase durations, grasp offsets, random jitter,
  success ranges);
- the task configuration: object randomization ranges, object start
  positions, or a stricter success check;
- the light ranges: `intensity_range` and `color_temperature_range` of the
  `randomize_light_conditions("rect_light", ...)` event in the task
  configuration (recording: intensity 4500–5500 and 5300–5900 K; the
  evaluation files use 2500–8000 and 3000–6500 K);
- how often the task text refers to the objects by color: `reference_weights`
  in the task configuration, for example `{"name": 0.5, "color": 0.5}`
  (recording: `{"name": 0.99, "color": 0.01}`; the evaluation files use
  `{"name": 0.5, "color": 0.5}`). One form is drawn per episode and used for
  every object. The phrases themselves are in `object_references`. Only the
  words change: the objects are never recolored;
- the teleoperation `--sensitivity`.

Rollout never uses the recording configuration. It builds the environment
from the evaluation file in `eval/`, and the final evaluation uses a private
evaluation configuration. A change therefore affects only the data, and it
should stay compatible with rollout in two ways.

**The rollout contract is best left unchanged.** These settings define what the
policy receives and sends
([Rollout §4](rollout.md#4-policy-input-and-output-contract)). Other keys or
shapes (cameras, action size) stop a policy from running in rollout; other
values of the remaining settings (control rate, gains, camera pose) usually
run, but the policy may perform much worse:

| Setting | Value | Defined in |
|---|---|---|
| Robot | Franka Panda, same joints and gripper | template |
| Action space | `use_joint_position_actions()`: 7 absolute joint targets + 1 gripper command | template |
| Joint gains | arm stiffness 80; damping 10 on every arm and gripper joint (`FRANKA_JOINT_DAMPING`), set in the actuator configs by `use_joint_position_actions()`, so state machine, teleoperation and rollout all run with it from the first step | template |
| Re-render on reset | `num_rerenders_on_reset = 5`, so the first frame after a reset is not the previous episode's | template |
| Control rate | `decimation = 1` (set by the template) with Isaac Lab's default `sim.dt = 1/60`, one action per `env.step()` | template |
| Cameras | exactly `front` and `wrist`, RGB, 640×480 | template (`front` pose per task) |
| Frame builder | `build_lerobot_frame`, unchanged keys and shapes | template |

"Template" is
[`single_arm_franka_cfg.py`](../packages/simulator/src/simulator/tasks/template/single_arm_franka_cfg.py).

**Other differences from the evaluation environment are deliberate.** Each one
is a distribution shift that the policy has to bridge. The task configuration
is compared with `eval/<task>_eval.py` for object start positions and
randomization ranges, light ranges, reference weights, robot start pose, `front` camera pose, success
check, and episode length. A wider randomization range than the evaluation
file usually helps, because the private evaluation uses other positions; a
narrower range, a moved camera, or a different robot start pose usually hurts.

## 5. The recorder and the dataset

**Background**

`--use_lerobot_recorder` attaches the repository's `LeRobotRecorderManager`
([`lerobot_recorder.py`](../packages/simulator/src/simulator/utils/lerobot_recorder.py)),
which writes the LeRobot v3 dataset. Without it, `--record` writes an HDF5
file that cannot be trained on or verified. The recorder extends LeIsaac's
recorder by the columns that [data verification](data_verification.md) reads:
the object positions, the lighting, and the object colors, and it writes each
episode's own task text.

Behavior that affects recording:

- One frame is written per `env.step()` at `fps = 60`. Camera images refresh at
  30 Hz, so each image appears on two consecutive frames.
- The first 5 steps after every reset are skipped, so that no image of the
  previous scene is recorded.
- An episode is written at the next reset if it is marked successful, and
  dropped otherwise. Every environment is recorded into its own buffer, and
  episodes are numbered in the order they are written.
- Each accepted episode is checkpointed before it is reported saved: the data
  and episode-metadata writers are closed, including their Parquet footers.
  The next save starts fresh files using the finalized local metadata.
- The dataset goes to `datasets/${HF_USER}/<repo_name>`. If that folder
  already exists, recording stops with `FileExistsError`; `--resume` appends to
  it instead, with the same task and `fps`. Copying the folder first protects
  the existing episodes from a failed session.
- The dataset is also closed when the script ends, including after Ctrl+C.
  A forced termination during a save can still leave that save incomplete;
  earlier checkpointed episodes remain finalized. The gap launcher checks
  local Parquet footers before starting the simulator.

Columns written in addition to the
[rollout features](rollout.md#4-policy-input-and-output-contract)
(`observation.state`, `observation.images.front`,
`observation.images.wrist`, `action`):

| Column | Shape / type | Content |
|---|---|---|
| `object_position.<name>` | `(3,)` float32, `x, y, z` | Position of every object in the configuration's `tracked_object_names`, relative to the environment origin, in metres. Fixed objects (`plate`, `storage_box`, listed in `fixed_object_names`) get no column. Axis Object Poses. |
| `lighting.rect_light` | `(2,)` float32, `intensity, color_temperature` | The scene light's USD `inputs:intensity` and `inputs:colorTemperature` in kelvin (6500 K when the light does not use its color temperature). One column per light in `recorded_light_names`. Axis Image Augmentations. |
| `object_color.<name>` | `(3,)` float32, `r, g, b` | Diffuse color of the material bound to the object (OmniPBR `inputs:diffuse_color_constant`), for every object in `object_references`. It shows that the object itself never changes. Axis Object Properties. |
| `task_index` | int64 | Number of the episode's task text. Each episode gets its own text, in the reference form drawn for it; the distinct texts are stored once in `meta/tasks.parquet`, and LeRobot returns the text as `task` when the dataset is loaded. Axis Object Properties. Language-conditioned policies (for example pi0 or SmolVLA) use it as their instruction; Diffusion Policy and ACT ignore it. |

The `lighting.*` and `object_color.*` values are read from the scene at every
frame; the other columns come from the recorded step. How the verifier reads
each column is described on the axis pages:
[Object Poses](object_pose.md), [Image Augmentations](image_augmentation.md),
[Object Properties](object_property.md).

## 6. Troubleshooting

**Background**

| Symptom | Cause | Fix |
|---|---|---|
| `FileExistsError` at start | The dataset folder already exists | Choose a new `--lerobot_dataset_repo_id`, delete the old folder, or use `--resume` |
| `PermissionError` under `datasets/` | The folder was created by the container as root | Exit the container, or run `make fix-perms` |
| `LeRobot not found. Using GenericDataRecorder.` followed by an `AttributeError` | LeRobot cannot be imported in the simulator environment | Reinstall it with `make install-sim`, or rebuild the container image |
| `ERROR_INCOMPATIBLE_DRIVER`, `Failed to create any GPU devices`, or `libGLU.so.1` missing at start (new cloud VM) | The host lacks the Vulkan/OpenGL libraries or the NVIDIA EGL vendor file | `bash scripts/setup_brev_host.sh` ([Getting Started §3.4](getting_started.md#34-launch-the-simulator)) |
| Stops after the `pink_cup` mass warning, one CPU core at 100%, no error; Kit log has `omni.physx handle on CUDA lib is (nil)` or `GPU solver pipeline failed` | The `libcuda.so` link is missing, so PhysX runs on the CPU | `bash scripts/setup_brev_host.sh`, then start again |
| Dataset will not load / Parquet footer error | An interrupted writer left its last file unfinished | Preserve a full copy and recover the unfinished shard and its episode metadata before resuming. `scripts/datagen/parquet_recovery.py` supports the recorder's single-dictionary/single-data-page v1 layout and writes only to a separate output file. |
| Missing `object_position.*`, `lighting.*` or `object_color.*` columns | Recorded without `--use_lerobot_recorder`, or the task does not list the light in `recorded_light_names` or the object in `object_references` | Record again with the option and the lists set |
| Camera errors or missing images | Started without `--enable_cameras` | Add the option |
| Most state-machine attempts fail | Changed task settings or state-machine constants | Watch a run with the GUI and without `--record`; compare the failing phase with the constants |
| Keyboard does nothing | The window has no focus, the script runs `--headless`, or **B** was not pressed after a reset | Click the Isaac Sim window, run with the GUI, and press **B** |
| Ctrl+C has no effect | The script hangs after an error | Stop it from another terminal: `pkill -9 -f scripts/teleop.py` (or `generate.py`) |
