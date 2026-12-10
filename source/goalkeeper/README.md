# Goalkeeper Isaac Lab Extension

External Isaac Lab extension for the humanoid goalkeeper DirectRLEnv task.

Generated from the Isaac Lab project template (`./isaaclab.sh -n` / `tools/template`) and registered as:

- **Task ID:** `Isaac-Goalkeeper-Direct-v0`
- **Path:** `source/goalkeeper/goalkeeper/tasks/direct/goalkeeper/`

## Prerequisites

- Independent Isaac Lab clone (e.g. `~/IsaacLab`, not IsaacLab-HARL)
- Conda env with Isaac Sim 6.0 + Isaac Lab (e.g. `lab_gk`)
- PyTorch cu128 with sm_120 support

## Install

From the Humanoid-Goalkeeper repository root, with the Lab env activated:

```bash
conda activate lab_gk
python -m pip install -e source/goalkeeper
```

## Verify

```bash
# List registered goalkeeper tasks
python scripts/list_envs.py

# Smoke-test with a dummy agent (requires GPU / Isaac Sim)
python scripts/zero_agent.py --task=Isaac-Goalkeeper-Direct-v0 --num_envs=16 --headless
```

## Assets (URDF → USD)

G1 and ball source URDFs live under `legged_gym/resources/`. The DirectRLEnv spawns:

- **G1**: local `g1_29.urdf` via Isaac Lab `UrdfFileCfg` (auto-converts/caches USD under `source/goalkeeper/data/assets/g1/`), with PD / default joint angles from `G129Cfg`.
- **Ball**: converted `ball.usd` if present, else an equivalent `SphereCfg` (r=0.1 m, m=0.1 kg).

Pre-convert both assets (optional, recommended once):

```bash
export OMNI_KIT_ACCEPT_EULA=YES   # non-interactive EULA accept
python scripts/convert_assets_to_usd.py
```

## Train / play (baseline PPO)

`Isaac-Goalkeeper-Direct-v0` is a DirectRLEnv with G1 + ball scene, ball trajectories, history observations, and the ported reward suite.

```bash
python scripts/train.py --rl_library=rsl_rl --task=Isaac-Goalkeeper-Direct-v0 --num_envs=4096 --headless
python scripts/play.py --rl_library=rsl_rl --task=Isaac-Goalkeeper-Direct-v0 --num_envs=16
```

Or via Isaac Lab:

```bash
~/IsaacLab/isaaclab.sh -p /path/to/Humanoid-Goalkeeper/scripts/train.py \
  --rl_library=rsl_rl --task=Isaac-Goalkeeper-Direct-v0 --num_envs=4096 --headless
```

## Train / play (HIMPPO + 6-discriminator AMP)

Multi-style AMP (lefthand / righthand / leftjump / rightjump / leftstep / rightstep), `MotionLib`, and `HIMPPO` live under `goalkeeper.rl` (Lab-side vendor of the Gym `rsl_rl` stack). Motion clips are read from `legged_gym/resources/datasets/goalkeeper/`.

Defaults are **Lab-retuned** for Isaac Sim 6 + RTX 5060 8 GB (`reward_preset=lab`, `num_envs=1024`, `lr=5e-4`, `amp_coef=0.35`). Use `--reward_preset gym` for exact G129Cfg scales.

```bash
# Train with HIMPPO + AMP (logs under logs/himppo/<experiment>/; writes run_config.json)
python scripts/train_himppo.py --task=Isaac-Goalkeeper-Direct-v0 --headless

# Stage-1 stand finetune (v3): parked ball, alive=200, fall penalty, catch terms off
python scripts/train_himppo.py --finetune_stand --headless

# Short debug run (smoke + TensorBoard reward curves)
python scripts/train_himppo.py --num_envs=256 --max_iterations=50 --save_interval=25 --headless

# Override knobs while retuning
python scripts/train_himppo.py --reward_preset=lab --amp_coef=0.4 --learning_rate=1e-3 --num_envs=2048 --headless

# Play a Lab checkpoint (or default Gym reference weight)
python scripts/play_himppo.py --task=Isaac-Goalkeeper-Direct-v0 --num_envs=16 \
  --checkpoint=logs/himppo/goalkeeper_himppo/<run>/model_100.pt
```

The env adapter is `HimVecEnvWrapper` (7-tuple step + `get_amp_observations` / `motions`). Stock `scripts/train.py` remains available for vanilla Lab PPO without AMP.

## Tuning & checkpoint validation

| Preset | Purpose |
|--------|---------|
| `lab` (default) | Softer contact / vel-limit penalties, `stopball=80`, `max_contact_force=1500`, `num_envs=1024`, `lr=5e-4`, `amp_coef=0.35` (8 GB 5060) |
| `gym` | Exact `G129Cfg` reward scales (`stopball=100`, sharp/knee `-100`) |

```bash
# Offline: confirm Gym goalkeeper.pt loads into Lab ActorCritic (no Isaac Sim)
python scripts/validate_checkpoint.py
python scripts/validate_checkpoint.py --checkpoint=logs/himppo/.../model_100.pt

# Online eval (do not pass --headless; scripts default headless via AppLauncher)
python scripts/eval_himppo.py --policy=checkpoint --num_envs=16 --num_episodes=48 \
  --json_out=logs/eval_gym_ref.json
python scripts/eval_himppo.py --policy=zero --num_envs=16 --num_episodes=48 \
  --json_out=logs/eval_zero.json
```

Reference weight: `legged_gym/resources/weight/goalkeeper.pt` (iter 25600).

**Parity notes (Lab vs Gym):**

- Policy obs / actions / AMP DoF are remapped to `G1_JOINT_NAMES` order (USD import order differs).
- URDF effort limits are enforced when the converted USD reports `1e9` N·m.
- Ball drag uses velocity-domain updates (permanent-wrench GPU apply was unstable on this stack).
- Feet contact sensors still warn about missing ContactReportAPI on some links.

**Reference eval on this machine (48 episodes, `reward_preset=lab`):**

| Policy | Success rate | Mean ep length | Mean stopball term |
|--------|-------------:|---------------:|-------------------:|
| Gym `goalkeeper.pt` | ~0.33 | ~81 | ~0.37 |
| Zero actions | ~0.10 | ~31 | ~0.23 |

Absolute Gym parity is not expected; use checkpoint ≫ zero as the sanity check, then retrain with HIMPPO. Raise `stopball` / `amp_coef` toward Gym values once Lab success climbs.
