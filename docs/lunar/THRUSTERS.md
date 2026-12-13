# Starfall thrusters — Gym contracts

Source of truth: [Gymnasium LunarLander-v3](https://gymnasium.farama.org/environments/box2d/lunar_lander/).

## Actions

| Id | Name | Effect (angle 0, y-up) |
|----|------|-------------------------|
| 0 | noop | — |
| 1 | left | **+ω / +angle** → nose tips **world −x (left)** |
| 2 | main | Impulse along lander “up”; slows fall / lifts |
| 3 | right | **−ω / −angle** → nose tips **world +x (right)** |

Browser Planck (`web/lunar_env.js`) uses the same `direction = action - 2` and impulse math.

## Industry / Gym quirks (documented upstream)

1. **Side thruster attach height** uses `17/SCALE` in x-offset while `SIDE_ENGINE_HEIGHT = 14` — torque depends on attitude ([Gymnasium notes](https://gymnasium.farama.org/environments/box2d/lunar_lander/)).
2. **“Left” engine** places the nozzle on body **+x (right hull)** at angle 0; naming is the orientation *effect*, not the human “plume on the left side”.
3. Real rockets (Falcon / Starship RCS) put thrusters on the side they push; we **keep Gym geometry** so the ONNX policy stays honest.

## Draw fix (2026-12-13)

Canvas y-down: `ctx.rotate(+angle)` mirrored the lean vs Box2D. Draw uses **`ctx.rotate(-pose.angle)`** so ATT and the ship lean match.

## Tests

```text
.venv/Scripts/python.exe scripts/test_lunar_thrusters.py
```

Hard PPO on Storm: ~78% land / 40 eps locally; near-pad ω is higher than Calm — swing is policy+wind, not a left/right swap.

## Landing label (UI)

Gym can give sleep/+100 off the pad. Starfall UI now requires **on pad + upright + both feet** for TOUCHDOWN; side terrain → OFF PAD / IMPACT.
