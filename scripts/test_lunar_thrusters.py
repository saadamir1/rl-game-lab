"""
Thruster / attitude contracts for Gymnasium LunarLander-v3 (Starfall source of truth).

Run: .venv/Scripts/python.exe scripts/test_lunar_thrusters.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import gymnasium as gym
from Box2D.b2 import vec2


def zero_motion(lander) -> None:
    lander.angle = 0.0
    lander.angularVelocity = 0.0
    lander.linearVelocity = vec2(0, 0)


def main() -> int:
    failures: list[str] = []
    env = gym.make("LunarLander-v3", enable_wind=False)

    # T1: left (1) → +angle → nose tips world −x (left)
    env.reset(seed=1)
    b = env.unwrapped
    zero_motion(b.lander)
    for _ in range(30):
        env.step(1)
    a = b.lander.angle
    if not (a > 0.3 and -math.sin(a) < -0.2):
        failures.append(f"T1 left tip fail a={a}")
    else:
        print("PASS T1 left -> +angle, nose left")

    # T2: right (3) → −angle → nose tips world +x (right)
    env.reset(seed=1)
    b = env.unwrapped
    zero_motion(b.lander)
    for _ in range(30):
        env.step(3)
    a = b.lander.angle
    if not (a < -0.3 and -math.sin(a) > 0.2):
        failures.append(f"T2 right tip fail a={a}")
    else:
        print("PASS T2 right -> -angle, nose right")

    def avg_vy(act: int, steps: int = 15) -> float:
        env.reset(seed=7)
        b = env.unwrapped
        zero_motion(b.lander)
        vys = []
        for _ in range(steps):
            env.step(act)
            vys.append(b.lander.linearVelocity.y)
        return sum(vys) / len(vys)

    avg_main = avg_vy(2)
    avg_noop = avg_vy(0)
    if avg_main <= avg_noop + 0.05:
        failures.append(f"T3 main not lifting main={avg_main} noop={avg_noop}")
    else:
        print(f"PASS T3 main vy avg {avg_main:.3f} > noop {avg_noop:.3f}")

    env.reset(seed=3)
    b = env.unwrapped
    zero_motion(b.lander)
    for _ in range(40):
        env.step(1)
    a_l = b.lander.angle
    env.reset(seed=3)
    b = env.unwrapped
    zero_motion(b.lander)
    for _ in range(40):
        env.step(3)
    a_r = b.lander.angle
    if abs(a_l + a_r) > 0.35:
        failures.append(f"T4 asymmetry aL={a_l} aR={a_r}")
    else:
        print(f"PASS T4 |aL+aR|={abs(a_l + a_r):.3f}")

    assert env.action_space.n == 4
    print("PASS T5 Discrete(4): 0 noop / 1 left / 2 main / 3 right")

    import gymnasium.envs.box2d.lunar_lander as ll

    src = Path(ll.__file__).read_text(encoding="utf-8")
    if "17 / SCALE" not in src and "17/SCALE" not in src.replace(" ", ""):
        failures.append("T6 expected Gym side-engine height quirk (17/SCALE)")
    else:
        print("PASS T6 Gym side-engine height quirk (17 vs SIDE_ENGINE_HEIGHT=14)")

    # T7: continuous lateral sign matches discrete naming
    # lateral < -0.5 → left booster (same as discrete 1)
    env.close()
    env = gym.make("LunarLander-v3", continuous=True, enable_wind=False)
    env.reset(seed=5)
    b = env.unwrapped
    zero_motion(b.lander)
    for _ in range(25):
        env.step([-1.0, -1.0])  # main off-ish, full left lateral
    a_cont_l = b.lander.angle
    env.reset(seed=5)
    b = env.unwrapped
    zero_motion(b.lander)
    for _ in range(25):
        env.step([-1.0, 1.0])
    a_cont_r = b.lander.angle
    if not (a_cont_l > 0.15 and a_cont_r < -0.15):
        failures.append(f"T7 continuous lateral aL={a_cont_l} aR={a_cont_r}")
    else:
        print("PASS T7 continuous lateral left=+angle right=-angle")

    env.close()

    if failures:
        print("FAIL")
        for f in failures:
            print(" ", f)
        return 1
    print("ALL THRUSTER CONTRACTS OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
