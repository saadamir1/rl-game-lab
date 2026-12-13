/**
 * Pages-only Starfall brain + session (ONNX + Planck LunarLander port).
 * Industry pattern: ORT Web for policy · light JS Box2D (Planck) for physics —
 * avoid Pyodide (~15MB+) so GitHub Pages stays lean.
 */
import { BrowserLunarEnv, normalizeObs, FOOT_OBS } from "./lunar_env.js";

const ACTION_NAMES = ["noop", "left", "main", "right"];
const HARD_PAD = 0.1;
/** Gym standard helipad half-width in obs x (Calm). */
const CALM_PAD = 0.2;
const SETTLE_FRAMES = 18;
/** ~23° — tipped rest is not a clean touchdown. */
const LAND_MAX_ABS_ANGLE = 0.4;
const MODEL_URL = "./models/lunar_ppo_hard.onnx?v=ft1100";
const META_URL = "./models/lunar_ppo_hard.json?v=ft1100";

let ortSession = null;
let vecMeta = null;
let modelReady = false;

export async function loadBrowserBrain() {
  if (modelReady) return true;
  if (typeof ort === "undefined") {
    throw new Error("onnxruntime-web missing");
  }
  ort.env.wasm.wasmPaths =
    "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.19.2/dist/";
  const [metaRes, session] = await Promise.all([
    fetch(META_URL).then((r) => {
      if (!r.ok) throw new Error("lunar meta missing");
      return r.json();
    }),
    ort.InferenceSession.create(MODEL_URL, {
      executionProviders: ["wasm"],
    }),
  ]);
  vecMeta = metaRes.vecnormalize;
  ortSession = session;
  modelReady = true;
  return true;
}

export function browserBrainReady() {
  return modelReady;
}

function isResting(obs) {
  const y = obs[1];
  const vx = obs[2];
  const vy = obs[3];
  const ang = obs[4];
  const angV = obs[5];
  const legs = obs[6] > 0.5 && obs[7] > 0.5;
  const nearDeck = y < 0.06;
  const still =
    Math.abs(vx) < 0.1 &&
    Math.abs(vy) < 0.1 &&
    Math.abs(ang) < 0.35 &&
    Math.abs(angV) < 0.2;
  return still && (legs || nearDeck);
}

function padHalf(difficulty) {
  return difficulty === "hard" ? HARD_PAD : CALM_PAD;
}

/**
 * TOUCHDOWN = on pad + upright + both feet.
 * Gym sets game_over on any hull–ground kiss — that must NOT override a clean pad rest.
 * Side hills → missed; tip-over / hard hull smash off-pad → crashed.
 */
function finalLandOutcome(sess) {
  const o = sess.obs;
  const bothLegs = o[6] > 0.5 && o[7] > 0.5;
  const onPad = Math.abs(o[0]) <= padHalf(sess.difficulty);
  const upright = Math.abs(o[4]) <= LAND_MAX_ABS_ANGLE;

  if (onPad && bothLegs && upright) return "landed";
  if (sess.env.game_over) return "crashed";
  if (!onPad) return "missed";
  if (!upright) return "crashed";
  return "missed";
}

async function predictProbs(obs, difficulty) {
  if (!ortSession) return [0.25, 0.25, 0.25, 0.25];
  let x = obs;
  if (difficulty === "hard" && vecMeta) x = normalizeObs(obs, vecMeta);
  const data = x instanceof Float32Array ? x : Float32Array.from(x);
  if (data.length !== 8) {
    throw new Error(`obs len ${data.length}, expected 8`);
  }
  const tensor = new ort.Tensor("float32", data, [1, 8]);
  const out = await ortSession.run({ obs: tensor });
  const key = Object.keys(out)[0];
  const arr = out[key].data;
  return [Number(arr[0]), Number(arr[1]), Number(arr[2]), Number(arr[3])];
}

function argmax(probs) {
  let best = 0;
  for (let i = 1; i < probs.length; i++) if (probs[i] > probs[best]) best = i;
  return best;
}

function makeEnv(difficulty) {
  if (difficulty === "hard") {
    return new BrowserLunarEnv({
      enableWind: true,
      windPower: 15,
      turbulencePower: 1.5,
      tightPadHalf: HARD_PAD,
    });
  }
  return new BrowserLunarEnv({
    enableWind: false,
    windPower: 0,
    turbulencePower: 0,
    tightPadHalf: null,
  });
}

function randomizeHardWind(env, seed) {
  // Match LunarRobustWrapper ranges.
  let s = (seed >>> 0) + 0x9e3779b9;
  const rnd = () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  env.enableWind = true;
  env.windPower = 8 + rnd() * 10;
  env.turbulencePower = 0.8 + rnd() * 1.0;
}

function outcomeFrom(sess, terminated, truncated) {
  const o = sess.obs;
  const bothLegs = o[6] > 0.5 && o[7] > 0.5;
  const awake = sess.env.lander?.isAwake?.() ?? true;
  if (truncated && !terminated) return "timeout";
  if (!terminated && !truncated) {
    if ((bothLegs && awake) || isResting(o)) return "settling";
    return "flying";
  }
  if (truncated) return "timeout";
  return finalLandOutcome(sess);
}

function payload(sess) {
  const o = Array.from(sess.obs, Number);
  const snap = sess.env.getSnapshot();
  return {
    session_id: sess.id,
    observation: o,
    x: o[0],
    y: o[1],
    vx: o[2],
    vy: o[3],
    angle: o[4],
    ang_vel: o[5],
    leg_left: Boolean(o[6] > 0.5),
    leg_right: Boolean(o[7] > 0.5),
    action: sess.lastAction,
    action_name: ACTION_NAMES[sess.lastAction],
    action_probs: Object.fromEntries(
      ACTION_NAMES.map((n, i) => [n, sess.probs[i] ?? 0]),
    ),
    reward: sess.lastReward,
    episode_return: sess.episodeReturn,
    steps: sess.steps,
    done: sess.done,
    outcome: sess.outcome,
    seed: sess.seed,
    model_path: "web/models/lunar_ppo_hard.onnx",
    difficulty: sess.difficulty,
    lander_awake: snap.lander_awake,
    pad_x1: snap.pad_x1,
    pad_x2: snap.pad_x2,
    pad_y: -FOOT_OBS,
    hard_model_ready: true,
    settle_streak: sess.settleStreak,
    max_episode_steps: 1000,
    wind_power: sess.env.windPower || 0,
    backend: "browser",
    note:
      sess.difficulty === "hard"
        ? "Storm: browser ONNX + Planck · randomized wind + tight pad."
        : "Calm: browser ONNX + Planck · still air.",
  };
}

export function createBrowserSession() {
  /** @type {any} */
  let sess = null;

  return {
    async reset({
      difficulty = "hard",
      seed = null,
      start_x = null,
      start_y = null,
      start_angle = 0,
      calm_spawn = false,
    } = {}) {
      await loadBrowserBrain();
      if (sess?.env) sess.env.destroy();
      const useSeed =
        seed == null ? (Math.random() * 1e9) | 0 : seed | 0;
      const env = makeEnv(difficulty);
      if (difficulty === "hard") randomizeHardWind(env, useSeed);
      let obs = env.reset(useSeed);
      if (start_x != null && start_y != null) {
        obs = env.placeCraft(start_x, start_y, start_angle || 0);
      } else if (calm_spawn) {
        obs = env.calmLateralSpawn();
      }
      const probs = await predictProbs(obs, difficulty);
      sess = {
        id: `b${useSeed.toString(16)}`,
        env,
        obs,
        difficulty,
        seed: useSeed,
        episodeReturn: 0,
        steps: 0,
        done: false,
        outcome: "flying",
        lastAction: 0,
        lastReward: 0,
        settleStreak: 0,
        probs,
      };
      return payload(sess);
    },

    async step({ mode = "agent", action = null, deterministic = true } = {}) {
      if (!sess || sess.done) return payload(sess);
      const resting = isResting(sess.obs);
      let act = 0;
      if (mode === "human") {
        act = action == null ? 0 : action | 0;
      } else if (resting) {
        act = 0;
      } else {
        const probs = await predictProbs(sess.obs, sess.difficulty);
        sess.probs = probs;
        act = deterministic ? argmax(probs) : act;
      }
      const result = sess.env.step(act);
      sess.obs = result.obs;
      sess.lastAction = act;
      sess.lastReward = result.reward;
      sess.episodeReturn += result.reward;
      sess.steps += 1;

      if (isResting(sess.obs)) sess.settleStreak += 1;
      else sess.settleStreak = 0;

      let terminated = result.terminated;
      let truncated = result.truncated;
      if (!terminated && !truncated && sess.settleStreak >= SETTLE_FRAMES) {
        terminated = true;
        sess.env.lander?.setAwake?.(false);
        sess.outcome = finalLandOutcome(sess);
        sess.done = true;
      } else {
        sess.done = Boolean(terminated || truncated);
        sess.outcome = outcomeFrom(sess, terminated, truncated);
      }
      if (!sess.done) sess.probs = await predictProbs(sess.obs, sess.difficulty);
      return payload(sess);
    },
  };
}
