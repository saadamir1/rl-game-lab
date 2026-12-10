/**
 * Browser LunarLander-v3 (discrete) — Planck.js port of Gymnasium Box2D physics.
 */
import planck from "https://cdn.jsdelivr.net/npm/planck@1.1.2/+esm";

const { World, Vec2, Polygon, Box, Edge, RevoluteJoint } = planck;

export const FPS = 50;
export const SCALE = 30.0;
export const MAIN_ENGINE_POWER = 13.0;
export const SIDE_ENGINE_POWER = 0.6;
export const INITIAL_RANDOM = 1000.0;

export const LANDER_POLY = [
  [-14, 17],
  [-17, 0],
  [-17, -10],
  [17, -10],
  [17, 0],
  [14, 17],
];

export const LEG_AWAY = 20;
export const LEG_DOWN = 18;
export const LEG_W = 2;
export const LEG_H = 8;
export const LEG_SPRING_TORQUE = 40;

export const SIDE_ENGINE_HEIGHT = 14;
export const SIDE_ENGINE_AWAY = 12;
export const MAIN_ENGINE_Y_LOCATION = 4;

export const VIEWPORT_W = 600;
export const VIEWPORT_H = 400;

/** Gym obs y=0 ⇒ feet on helipad (LEG_DOWN / SCALE normalized). */
export const FOOT_OBS = LEG_DOWN / SCALE / (VIEWPORT_H / SCALE / 2);

const CHUNKS = 11;
const MAX_EPISODE_STEPS = 1000;
const VEL_ITERS = 6 * 30;
const POS_ITERS = 2 * 30;

const GROUND_CAT = 0x001;
const LANDER_CAT = 0x0010;
const LEG_CAT = 0x0020;

/** @param {number} seed */
export function mulberry32(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * VecNormalize-style obs for ONNX (matches lunar_ppo_hard.json).
 * @param {Float32Array|number[]} obs
 * @param {{ mean: number[], var: number[], epsilon?: number, clip_obs?: number }} vecMeta
 */
export function normalizeObs(obs, vecMeta) {
  const mean = vecMeta.mean;
  const vari = vecMeta.var;
  const eps = vecMeta.epsilon ?? 1e-8;
  const clip = vecMeta.clip_obs ?? 10.0;
  const out = new Float32Array(obs.length);
  for (let i = 0; i < obs.length; i++) {
    let v = (obs[i] - mean[i]) / Math.sqrt(vari[i] + eps);
    if (v > clip) v = clip;
    if (v < -clip) v = -clip;
    out[i] = v;
  }
  return out;
}

export class BrowserLunarEnv {
  /**
   * @param {{
   *   enableWind?: boolean,
   *   windPower?: number,
   *   turbulencePower?: number,
   *   gravity?: number,
   *   tightPadHalf?: number | null,
   * }} [opts]
   */
  constructor(opts = {}) {
    this.enableWind = opts.enableWind ?? false;
    this.windPower = opts.windPower ?? 15.0;
    this.turbulencePower = opts.turbulencePower ?? 1.5;
    this.gravity = opts.gravity ?? -10.0;
    this.tightPadHalf = opts.tightPadHalf ?? null;

    this.W = VIEWPORT_W / SCALE;
    this.H = VIEWPORT_H / SCALE;

    /** @type {import('planck').World | null} */
    this.world = null;
    /** @type {import('planck').Body | null} */
    this.moon = null;
    /** @type {import('planck').Body | null} */
    this.lander = null;
    /** @type {import('planck').Body[]} */
    this.legs = [];

    this.helipad_x1 = 0;
    this.helipad_x2 = 0;
    this.helipad_y = 0;
    /** @type {{ x1: number, y1: number, x2: number, y2: number }[]} */
    this.terrain = [];

    this.game_over = false;
    this.prev_shaping = null;
    this.steps = 0;
    this.wind_idx = 0;
    this.torque_idx = 0;

    this._rng = mulberry32(0);
    this._seed = 0;

    /** @type {((contact: import('planck').Contact) => void) | null} */
    this._onBegin = null;
    /** @type {((contact: import('planck').Contact) => void) | null} */
    this._onEnd = null;
  }

  _obsPadHalf() {
    if (this.tightPadHalf != null && this.tightPadHalf > 0) {
      return this.tightPadHalf;
    }
    const w2 = this.W / 2;
    return (this.helipad_x2 - w2) / w2;
  }

  _obsPadX1() {
    return -this._obsPadHalf();
  }

  _obsPadX2() {
    return this._obsPadHalf();
  }

  _readObs() {
    const w2 = this.W / 2;
    const h2 = this.H / 2;
    const pos = this.lander.getPosition();
    const vel = this.lander.getLinearVelocity();
    const state = new Float32Array([
      (pos.x - w2) / w2,
      (pos.y - (this.helipad_y + LEG_DOWN / SCALE)) / h2,
      (vel.x * w2) / FPS,
      (vel.y * h2) / FPS,
      this.lander.getAngle(),
      (20.0 * this.lander.getAngularVelocity()) / FPS,
      this.legs[0].ground_contact ? 1.0 : 0.0,
      this.legs[1].ground_contact ? 1.0 : 0.0,
    ]);
    return state;
  }

  _uniform(min, max) {
    return this._rng() * (max - min) + min;
  }

  /** numpy integers(low, high) — high exclusive */
  _randInt(low, high) {
    return Math.floor(this._rng() * (high - low)) + low;
  }

  _bindContacts() {
    const env = this;
    this._onBegin = (contact) => {
      const fa = contact.getFixtureA();
      const fb = contact.getFixtureB();
      const ba = fa.getBody();
      const bb = fb.getBody();
      if (ba === env.lander || bb === env.lander) {
        env.game_over = true;
      }
      for (let i = 0; i < 2; i++) {
        const leg = env.legs[i];
        if (ba === leg || bb === leg) {
          leg.ground_contact = true;
        }
      }
    };
    this._onEnd = (contact) => {
      const fa = contact.getFixtureA();
      const fb = contact.getFixtureB();
      const ba = fa.getBody();
      const bb = fb.getBody();
      for (let i = 0; i < 2; i++) {
        const leg = env.legs[i];
        if (ba === leg || bb === leg) {
          leg.ground_contact = false;
        }
      }
    };
    this.world.on("begin-contact", this._onBegin);
    this.world.on("end-contact", this._onEnd);
  }

  _destroyWorld() {
    if (!this.world) return;
    if (this._onBegin) {
      this.world.off("begin-contact", this._onBegin);
      this._onBegin = null;
    }
    if (this._onEnd) {
      this.world.off("end-contact", this._onEnd);
      this._onEnd = null;
    }
    if (this.moon) {
      this.world.destroyBody(this.moon);
      this.moon = null;
    }
    if (this.lander) {
      this.world.destroyBody(this.lander);
      this.lander = null;
    }
    for (const leg of this.legs) {
      this.world.destroyBody(leg);
    }
    this.legs = [];
    this.world = null;
    this.terrain = [];
  }

  /**
   * @param {number} [seed]
   * @returns {Float32Array}
   */
  reset(seed) {
    this._destroyWorld();

    this._seed = seed ?? Math.floor(Math.random() * 1_000_000);
    this._rng = mulberry32(this._seed);

    this.world = new World(Vec2(0, this.gravity));
    this._bindContacts();

    this.game_over = false;
    this.prev_shaping = null;
    this.steps = 0;

    const W = this.W;
    const H = this.H;

    const height = new Array(CHUNKS + 1);
    for (let i = 0; i <= CHUNKS; i++) {
      height[i] = this._uniform(0, H / 2);
    }
    const chunk_x = [];
    for (let i = 0; i < CHUNKS; i++) {
      chunk_x.push((W / (CHUNKS - 1)) * i);
    }
    // Gym uses integer // — JS `/` was 5.5 and NaN'd the pad.
    const mid = Math.floor(CHUNKS / 2);
    this.helipad_x1 = chunk_x[mid - 1];
    this.helipad_x2 = chunk_x[mid + 1];
    this.helipad_y = H / 4;
    height[mid - 2] = this.helipad_y;
    height[mid - 1] = this.helipad_y;
    height[mid] = this.helipad_y;
    height[mid + 1] = this.helipad_y;
    height[mid + 2] = this.helipad_y;

    const smooth_y = [];
    for (let i = 0; i < CHUNKS; i++) {
      // Python height[-1] wraps to last slot (CHUNKS).
      const prev = i === 0 ? height[CHUNKS] : height[i - 1];
      smooth_y[i] = 0.33 * (prev + height[i] + height[i + 1]);
    }

    this.moon = this.world.createBody({ type: "static" });
    this.moon.createFixture({
      shape: Edge(Vec2(0, 0), Vec2(W, 0)),
      density: 0,
      friction: 0.1,
      filterCategoryBits: GROUND_CAT,
      filterMaskBits: 0xffff,
    });

    this.terrain = [];
    for (let i = 0; i < CHUNKS - 1; i++) {
      const p1 = Vec2(chunk_x[i], smooth_y[i]);
      const p2 = Vec2(chunk_x[i + 1], smooth_y[i + 1]);
      this.moon.createFixture({
        shape: Edge(p1, p2),
        density: 0,
        friction: 0.1,
        filterCategoryBits: GROUND_CAT,
        filterMaskBits: 0xffff,
      });
      this.terrain.push({
        x1: p1.x,
        y1: p1.y,
        x2: p2.x,
        y2: p2.y,
      });
    }

    const initial_y = VIEWPORT_H / SCALE;
    const initial_x = VIEWPORT_W / SCALE / 2;

    this.lander = this.world.createBody({
      type: "dynamic",
      position: Vec2(initial_x, initial_y),
      angle: 0,
    });
    this.lander.createFixture({
      shape: Polygon(
        LANDER_POLY.map(([x, y]) => Vec2(x / SCALE, y / SCALE)),
      ),
      density: 5.0,
      friction: 0.1,
      restitution: 0.0,
      filterCategoryBits: LANDER_CAT,
      filterMaskBits: GROUND_CAT,
    });

    this.lander.applyForceToCenter(
      Vec2(
        this._uniform(-INITIAL_RANDOM, INITIAL_RANDOM),
        this._uniform(-INITIAL_RANDOM, INITIAL_RANDOM),
      ),
      true,
    );

    if (this.enableWind) {
      this.wind_idx = this._randInt(-9999, 9999);
      this.torque_idx = this._randInt(-9999, 9999);
    }

    this.legs = [];
    for (const i of [-1, 1]) {
      const leg = this.world.createBody({
        type: "dynamic",
        position: Vec2(initial_x - (i * LEG_AWAY) / SCALE, initial_y),
        angle: i * 0.05,
      });
      leg.ground_contact = false;
      leg.createFixture({
        shape: Box(LEG_W / SCALE / 2, LEG_H / SCALE / 2),
        density: 1.0,
        restitution: 0.0,
        filterCategoryBits: LEG_CAT,
        filterMaskBits: GROUND_CAT,
      });

      const jointOpts = {
        localAnchorA: Vec2(0, 0),
        localAnchorB: Vec2((i * LEG_AWAY) / SCALE, LEG_DOWN / SCALE),
        enableMotor: true,
        enableLimit: true,
        maxMotorTorque: LEG_SPRING_TORQUE,
        motorSpeed: 0.3 * i,
      };
      if (i === -1) {
        jointOpts.lowerAngle = 0.9 - 0.5;
        jointOpts.upperAngle = 0.9;
      } else {
        jointOpts.lowerAngle = -0.9;
        jointOpts.upperAngle = -0.9 + 0.5;
      }
      this.world.createJoint(new RevoluteJoint(jointOpts, this.lander, leg));
      this.legs.push(leg);
    }

    // Gym reset returns step(noop)[0] — obs only, not the full step dict.
    return this._physicsStep(0).obs;
  }

  /**
   * @param {number} obsX
   * @param {number} obsY
   * @param {number} [angle]
   * @returns {Float32Array}
   */
  placeCraft(obsX, obsY, angle = 0) {
    const w2 = this.W / 2;
    const h2 = this.H / 2;
    const wx = w2 + obsX * w2;
    const wy = this.helipad_y + LEG_DOWN / SCALE + obsY * h2;
    const ang = angle;

    this.lander.setTransform(Vec2(wx, wy), ang);
    this.lander.setLinearVelocity(Vec2(0, 0));
    this.lander.setAngularVelocity(0);
    this.lander.setAwake(true);

    for (let k = 0; k < 2; k++) {
      const i = k === 0 ? -1 : 1;
      const leg = this.legs[k];
      leg.setTransform(Vec2(wx - (i * LEG_AWAY) / SCALE, wy), i * 0.05);
      leg.setLinearVelocity(Vec2(0, 0));
      leg.setAngularVelocity(0);
      leg.setAwake(true);
      leg.ground_contact = false;
    }

    return this._readObs();
  }

  /** Manual practice: kill sideways kick; keep downward fall. */
  calmLateralSpawn() {
    const pos = this.lander.getPosition();
    const vy = this.lander.getLinearVelocity().y;
    this.lander.setTransform(Vec2(pos.x, pos.y), 0);
    this.lander.setAngularVelocity(0);
    this.lander.setLinearVelocity(Vec2(0, vy));
    this.lander.setAwake(true);
    for (let k = 0; k < 2; k++) {
      const i = k === 0 ? -1 : 1;
      const leg = this.legs[k];
      leg.setTransform(Vec2(pos.x - (i * LEG_AWAY) / SCALE, pos.y), i * 0.05);
      leg.setLinearVelocity(Vec2(0, vy));
      leg.setAngularVelocity(0);
      leg.setAwake(true);
      leg.ground_contact = false;
    }
    return this._readObs();
  }

  /**
   * @param {number} action 0..3
   */
  step(action) {
    if (this.steps >= MAX_EPISODE_STEPS) {
      const obs = this._readObs();
      return {
        obs,
        reward: 0,
        terminated: false,
        truncated: true,
        info: { timeout: true },
      };
    }
    const result = this._physicsStep(action);
    this.steps += 1;
    result.truncated = this.steps >= MAX_EPISODE_STEPS && !result.terminated;
    return result;
  }

  /**
   * @param {number} action
   */
  _physicsStep(action) {
    action = action | 0;

    if (
      this.enableWind &&
      !(this.legs[0].ground_contact || this.legs[1].ground_contact)
    ) {
      const wind_mag =
        Math.tanh(
          Math.sin(0.02 * this.wind_idx) +
            Math.sin(Math.PI * 0.01 * this.wind_idx),
        ) * this.windPower;
      this.wind_idx += 1;
      this.lander.applyForceToCenter(Vec2(wind_mag, 0), true);

      const torque_mag =
        Math.tanh(
          Math.sin(0.02 * this.torque_idx) +
            Math.sin(Math.PI * 0.01 * this.torque_idx),
        ) * this.turbulencePower;
      this.torque_idx += 1;
      this.lander.applyTorque(torque_mag, true);
    }

    const ang = this.lander.getAngle();
    const tip = Vec2(Math.sin(ang), Math.cos(ang));
    const side = Vec2(-tip.y, tip.x);

    const dispersion = [
      this._uniform(-1.0, 1.0) / SCALE,
      this._uniform(-1.0, 1.0) / SCALE,
    ];

    let m_power = 0;
    if (action === 2) {
      m_power = 1.0;
      const ox =
        tip.x * (MAIN_ENGINE_Y_LOCATION / SCALE + 2 * dispersion[0]) +
        side.x * dispersion[1];
      const oy =
        -tip.y * (MAIN_ENGINE_Y_LOCATION / SCALE + 2 * dispersion[0]) -
        side.y * dispersion[1];
      const impulse_pos = Vec2(this.lander.getPosition().x + ox, this.lander.getPosition().y + oy);
      this.lander.applyLinearImpulse(
        Vec2(-ox * MAIN_ENGINE_POWER * m_power, -oy * MAIN_ENGINE_POWER * m_power),
        impulse_pos,
        true,
      );
    }

    let s_power = 0;
    if (action === 1 || action === 3) {
      const direction = action - 2;
      s_power = 1.0;
      const ox =
        tip.x * dispersion[0] +
        side.x * (3 * dispersion[1] + (direction * SIDE_ENGINE_AWAY) / SCALE);
      const oy =
        -tip.y * dispersion[0] -
        side.y * (3 * dispersion[1] + (direction * SIDE_ENGINE_AWAY) / SCALE);
      const impulse_pos = Vec2(
        this.lander.getPosition().x + ox - (tip.x * 17) / SCALE,
        this.lander.getPosition().y + oy + (tip.y * SIDE_ENGINE_HEIGHT) / SCALE,
      );
      this.lander.applyLinearImpulse(
        Vec2(
          -ox * SIDE_ENGINE_POWER * s_power,
          -oy * SIDE_ENGINE_POWER * s_power,
        ),
        impulse_pos,
        true,
      );
    }

    this.world.step(1.0 / FPS, VEL_ITERS, POS_ITERS);

    const state = this._readObs();

    let shaping =
      -100 * Math.sqrt(state[0] * state[0] + state[1] * state[1]) -
      100 * Math.sqrt(state[2] * state[2] + state[3] * state[3]) -
      100 * Math.abs(state[4]) +
      10 * state[6] +
      10 * state[7];

    let reward = 0;
    if (this.prev_shaping != null) {
      reward = shaping - this.prev_shaping;
    }
    this.prev_shaping = shaping;

    reward -= m_power * 0.3;
    reward -= s_power * 0.03;

    let terminated = false;
    if (this.game_over || Math.abs(state[0]) >= 1.0) {
      terminated = true;
      reward = -100;
    }
    if (!this.lander.isAwake()) {
      terminated = true;
      reward = +100;
    }

    return {
      obs: state,
      reward,
      terminated,
      truncated: false,
      info: {
        wind_power: this.windPower,
        turbulence_power: this.turbulencePower,
        seed: this._seed,
      },
    };
  }

  getSnapshot() {
    const o = this._readObs();
    return {
      x: o[0],
      y: o[1],
      vx: o[2],
      vy: o[3],
      angle: o[4],
      ang_vel: o[5],
      leg_left: o[6] > 0.5,
      leg_right: o[7] > 0.5,
      pad_x1: this._obsPadX1(),
      pad_x2: this._obsPadX2(),
      pad_y: -FOOT_OBS,
      lander_awake: this.lander.isAwake(),
      terrain: this.terrain.map((t) => ({ ...t })),
      helipad_y: this.helipad_y,
    };
  }

  destroy() {
    this._destroyWorld();
  }
}