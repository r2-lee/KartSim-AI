// RL view of KartEnv. Everything here is map-independent: the observation is the car state,
// the next few route gates in the car frame and a boundary lidar; the reward is progress
// between the track's own gates. No human reference line is used.
import { KartEnv, type Keys } from "./kartenv";
import { decodeAction, decodeHeldPulse, encodeAction, steerObservation } from "./action-space";
import { applyFinishDriftDistanceGuard, buildFinishContext, finishContext, FINISH_OBS_DIM } from "./finish-context";
import { ExceedRewardTracker } from "./exceed-reward";
import { rayGridFor, type RayGrid } from "./ray-grid";
import { shortestBranchForks, type BranchFork } from "./route-shortcuts";
import type { KsvReference } from "./ksv-reference";
import { advanceReverseGuard } from "./reverse-guard";
export { N_ACTIONS } from "./action-space";

interface Vec { x: number; y: number; z: number }
interface Gate { c: Vec; n: Vec }

export const N_GATES = 5;
const LINE_POINTS = 16;
const LINE_STEP_M = 10;
const RAY_DEG = [-90, -60, -40, -25, -12, 0, 12, 25, 40, 60, 90];
const RAY_COS = RAY_DEG.map(d => Math.cos(d * Math.PI / 180));
const RAY_SIN = RAY_DEG.map(d => Math.sin(d * Math.PI / 180));
const RAY_RANGE = RAY_DEG.map(d => Math.abs(d) >= 60 ? 30 : 80);
const RAY_STEPS = [2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 8, 8, 8, 8, 8];
const CAR_DIM = 33;
export const OBS_DIM = CAR_DIM + N_GATES * 5 + RAY_DEG.length * 2;
// steer(none,left,right,both) x accel(none,forward,back) x drift x booster x exceed = 96.

export const OUTCOME = { running: 0, finished: 1, fell: 2, stuck: 3, noProgress: 4, truncated: 5 } as const;

const REWARD_PER_M = 0.05, WALL_PENALTY_M = 0.4, FALL_PENALTY = 5, STALL_PENALTY = 3;
const CHECKPOINT_BONUS = 5, FINISH_TIME_WEIGHT = 1.0;
// A/B knobs: direct time objective vs dense pace. Defaults keep the shipped behaviour.
const FINISH_BONUS = Number((globalThis as any).process?.env?.KART_FINISH_BONUS ?? 500);
const TIME_PENALTY = Number((globalThis as any).process?.env?.KART_TIME_PENALTY ?? 0);
const LINE_OBS = (globalThis as any).process?.env?.KART_LINE_OBS !== "0";
// Geometry observation replaces the 65 reference-line inputs with pre-sampled track geometry.
const GEOM_OBS = (globalThis as any).process?.env?.KART_GEOM_OBS === "1";
// Dense pace reference: "pos" compares the reference's speed at the agent's own
// route progress, so the term depends only on observed state; "time" keeps the
// original race-clock comparison (progressAt(raceMs), where raceMs is not observed).
const PACE_MODE = (globalThis as any).process?.env?.KART_PACE_MODE ?? "pos";
// Experiment knob: the shipped value is 0.5; KART_SPLIT_WEIGHT lets one bundle run A/B weights.
const SPLIT_TIME_WEIGHT = Number((globalThis as any).process?.env?.KART_SPLIT_WEIGHT ?? 0.5);
const CHECKPOINT_COUNT = 61;
// A fall that the game rescues is free today, so diving into a pit costs
// nothing as long as the rescue puts the kart back on the road.  Charge it,
// and end the episode once a kart keeps falling at the same place.
const RESCUE_PENALTY_M = 2.5, RESCUE_LIMIT = 3;
// Reversing a little is how a stuck kart recovers; reversing far is not.
const REVERSE_LIMIT_M = 40;
// Time limits are physics ticks (16 ms) so they mean the same game time at any decision rhythm.
// 300 ticks = 4.8 s without a metre of new progress ends the episode.
const STALL_TICKS = 300, FALL_PROBE_M = 30;
// A kart that grinds along a wall can keep resetting the "no new best" timer
// while gaining a few centimetres, so check real progress over a longer window.
const CREEP_TICKS = 600, CREEP_MIN_M = 20;
// A jump can leave every road surface outside the 30 m probe briefly.
// 120 ticks = 1.92 s: enough for a jump,
// without making a genuinely falling episode hold up evaluation for seconds.
const MISSING_GROUND_GRACE_TICKS = 120;
// Wall penalties were tuned per 32 ms decision; they are charged per 2 ticks of contact at any rhythm.
const PENALTY_TICKS = 2;

/** Decisions that cover `ticks` physics ticks when each decision holds its keys for `repeat` ticks. */
export function decisionsFor(ticks: number, repeat: number): number {
  return Math.ceil(ticks / Math.max(1, repeat));
}

export interface GeometryPoint { x: number; y: number; z: number; tx: number; tz: number; left: number; right: number; curvature: number; }

export interface TrackInfo {
  finish?: ReturnType<typeof buildFinishContext>;
  /** One-lap centreline table, sampled every GEOMETRY_STEP metres on the section-length axis. */
  geometry?: GeometryPoint[];
  geometryStep?: number;
  gateIn: Gate[]; gateOut: Gate[]; next: number[]; chord: number[]; lapLength: number;
  /** Cumulative chord distance at the start of each main-loop section; branch sections stay NaN. */
  sectionDistance?: number[];
  /** One full main-loop length in the same section lengths route.distance uses. */
  lapDistance?: number;
  starts: { section: number; position: Vec; forward: Vec }[];
  /** Temporary map-specific preview of the known R02 jump, kept in an existing observation slot. */
  jumpHint?: number[];
  branchProgress?: { metres: number[]; exits: number[][] };
  /** Native forks and the outgoing branch with the shortest remaining route to the finish. */
  shortcutForks?: BranchFork[];
  /** Starts on a fork or its immediate precursor, used for mixed shortcut practice. */
  shortcutStarts?: { section: number; position: Vec; forward: Vec }[];
}

// Give a parallel route the same total progress as the primary route between
// fork and merge. Keep the physical gates and observation lookahead unchanged.
export function equalizeBranchProgress(exits: number[][], chord: number[], loop: number[]): NonNullable<TrackInfo["branchProgress"]> {
  const main = new Set(loop), used = new Set<number>(), metres = chord.slice();
  const unsupported = () => { throw new Error("Equal branch progress requires disjoint alternatives that join the main loop"); };
  let branches = 0;
  for (const fork of loop) {
    for (const first of exits[fork].slice(1)) {
      const alternate: number[] = [];
      let merge = first;
      while (!main.has(merge)) {
        if (used.has(merge) || exits[merge]?.length !== 1) unsupported();
        used.add(merge);
        alternate.push(merge);
        merge = exits[merge][0];
      }
      let mainLength = 0, s = exits[fork][0], n = 0;
      while (s !== merge && s !== fork && n++ < loop.length) {
        mainLength += chord[s];
        s = exits[s][0];
      }
      const alternateLength = alternate.reduce((total, i) => total + chord[i], 0);
      if (s !== merge || merge === fork || !(mainLength > 0 && alternateLength > 0)) unsupported();
      for (const i of alternate) metres[i] = chord[i] * mainLength / alternateLength;
      branches++;
    }
  }
  if (branches === 0) unsupported();
  return { metres, exits };
}

const dot = (a: Vec, b: Vec) => a.x * b.x + a.y * b.y + a.z * b.z;
const GEOMETRY_STEP = 10;
/** Track width beyond this is treated as open space (the width feature is capped). */
const GEOMETRY_MAX_WIDTH = 30;

/** Resample one section's frame polyline at a local distance. */
function sectionPoint(section: any, distance: number): { x: number; y: number; z: number } | null {
  const frames = section?.frames;
  if (!frames || frames.length < 2) return null;
  const cum: number[] = [0];
  for (let i = 1; i < frames.length; i++) {
    const a = frames[i - 1].position, b = frames[i].position;
    cum.push(cum[i - 1]! + Math.hypot(b.x - a.x, b.z - a.z));
  }
  const total = cum[cum.length - 1]!;
  const d = total > 0 ? ((distance % total) + total) % total : 0;
  let lo = 0, hi = cum.length - 1;
  while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (cum[mid]! <= d) lo = mid; else hi = mid; }
  const a = frames[lo].position, b = frames[hi].position;
  const span = cum[hi]! - cum[lo]!;
  const f = span > 0 ? Math.min(1, Math.max(0, (d - cum[lo]!) / span)) : 0;
  return { x: a.x + (b.x - a.x) * f, y: a.y + (b.y - a.y) * f, z: a.z + (b.z - a.z) * f };
}

/** One-lap centreline geometry: position, tangent, left/right width, signed curvature. */
function buildGeometry(sections: any[], surface: any, loop: number[], sectionDistance: number[], lapDistance: number): GeometryPoint[] {
  const points: GeometryPoint[] = [];
  const pointAt = (progress: number) => {
    const p = ((progress % lapDistance) + lapDistance) % lapDistance;
    let section = loop[0]!;
    for (const s of loop) {
      const base = sectionDistance[s];
      if (Number.isFinite(base) && base <= p) section = s;
      else if (Number.isFinite(base) && base > p) break;
    }
    const base = sectionDistance[section]!;
    return sectionPoint(sections[section], p - base);
  };
  const count = Math.max(1, Math.floor(lapDistance / GEOMETRY_STEP));
  for (let i = 0; i < count; i++) {
    const progress = i * GEOMETRY_STEP;
    const p = pointAt(progress);
    if (!p) continue;
    const before = pointAt(progress - 1), after = pointAt(progress + 1);
    if (!before || !after) continue;
    let tx = after.x - before.x, tz = after.z - before.z;
    const length = Math.hypot(tx, tz) || 1;
    tx /= length; tz /= length;
    const leftX = -tz, leftZ = tx;
    const width = (dx: number, dz: number) => {
      const f = surface.queryBest({ x: p.x, y: p.y + 1, z: p.z }, { x: dx, y: 0, z: dz }, true);
      return Number.isFinite(f) && f <= 1 ? Math.min(GEOMETRY_MAX_WIDTH, f * GEOMETRY_MAX_WIDTH) : GEOMETRY_MAX_WIDTH;
    };
    const left = width(leftX * GEOMETRY_MAX_WIDTH, leftZ * GEOMETRY_MAX_WIDTH);
    const right = width(-leftX * GEOMETRY_MAX_WIDTH, -leftZ * GEOMETRY_MAX_WIDTH);
    const beforeT = pointAt(progress - GEOMETRY_STEP), afterT = pointAt(progress + GEOMETRY_STEP);
    let curvature = 0;
    if (beforeT && afterT) {
      const ax = p.x - beforeT.x, az = p.z - beforeT.z;
      const bx = afterT.x - p.x, bz = afterT.z - p.z;
      const al = Math.hypot(ax, az) || 1, bl = Math.hypot(bx, bz) || 1;
      const cross = (ax / al) * (bz / bl) - (az / al) * (bx / bl);
      curvature = Math.asin(Math.max(-1, Math.min(1, cross))) / GEOMETRY_STEP;
    }
    points.push({ x: p.x, y: p.y, z: p.z, tx, tz, left, right, curvature });
  }
  return points;
}

function floorY(surface: any, x: number, yTop: number, z: number, depth: number): number {
  const f = surface.queryBest({ x, y: yTop, z }, { x: 0, y: -depth, z: 0 }, false);
  return f <= 1 ? yTop - depth * f : NaN;
}

export function buildTrackInfo(env: KartEnv, equalBranches = false): TrackInfo {
  const sections: any[] = env.road.sections, surface = env.world.surface;
  const cache = new Map<any, Gate>();
  const gate = (g: any): Gate => {
    let known = cache.get(g);
    if (known) return known;
    const pts: Vec[] = [...g.triangles[0], ...g.triangles[1]];
    const xs = pts.map(p => p.x), ys = pts.map(p => p.y), zs = pts.map(p => p.z);
    const x = (Math.min(...xs) + Math.max(...xs)) / 2, z = (Math.min(...zs) + Math.max(...zs)) / 2;
    const low = Math.min(...ys);
    const road = floorY(surface, x, low + 12, z, 30);
    const len = Math.hypot(g.normal.x, g.normal.y, g.normal.z) || 1;
    known = { c: { x, y: Number.isNaN(road) ? low : road, z }, n: { x: g.normal.x / len, y: g.normal.y / len, z: g.normal.z / len } };
    cache.set(g, known);
    return known;
  };
  const gateIn = sections.map(s => gate(s.incoming[0].gate));
  // A branch's terminal sections have no outgoing edge. They are off the main loop
  // (the lap closes without them), so give them a self-referential no-op gate/next:
  // chord becomes 0 and they contribute nothing, instead of crashing on [0].gate.
  const gateOut = sections.map(s => gate((s.outgoing[0] ?? s.incoming[0]).gate));
  const next = sections.map((s, i) => (s.outgoing[0]?.section ?? i) as number);
  const chord = sections.map((_, i) => Math.hypot(gateOut[i].c.x - gateIn[i].c.x, gateOut[i].c.y - gateIn[i].c.y, gateOut[i].c.z - gateIn[i].c.z));
  let lapLength = 0;
  const loop: number[] = [];
  for (let s = env.road.firstSection, guard = 0; guard <= sections.length; guard++) {
    loop.push(s); lapLength += chord[s]; s = next[s];
    if (s === env.road.firstSection) break;
  }
  const sectionDistance = new Array<number>(sections.length).fill(NaN);
  let cumulative = 0;
  for (const s of loop) { sectionDistance[s] = cumulative; cumulative += sections[s]!.length; }
  // Branch sections are off the main loop, but the engine's section table still
  // carries a distance for the ones it walks (and the KSV projection uses the
  // same axis).  Give the rest one from their upstream section so practice
  // episodes keep a usable route progress on a shortcut too.
  sections.forEach((s, i) => { if (Number.isNaN(sectionDistance[i]!) && Number.isFinite(s.distance)) sectionDistance[i] = s.distance; });
  for (let pass = 0; pass <= sections.length; pass++) {
    let grew = false;
    sections.forEach((s, i) => {
      const base = sectionDistance[i]!;
      if (Number.isFinite(base)) {
        for (const edge of s.outgoing ?? []) {
          const t = edge.section as number;
          if (Number.isNaN(sectionDistance[t]!)) { sectionDistance[t] = base + s.length; grew = true; }
        }
      }
      // A dead-end stub has no outgoing edge; take the furthest upstream value.
      if (Number.isNaN(sectionDistance[i]!)) {
        let best = NaN;
        for (const edge of s.incoming ?? []) {
          const from = edge.section as number, d = sectionDistance[from]!;
          if (!Number.isFinite(d)) continue;
          const at = d + sections[from]!.length;
          best = Number.isNaN(best) ? at : Math.min(best, at);
        }
        if (!Number.isNaN(best)) { sectionDistance[i] = best; grew = true; }
      }
    });
    if (!grew) break;
  }
  const starts: TrackInfo["starts"] = [];
  for (const s of loop) {
    const g = gateIn[s], h = Math.hypot(g.n.x, g.n.z);
    if (h < 0.5) continue;
    const forward = { x: g.n.x / h, y: 0, z: g.n.z / h };
    const x = g.c.x + forward.x * 4, z = g.c.z + forward.z * 4;
    const y = floorY(surface, x, g.c.y + 4, z, 10);
    const ahead = floorY(surface, x + forward.x * 10, g.c.y + 5, z + forward.z * 10, 12);
    if (Number.isNaN(y) || Number.isNaN(ahead)) continue;
    starts.push({ section: s, position: { x, y, z }, forward });
  }
  const info: TrackInfo = { gateIn, gateOut, next, chord, lapLength, sectionDistance, lapDistance: cumulative, starts,
    finish: buildFinishContext(sections, env.road.firstSection) };
  info.geometry = buildGeometry(sections, surface, loop, sectionDistance, cumulative);
  info.geometryStep = GEOMETRY_STEP;
  info.shortcutForks = shortestBranchForks(sections, env.road.firstSection);
  const shortcutSections = new Set<number>();
  for (const fork of info.shortcutForks) {
    shortcutSections.add(fork.section);
    sections.forEach((section, index) => {
      if (section.outgoing.some((edge: { section: number }) => edge.section === fork.section))
        shortcutSections.add(index);
    });
  }
  info.shortcutStarts = starts.filter(start => shortcutSections.has(start.section));
  const headings = loop.map(i => Math.atan2(gateOut[i]!.c.z - gateIn[i]!.c.z,
    gateOut[i]!.c.x - gateIn[i]!.c.x));
  let lastTurn = -1;
  for (let i = 0; i < loop.length; i++) {
    const previous = headings[(i + loop.length - 1) % loop.length]!;
    const delta = Math.abs(Math.atan2(Math.sin(headings[i]! - previous), Math.cos(headings[i]! - previous)));
    if (delta > 0.12) lastTurn = i;
  }
  if (lastTurn >= 0) {
    const guard = new Set<number>();
    for (let i = lastTurn + 1; i < loop.length; i++) guard.add(loop[i]!);
    info.finishDriftGuard = guard;
  }
  if (env.trackId.toLowerCase() === "northeu_r02") {
    // The DJ strip is in section 35; expose an early cue one section before it.
    info.jumpHint = sections.map((_, i) => i === 34 ? 0.5 : i === 35 ? 1 : 0);
  }
  if (equalBranches) {
    const exits = sections.map(s => s.outgoing.map((e: { section: number }) => e.section));
    info.branchProgress = equalizeBranchProgress(exits, chord, loop);
  }
  return info;
}

/** The engine's id for an ordinary booster in a speed slot (driving/booster-state.ts). */
const BOOSTER_SLOT = 6;

export interface RlOptions {
  /** Practice starts face opposite the route so holding reverse moves along the route. */
  reverseStart?: boolean;
  finishAware?: boolean;
  finishDriftGuard?: boolean;
  repeat: number; maxSteps: number; officialProb: number; rng: () => number;
  /** Metres of progress credited for filling the drift gauge once (0 = progress is the only reward). */
  gaugeReward?: number;
  /** Metres of progress credited when a mini-boost starts (0 = off). */
  miniBoostReward?: number;
  /** Metres of progress per km/h of exceed speed gain above the minimum threshold (0 = off). */
  lowSpeedExceedReward?: number;
  /** Metres of progress credited once when the race-start booster fires inside the start window (0 = off). */
  startBoostReward?: number;
  /** Metres of progress per decision at full forward speed while drifting (0 = off). */
  driftRetentionReward?: number;
  /** Metres charged per decision while drifting with a full gauge, before the gauge turns into a booster (0 = off). */
  gaugeFullDriftPenalty?: number;
  /** Metres charged when an exceed activation gains less than 2 km/h in its 0.4 s window (0 = off). */
  exceedWastePenalty?: number;
  /** Metres of progress taken off for every decision that touches a wall (0.4 when not given). */
  wallPenalty?: number;
  /** Practice starts begin in mid-race conditions (moving, some gauge, up to two boosters in stock) instead of at rest. */
  flyingStart?: boolean;
  /** Replay/BC: official resets start with no keys held during the countdown.
   *  Expert fingerprints were recorded from a plain reset; the training default holds up,
   *  which changes the GO state and makes an open-loop replay diverge. */
  expertStart?: boolean;
  /** Held+Pulse expert actions (uint16). With RSI, official resets fast-forward to a
   *  random snapshot along this run and continue from there. */
  rsiActions?: Uint16Array;
  rsiProbability?: number;
  rsiEpisodeSteps?: number;
  /** When set, practice starts use only this section (instead of a random one). Official starts are unaffected. */
  startSection?: number;
  /** Extra wall cost applied only when a collision touches one of these route sections. */
  localWallPenalty?: number;
  localSectionStart?: number;
  localSectionEnd?: number;
  /**
   * Metres of progress taken off for every km/h of speed lost in a decision that touches a wall (0 or absent = off).
   * wallPenalty charges per touching decision, and a head-on hit at 260 km/h touches for one decision only, so it cost
   * no more than brushing a wall. This one charges a hit by how hard it is; brushing a wall costs next to nothing.
   */
  wallSpeedPenalty?: number;
  /** Metres of progress credited once when a fork takes its shortest remaining branch (0 = off). */
  shortcutReward?: number;
  /** Metres of progress charged once when a fork takes any other branch (0 = off). */
  shortcutPenalty?: number;
  /** Share of practice resets that start on a shortcut fork or its precursor (0 = off). */
  shortcutPractice?: number;
  /** A real KSV run used as a pace and racing-line target (off when absent). */
  ksvReference?: KsvReference;
  /** Extra metres per metre gained against the reference at the same race time (0 = off). */
  ksvTimeReward?: number;
  /** Extra metres per metre driven near the reference line (0 = off). */
  ksvRouteReward?: number;
  /** Checkpoint-only reward: gate/split/finish reward plus pace and timing shaping, replacing the base progress reward. */
  checkpointReward?: boolean;
}

export class RlEnv {
  readonly obs: Float32Array;
  readonly env: KartEnv;
  steps = 0; progress = 0; outcome = 0; raceMs = 0; speedKmh = 0;
  private episodeLimit = 0;
  private checkpointRewardDelta = 0; private checkpointCount = 0;
  private checkpointIndex = 0; private checkpointRefAnchor = 0; private checkpointAgentAnchor = 0;
  /** Diagnostic only: the KSV part of the last decision's reward. */
  ksvReward = 0;
  /** Diagnostic only: whether each KSV term ran in the last decision. */
  ksvPaceOn = false; ksvLineOn = false;
  private readonly surface: any;
  private readonly rays: Pick<RayGrid, "queryBest">;
  private base = 0; private section = 0; private potential = 0; private start = 0;
  private best = 0; private bestStep = 0; private official = false; private wall = false;
  private prev = [0, 0, 0, 0, 0];
  private gauge = 0; private boosters = 0; private miniBoostActive = false; private missingGroundSteps = 0;
  private shortcutBonus = 0;
  private lastRouteDistance = 0; private lastRaceMs = 0;
  private rescuesSeen = 0; private rescues = 0;
  private bestDistance = 0; private rescueGrace = 0; private guardLap = 0;
  private creepStep = 0; private creepProgress = 0;
  /** Practice-only ghost clock: reference time and env time at the same point. */
  private ksvAnchorMs = NaN; private ksvAnchorRaceMs = NaN;
  private readonly shortcutPreferred = new Map<number, number>();
  private readonly shortcutAwarded = new Set<string>();
  /** Lifetime shortcut diagnostics; intentionally survive episode resets. */
  readonly shortcutEntries = new Map<number, number>();
  readonly shortcutChoices = new Map<number, number>();
  private exceeding = false;
  private startBoosted = false;
  private readonly exceedReward = new ExceedRewardTracker();
  private readonly a: Vec = { x: 0, y: 0, z: 0 }; private readonly b: Vec = { x: 0, y: 0, z: 0 };
  private readonly down7: Vec = { x: 0, y: -7, z: 0 }; private readonly downFall: Vec = { x: 0, y: -FALL_PROBE_M, z: 0 };

  constructor(shared: KartEnv, readonly info: TrackInfo, readonly options: RlOptions) {
    this.obs = new Float32Array(FINISH_OBS_DIM);
    this.env = new KartEnv({ track: "", param: "", laps: shared.laps, share: shared });
    this.surface = shared.world.surface;
    this.rays = rayGridFor(this.surface);
    for (const fork of info.shortcutForks ?? []) this.shortcutPreferred.set(fork.section, fork.preferred);
  }

  reset(forceOfficial?: boolean): Float32Array {
    const { rng } = this.options, { starts } = this.info;
    this.official = forceOfficial ?? (starts.length === 0 || rng() < this.options.officialProb);
    if (this.official) this.env.reset(this.options.expertStart ? undefined :
      () => ({ left: false, right: false, up: true, down: false, drift: false, boost: false, exceed: false }));
    else {
      // A pinned practice section narrows the pool to that section's start (if it has one).
      // No pin: identical to before. Pin to a section without a start: same random pool (safe fallback).
      const shortcutPractice = this.options.startSection === undefined && this.options.shortcutPractice &&
        this.info.shortcutStarts?.length && rng() < this.options.shortcutPractice;
      const pool = this.options.startSection === undefined
        ? shortcutPractice ? this.info.shortcutStarts! : starts
        : starts.filter((p: any) => p.section === this.options.startSection);
      const use = pool.length ? pool : starts;
      const s = use[Math.floor(rng() * use.length) % use.length]!;
      const side = (rng() * 2 - 1) * 2.5, turn = (rng() * 2 - 1) * 0.15;
      const rx = s.forward.z, rz = -s.forward.x;
      let x = s.position.x + rx * side, z = s.position.z + rz * side;
      let y = floorY(this.surface, x, s.position.y + 3, z, 7);
      if (Number.isNaN(y)) { x = s.position.x; z = s.position.z; y = s.position.y; }
      const c = Math.cos(turn), sn = Math.sin(turn);
      const direction = this.options.reverseStart ? -1 : 1;
      const forward = { x: direction * (s.forward.x * c + rx * sn), y: 0, z: direction * (s.forward.z * c + rz * sn) };
      this.env.resetAt(s.section, { position: { x, y, z }, forward, up: { x: 0, y: 1, z: 0 } });
      if (this.options.finishAware) {
        // Cover all race phases, including the final lap, without fabricating a finish.
        const route = this.env.world.getRouteState(this.env.v);
        this.env.world.routeStates.set(this.env.v, { ...route, lap: 1 + Math.floor(rng() * this.env.laps) });
      }
      if (this.options.flyingStart) {
        const v = this.env.v, speed = (120 + rng() * 100) / 3.6, velocity = v.body.linearVelocity;
        velocity.x = forward.x * speed; velocity.y = 0; velocity.z = forward.z * speed;
        // The gauge and the booster stock live in the runtime; state.* only mirrors them.
        v.runtime.committedGauge = Math.fround(rng() * 0.95 * Math.max(v.tuning.driftMaxGauge, 1));
        for (let k = Math.floor(rng() * 3); k > 0; k--) {
          const empty = v.runtime.speedSlots.indexOf(-1);
          if (empty >= 0) v.runtime.speedSlots[empty] = BOOSTER_SLOT;
        }
        v.state.boostGauge = v.mainGaugeRatio();
        v.state.nitro = v.runtime.speedSlots.filter((slot: number) => slot === BOOSTER_SLOT).length;
      }
    }
    this.section = this.env.world.getRouteState(this.env.v).section;
    this.base = 0; this.steps = 0; this.outcome = 0; this.raceMs = 0; this.wall = false; this.missingGroundSteps = 0;
    this.ksvReward = 0;
    this.shortcutBonus = 0; this.shortcutAwarded.clear();
    this.ksvAnchorMs = NaN; this.ksvAnchorRaceMs = NaN;
    this.rescuesSeen = this.env.rescues; this.rescues = 0;
    this.rescueGrace = 0;
    this.creepStep = 0; this.creepProgress = 0;
    this.prev = [0, 0, 0, 0, 0];
    this.gauge = Math.min(this.env.v.state.boostGauge, 1); this.boosters = this.env.v.state.nitro;
    this.miniBoostActive = this.env.v.runtime.physicsState === 2;
    this.startBoosted = false;
    this.exceeding = !!this.env.v.runtime.instantAccelerationActive;
    this.exceedReward.reset(this.exceeding);
    this.potential = this.start = this.best = this.local(); this.bestStep = 0; this.progress = 0;
    this.checkpointRewardDelta = 0; this.checkpointCount = 0;
    this.checkpointIndex = this.section;
    const route = this.env.world.getRouteState(this.env.v);
    this.lastRouteDistance = this.routeProgressOf(route);
    this.bestDistance = route.distance;
    this.guardLap = route.lap;
    this.lastRaceMs = this.env.now - this.env.startAt;
    {
      const startProgress = (this.info.sectionDistance?.[this.section] ?? 0) +
        Math.max(0, route.lap - 1) * (this.info.lapDistance ?? this.info.lapLength);
      this.checkpointRefAnchor = this.options.ksvReference?.firstTimeAt(startProgress) ?? 0;
      this.checkpointAgentAnchor = this.lastRaceMs;
      if (this.official && this.options.checkpointReward) {
        this.checkpointRewardDelta += CHECKPOINT_BONUS;
        this.checkpointCount = 1;
      }
    }
    this.episodeLimit = 0;
    const rsi = this.options.rsiActions;
    if (rsi && this.official && rsi.length > 400 && rng() < (this.options.rsiProbability ?? 0.7)) {
      // Reference State Initialization: replay the expert to a random snapshot, then
      // rewind the reward/bookkeeping so the policy episode starts there.
      const slots = Math.max(1, Math.floor((rsi.length - 400) / 50));
      const start = 50 + 50 * Math.floor(rng() * slots);
      for (let i = 0; i < start; i++) this.step(rsi[i]!, true);
      this.rewindEpisode();
      this.episodeLimit = this.options.rsiEpisodeSteps ?? 1200;
    }
    this.observe();
    return this.obs;
  }

  /** Start a policy episode at the current (expert-replayed) state, keeping the kart
   *  state and the last action observation but zeroing reward/progress counters. */
  private rewindEpisode(): void {
    const route = this.env.world.getRouteState(this.env.v);
    this.section = route.section;
    this.base = 0; this.steps = 0; this.outcome = 0; this.raceMs = 0; this.wall = false;
    this.missingGroundSteps = 0; this.ksvReward = 0;
    this.shortcutBonus = 0; this.shortcutAwarded.clear();
    this.ksvAnchorMs = NaN; this.ksvAnchorRaceMs = NaN;
    this.rescuesSeen = this.env.rescues; this.rescues = 0; this.rescueGrace = 0;
    this.creepStep = 0; this.creepProgress = 0;
    this.gauge = Math.min(this.env.v.state.boostGauge, 1); this.boosters = this.env.v.state.nitro;
    this.miniBoostActive = this.env.v.runtime.physicsState === 2;
    this.startBoosted = true;
    this.exceeding = !!this.env.v.runtime.instantAccelerationActive;
    this.exceedReward.reset(this.exceeding);
    this.potential = this.start = this.best = this.local(); this.bestStep = 0; this.progress = 0;
    this.checkpointRewardDelta = 0; this.checkpointCount = 0; this.checkpointIndex = this.section;
    this.lastRouteDistance = this.routeProgressOf(route);
    this.bestDistance = route.distance; this.guardLap = route.lap;
    this.lastRaceMs = this.env.now - this.env.startAt;
    const startProgress = (this.info.sectionDistance?.[this.section] ?? 0) +
      Math.max(0, route.lap - 1) * (this.info.lapDistance ?? this.info.lapLength);
    this.checkpointRefAnchor = this.options.ksvReference?.firstTimeAt(startProgress) ?? 0;
    this.checkpointAgentAnchor = this.lastRaceMs;
    if (this.options.checkpointReward) {
      this.checkpointRewardDelta += CHECKPOINT_BONUS;
      this.checkpointCount = 1;
    }
    this.observe();
  }

  /** Cumulative route progress in metres, on the section-length axis used by KSV references.
   *
   *  Do not confuse this with RlEnv.progress / episode_m, which accumulates gate chords
   *  and is ~7422 m for two laps on village_R01; the KSV/line axis is ~6909.5 m.
   *
   *  An official race's route.distance already spans laps (completedDistance keeps
   *  growing across the lap counter), so use it directly.  Practice resets warp the
   *  kart mid-track without rebasing that counter, so rebuild the value from the
   *  main-loop section table and the lap number; that is also what the KSV line
   *  reference and the pace target are indexed by.
   */
  private routeProgressOf(route: { section: number; lap: number; localDistance: number; distance: number }): number {
    if (this.official) return route.distance;
    const base = this.info.sectionDistance?.[route.section];
    return Number.isFinite(base)
      ? base! + route.localDistance + Math.max(0, route.lap - 1) * (this.info.lapDistance ?? this.info.lapLength)
      : route.distance;
  }

  private local(): number {
    const s = this.section, p = this.env.v.body.position, gi = this.info.gateIn[s]!, go = this.info.gateOut[s]!;
    const a = Math.max(0, (p.x - gi.c.x) * gi.n.x + (p.y - gi.c.y) * gi.n.y + (p.z - gi.c.z) * gi.n.z);
    const b = Math.max(0, (go.c.x - p.x) * go.n.x + (go.c.y - p.y) * go.n.y + (go.c.z - p.z) * go.n.z);
    return a + b > 1e-6 ? (this.info.branchProgress?.metres ?? this.info.chord)[s]! * a / (a + b) : 0;
  }

  private follow(): void {
    const route = this.env.world.getRouteState(this.env.v);
    const s = route.section;
    if (s === this.section) return;
    const from = this.section;
    const branch = this.info.branchProgress;
    if (branch) {
      if (branch.exits[this.section].includes(s)) this.base += branch.metres[this.section]!;
      else if (branch.exits[s].includes(this.section)) this.base -= branch.metres[s]!;
    } else if (this.info.next[this.section] === s) this.base += this.info.chord[this.section]!;
    else if (this.info.next[s] === this.section) this.base -= this.info.chord[s]!;
    const shortcutKey = `${route.lap}:${from}`;
    const preferred = this.shortcutPreferred.get(from);
    if (preferred !== undefined)
      this.shortcutChoices.set(from, (this.shortcutChoices.get(from) ?? 0) + 1);
    if (preferred === s) {
      this.shortcutEntries.set(from, (this.shortcutEntries.get(from) ?? 0) + 1);
    }
    if (preferred !== undefined && !this.shortcutAwarded.has(shortcutKey)) {
      this.shortcutAwarded.add(shortcutKey);
      if (preferred === s) {
        if (this.options.shortcutReward)
          this.shortcutBonus += REWARD_PER_M * this.options.shortcutReward;
      } else if (this.options.shortcutPenalty) {
        this.shortcutBonus -= REWARD_PER_M * this.options.shortcutPenalty;
      }
    }
    this.section = s;
    if (this.options.checkpointReward && this.info.sectionDistance) {
      // Ordered gates: only a forward transition to the next section counts.
      // Backward crossings and off-loop branch sections are ignored.
      if (this.info.next[from] === s && s < CHECKPOINT_COUNT) {
        const checkpointProgress = this.info.sectionDistance[s];
        const expected = (this.checkpointIndex + 1) % CHECKPOINT_COUNT;
        if (s === expected && checkpointProgress !== undefined && Number.isFinite(checkpointProgress)) {
          const lapIndex = Math.max(0, route.lap - 1);
          const progress = checkpointProgress + lapIndex * (this.info.lapDistance ?? this.info.lapLength);
          const split = this.options.ksvReference?.firstTimeAt(progress);
          const raceMs = this.env.now - this.env.startAt;
          const splitDelta = split === null || split === undefined ? 0 :
            // Official races share the reference clock from GO.  Anchoring at reset
            // would charge the -480 ms countdown to every gate; practice resets have
            // no race clock, so they keep the relative anchor.
            this.official ? split - raceMs :
            (split - this.checkpointRefAnchor) - (raceMs - this.checkpointAgentAnchor);
          // Cold start: clamp a slow gate's penalty so crossing a gate is always net positive.
          // A slow gate must never cost more than the completion bonus, or the
          // policy learns to crash/stall to stop the negative clock.  Cap the
          // fast side so one shortcut jump cannot swamp the batch.
          const splitSeconds = Math.max(-0.5, Math.min(3, splitDelta / 1000));
          this.checkpointRewardDelta += CHECKPOINT_BONUS + SPLIT_TIME_WEIGHT * splitSeconds;
          this.checkpointCount++;
        }
        this.checkpointIndex = s;
      }
    }
  }

  /** Returns [reward, done] with done 0 = running, 1 = terminated, 2 = time-limit truncated. */
  actionFor(action: number): number {
    return this.options.finishDriftGuard !== false && this.options.finishAware === true
      ? applyFinishDriftDistanceGuard(action, this.obs, true, this.env.v.displaySpeedKmh(), this.env.v.tuning.normalBoosterTime, decodeAction, encodeAction)
      : action;
  }

  step(action: number, heldPulse = false): [number, number] {
    let keys: Keys, steer: number, accel: number, drift: number, boost: number, exceed: number;
    let stepOnce: (tick: number) => ReturnType<KartEnv["step"]>;
    if (heldPulse) {
      const decoded = decodeHeldPulse(action, this.env.held);
      keys = decoded.keys;
      steer = decoded.steer; accel = decoded.accel; drift = decoded.drift; boost = decoded.boost; exceed = decoded.exceed;
      // The first tick of the decision carries the Held+Pulse edges; a longer
      // repeat holds the resulting keys for the remaining ticks.
      stepOnce = (tick) => tick === 0 ? this.env.stepEdges(decoded.edges, decoded.held) : this.env.step(decoded.held);
    } else {
      action = this.actionFor(action);
      [steer, accel, drift, boost, exceed] = decodeAction(action);
      keys = { left: steer === 1 || steer === 3, right: steer === 2 || steer === 3, up: accel === 1, down: accel === 2, drift: drift === 1, boost: boost === 1,
        exceed: exceed === 1 };
      stepOnce = () => this.env.step(keys);
    }
    const sectionBefore = this.section;
    let wall = false, ended = "";
    for (let i = 0; i < this.options.repeat; i++) {
      const o = stepOnce(i);
      wall ||= o.wall;
      this.follow();
      if (o.done) { ended = o.done; this.raceMs = o.raceMs; break; }
    }
    this.steps++;
    this.wall = wall;
    this.prev = [steerObservation(steer, this.prev[0]!), accel === 1 ? 1 : accel === 2 ? -1 : 0, drift, boost, exceed];
    const potential = this.base + this.local();
    let rescued = 0;
    if (this.env.rescues > this.rescuesSeen) {
      rescued = this.env.rescues - this.rescuesSeen;
      this.rescuesSeen = this.env.rescues;
      this.rescues += rescued;
    }
    const route = this.env.world.getRouteState(this.env.v);
    const routeDistance = route.distance;
    // Cumulative progress for the KSV line, checkpoint anchors and the pace target.
    // Official route.distance already spans laps; practice is rebuilt from sections.
    const routeProgress = this.routeProgressOf(route);
    const raceMs = this.env.now - this.env.startAt;
    const localStart = this.options.localSectionStart ?? -1, localEnd = this.options.localSectionEnd ?? -1;
    const localWall = wall && localStart >= 0 && localEnd >= localStart &&
      ((sectionBefore >= localStart && sectionBefore <= localEnd) ||
       (this.section >= localStart && this.section <= localEnd));
    const wallPenalty = ((this.options.wallPenalty ?? WALL_PENALTY_M) +
      (localWall ? (this.options.localWallPenalty ?? 0) : 0)) * this.options.repeat / PENALTY_TICKS;
    // Keep every penalty in one variable: checkpointReward below replaces `reward`,
    // so penalties added only to the base reward would silently disappear.
    let penalty = wall ? REWARD_PER_M * wallPenalty : 0;
    let reward = REWARD_PER_M * (potential - this.potential) - penalty;
    if (rescued) {
      const rescueCost = REWARD_PER_M * RESCUE_PENALTY_M * rescued;
      penalty += rescueCost;
      reward -= rescueCost;
      // The rescue teleports the kart back to the section start; that jump is
      // the game's, not reversing, so it must not trip the reverse guard.
      this.best = potential; this.bestStep = this.steps;
      this.bestDistance = routeDistance;
      this.rescueGrace = 3;
      this.creepStep = this.steps;
    }
    // A new lap resets route.distance, which is not reversing; a rescue in the
    // same decision gets its grace even when that rescue crosses the lap line.
    const guard = advanceReverseGuard({ bestDistance: this.bestDistance,
      rescueGrace: this.rescueGrace, guardLap: this.guardLap },
    routeDistance, route.lap, rescued, REVERSE_LIMIT_M);
    this.bestDistance = guard.bestDistance; this.rescueGrace = guard.rescueGrace;
    this.guardLap = guard.guardLap;
    const reversed = guard.reversed;
    if (wall && this.options.wallSpeedPenalty) {
      // this.speedKmh is still the speed before this decision (observe() below refreshes it).
      const hitCost = REWARD_PER_M * this.options.wallSpeedPenalty *
        Math.max(0, this.speedKmh - this.env.v.displaySpeedKmh());
      penalty += hitCost;
      reward -= hitCost;
    }
    if (this.options.ksvReference) {
      this.ksvReward = 0;
      this.ksvPaceOn = false; this.ksvLineOn = false;
      // One decision can cover at most repeat * 16 ms at 432 km/h.  A larger
      // route jump is a reset/teleport, not driving, and must not print reward.
      const cap = this.options.repeat * 0.016 * 120;
      const aiDelta = Math.max(-cap, Math.min(cap, routeProgress - this.lastRouteDistance));
      if (PACE_MODE !== "pos" && this.options.ksvTimeReward && !this.official && Number.isNaN(this.ksvAnchorMs)) {
        // Practice resets put the kart at a standstill somewhere on the lap, so
        // there is no race clock to compare.  Once it is rolling, line the
        // ghost clock up with the moment the reference passed this spot; from
        // there the pace comparison is fair for the rest of the episode.
        const speed = this.env.v.displaySpeedKmh();
        if (aiDelta > 0 && speed >= 50 && routeProgress >= 0 &&
            routeProgress <= this.options.ksvReference.finishProgress) {
          const at = this.options.ksvReference.firstTimeAt(routeProgress);
          this.ksvAnchorMs = at ?? Infinity;
          this.ksvAnchorRaceMs = raceMs;
        }
      }
      if (this.options.ksvTimeReward) {
        const ref = this.options.ksvReference;
        let refDelta = 0, paceReady = false;
        if (PACE_MODE === "pos") {
          // Compare with the reference's speed at the same route progress, not at
          // the same wall-clock time.  raceMs is not part of the observation, so
          // the time-based term injected noise the critic could not explain.
          if (routeProgress >= 0 && routeProgress <= ref.finishProgress) {
            refDelta = Math.max(0, Math.min(cap, (ref.speedAt(routeProgress) / 3.6) * this.options.repeat * 0.016));
            paceReady = true;
          }
        } else if (this.official || Number.isFinite(this.ksvAnchorMs)) {
          const rawDelta = this.official
            ? ref.progressAt(raceMs) - ref.progressAt(this.lastRaceMs)
            : ref.progressAt(this.ksvAnchorMs + raceMs - this.ksvAnchorRaceMs) -
              ref.progressAt(this.ksvAnchorMs + this.lastRaceMs - this.ksvAnchorRaceMs);
          // A shortcut join jumps the reference hundreds of metres in one sample;
          // an unclamped jump would swamp the whole batch with one huge negative.
          refDelta = Math.max(-cap, Math.min(cap, rawDelta));
          paceReady = true;
        }
        if (paceReady) {
          const extra = REWARD_PER_M * this.options.ksvTimeReward * (aiDelta - refDelta);
          reward += extra;
          this.ksvReward += extra;
          this.ksvPaceOn = true;
        }
      }
      if (this.options.ksvRouteReward && aiDelta > 0 && routeProgress >= 0 &&
          routeProgress <= this.options.ksvReference.finishProgress) {
        const p = this.env.v.body.position;
        // Compare with the line within ten metres of this progress: the kart
        // may be a little ahead or behind the reference in the same corner.
        const distance = this.options.ksvReference.distanceNear(routeProgress, p.x, p.z, 10);
        if (Number.isFinite(distance)) {
          // Signed line score: +1 on the line, 0 about 4.7 m away, -1 far off.
          // A one-sided bonus made ignoring the line free, so the policy kept
          // its own faster-but-wide line.
          const closeness = 2 * Math.exp(-(distance * distance) / (2 * 4 * 4)) - 1;
          const extra = REWARD_PER_M * this.options.ksvRouteReward * aiDelta * closeness;
          reward += extra;
          this.ksvReward += extra;
          this.ksvLineOn = true;
        }
      }
    } else {
      this.ksvReward = 0;
      this.ksvPaceOn = false; this.ksvLineOn = false;
    }
    // Timing shaping for gauge / mini-boost / start boost / drift is kept out
    // of the base progress reward because checkpoint mode replaces that reward;
    // fold it into `shaping` so it survives the replacement.
    let shaping = 0;
    if (this.options.gaugeReward) {
      // A gauge that fills turns into a booster (no net change); spending a booster is not a loss.
      const st = this.env.v.state, gauge = Math.min(st.boostGauge, 1), boosters = st.nitro;
      shaping += REWARD_PER_M * this.options.gaugeReward * (gauge - this.gauge + Math.max(0, boosters - this.boosters));
      this.gauge = gauge; this.boosters = boosters;
    }
    const miniBoostActive = this.env.v.runtime.physicsState === 2;
    if (this.options.miniBoostReward && miniBoostActive && !this.miniBoostActive)
      shaping += REWARD_PER_M * this.options.miniBoostReward;
    this.miniBoostActive = miniBoostActive;
    // Start booster: pressing forward during the first 100 ms fires the game's race booster.
    if (!this.startBoosted && this.official && this.env.v.runtime.physicsState === 1 &&
        this.env.now - this.env.startAt <= 100 + this.options.repeat * 16) {
      this.startBoosted = true;
      if (this.options.startBoostReward) shaping += REWARD_PER_M * this.options.startBoostReward;
    }
    const st = this.env.v.state;
    if (this.options.driftRetentionReward && st.drifting)
      shaping += REWARD_PER_M * this.options.driftRetentionReward *
        Math.max(0, Math.min(1, st.forwardSpeed / 60)) * (this.options.repeat / 2);
    if (this.options.gaugeFullDriftPenalty && st.drifting && st.boostGauge >= 1)
      shaping -= REWARD_PER_M * this.options.gaugeFullDriftPenalty * (this.options.repeat / 2);
    const exceeding = !!this.env.v.runtime.instantAccelerationActive;
    let exceedShaping = REWARD_PER_M * this.exceedReward.update(exceeding, this.speedKmh,
      this.env.v.displaySpeedKmh(), this.options.repeat, this.options.lowSpeedExceedReward ?? 0);
    if (this.options.exceedWastePenalty && this.exceedReward.justEnded && this.exceedReward.lastGain < 2)
      exceedShaping -= REWARD_PER_M * this.options.exceedWastePenalty;
    shaping += exceedShaping;
    reward += shaping;
    this.exceeding = exceeding;
    const shortcutBonus = this.shortcutBonus;
    this.shortcutBonus = 0;
    reward += shortcutBonus;
    if (this.options.checkpointReward) {
      // checkpointReward replaces the base progress reward; carry over the
      // penalties and the shortcut bonus so walls/rescues/shortcuts still teach.
      let checkpointReward = this.ksvReward + this.checkpointRewardDelta + shaping -
        penalty + shortcutBonus;
      this.checkpointRewardDelta = 0;
      if (this.env.done === "finished" && this.options.ksvReference && this.official) {
        checkpointReward += FINISH_BONUS + FINISH_TIME_WEIGHT *
          (this.options.ksvReference.timeMs - this.raceMs) / 1000;
      }
      reward = checkpointReward;
    }
    // Direct time objective: every decision costs the same, so a shorter race
    // always returns more. Pair it with a finish bonus larger than the time
    // cost of the longest allowed episode, or stopping early would pay.
    if (TIME_PENALTY && this.official) reward -= TIME_PENALTY;
    this.potential = potential;
    this.lastRouteDistance = routeProgress;
    this.lastRaceMs = raceMs;
    this.progress = potential - this.start;
    if (rescued) this.creepProgress = this.progress;
    const creepWindow = decisionsFor(CREEP_TICKS, this.options.repeat);
    const creeped = this.steps - this.creepStep >= creepWindow &&
      this.progress - this.creepProgress < CREEP_MIN_M;
    if (this.steps - this.creepStep >= creepWindow) {
      this.creepStep = this.steps; this.creepProgress = this.progress;
    }
    if (potential > this.best + 1) { this.best = potential; this.bestStep = this.steps; }
    const below = this.observe();
    this.missingGroundSteps = below <= 1 ? 0 : this.missingGroundSteps + 1;
    let done = 0;
    if (ended === "finished") { this.outcome = OUTCOME.finished; done = 1; }
    else if (ended === "fell" || this.missingGroundSteps > decisionsFor(MISSING_GROUND_GRACE_TICKS, this.options.repeat)) {
      this.outcome = OUTCOME.fell; reward -= FALL_PENALTY; done = 1;
    }
    else if (rescued && this.rescues >= RESCUE_LIMIT) {
      // Three rescues means the kart is looping into the same hole; end the
      // episode instead of spending twenty seconds rescuing it again.
      this.outcome = OUTCOME.fell; reward -= FALL_PENALTY; done = 1;
    }
    else if (reversed) {
      this.outcome = OUTCOME.stuck; reward -= STALL_PENALTY; done = 1;
    }
    else if (ended === "stuck") { this.outcome = OUTCOME.stuck; reward -= STALL_PENALTY; done = 1; }
    else if (this.steps - this.bestStep > decisionsFor(STALL_TICKS, this.options.repeat)) {
      this.outcome = OUTCOME.noProgress; reward -= STALL_PENALTY; done = 1;
    }
    else if (creeped) {
      // Grinding a wall at walking pace is not driving; stop the episode so a
      // diagnostic replay shows the stall instead of five minutes of it.
      this.outcome = OUTCOME.noProgress; reward -= STALL_PENALTY; done = 1;
    }
    else if (this.steps >= (this.episodeLimit || (this.options.finishAware && this.official
      ? Math.max(this.options.maxSteps, Math.trunc(300 / (this.options.repeat * 0.016)))
      : this.options.maxSteps))) { this.outcome = OUTCOME.truncated; done = 2; }
    return [reward, done];
  }

  /** Fills this.obs; returns the floor-probe fraction under the car (Infinity = nothing below). */
  private observe(): number {
    const o = this.obs, env = this.env, v = env.v, st = v.state, body = v.body, p: Vec = body.position;
    let fx = body.forward.x, fz = body.forward.z, h = Math.hypot(fx, fz) || 1; fx /= h; fz /= h;
    let rx = body.right.x, rz = body.right.z; h = Math.hypot(rx, rz) || 1; rx /= h; rz /= h;
    this.a.x = p.x; this.a.y = p.y + 1; this.a.z = p.z;
    const below = this.rays.queryBest(this.a, this.downFall, false);
    const ground = below <= 1 ? p.y + 1 - FALL_PROBE_M * below : p.y;
    this.speedKmh = v.displaySpeedKmh();
    let i = 0;
    o[i++] = st.forwardSpeed / 60; o[i++] = st.lateralSpeed / 20; o[i++] = body.linearVelocity.y / 20;
    o[i++] = Math.max(-2, Math.min(2, st.yawRate / 3)); o[i++] = body.forward.y * 2; o[i++] = body.right.y * 2;
    o[i++] = st.steering * 5; o[i++] = st.drifting ? 1 : 0; o[i++] = st.driftDirection;
    o[i++] = Math.min(st.driftTime, 2) / 2; o[i++] = Math.max(-1.5, Math.min(1.5, st.slipAngle));
    o[i++] = Math.min(st.boostGauge, 1.5); o[i++] = st.nitro / 2; o[i++] = Math.min(st.boostTime, 3) / 3;
    const phase = v.runtime.physicsState, exceedCapacity = v.tuning.instAccelGaugeLength;
    o[i++] = phase === 1 ? 1 : 0; o[i++] = this.wall ? 1 : 0;
    // drift boost, booster, dual booster; transformed karts push harder while boosting
    o[i++] = phase === 2 ? 1 : 0; o[i++] = phase === 3 || phase === 4 ? 1 : 0; o[i++] = phase === 10 ? 1 : 0;
    o[i++] = [2, 4, 5, 6].includes(v.runtime.animationSlot) ? 1 : 0;
    o[i++] = exceedCapacity > 0 ? v.runtime.instantGauge / exceedCapacity : 0;
    o[i++] = v.runtime.instantAccelerationActive ? 1 : 0;
    const chargerCapacity = v.tuning.chargerSystemBoosterUseCount >>> 0;
    const chargerEnabled = !!v.runtime.chargerEnabled && chargerCapacity > 0;
    o[i++] = chargerEnabled ? 1 : 0;
    o[i++] = chargerEnabled ? Math.min(1, (v.runtime.chargerPendingUses >>> 0) / chargerCapacity) : 0;
    o[i++] = chargerEnabled && v.runtime.chargerActive ? 1 : 0;
    const chargerDuration = Math.max(1, Number(v.tuning.chargerSystemUseTime) || 0);
    const chargerRemaining = chargerEnabled && v.runtime.chargerActive
      ? Math.max(0, Math.min(1, (Number(v.runtime.chargerExpiryMs) - Number(v.runtime.currentUpdateMs)) / chargerDuration)) : 0;
    o[i++] = chargerRemaining;
    o[i++] = this.official && env.now - env.startAt < 100 ? 1 : 0;
    o[i++] = this.prev[0]!; o[i++] = this.prev[1]!; o[i++] = this.prev[2]!; o[i++] = this.prev[3]!;
    o[i++] = this.prev[4]!;
    const airborne = Math.min(1, Math.max(0, (p.y - ground) / 5));
    o[i++] = Math.max(airborne, this.info.jumpHint?.[this.section] ?? 0);
    for (let g = 0, s = this.section; g < N_GATES; g++, s = this.info.next[s]!) {
      const gate = this.info.gateOut[s]!, dx = gate.c.x - p.x, dz = gate.c.z - p.z;
      o[i++] = Math.max(-4, Math.min(4, (dx * fx + dz * fz) / 100));
      o[i++] = Math.max(-4, Math.min(4, (dx * rx + dz * rz) / 100));
      o[i++] = Math.max(-2, Math.min(2, (gate.c.y - p.y) / 30));
      o[i++] = gate.n.x * fx + gate.n.z * fz; o[i++] = gate.n.x * rx + gate.n.z * rz;
    }
    const rays = RAY_DEG.length, a = this.a, b = this.b, surface = this.rays;
    for (let k = 0; k < rays; k++) {
      const dx = fx * RAY_COS[k]! + rx * RAY_SIN[k]!, dz = fz * RAY_COS[k]! + rz * RAY_SIN[k]!, range = RAY_RANGE[k]!;
      let x = p.x, z = p.z, y = ground, dist = 0, hit = range, drop = 0;
      for (const step of RAY_STEPS) {
        if (dist >= range) break;
        const nx = x + dx * step, nz = z + dz * step;
        a.x = nx; a.y = y + 3; a.z = nz;
        const f = surface.queryBest(a, this.down7, false);
        if (!(f <= 1)) {
          // Road ends inside this step: a wall in between counts as a wall, otherwise locate the edge.
          a.x = x; a.y = y + 0.6; a.z = z; b.x = nx - x; b.y = 0; b.z = nz - z;
          const w = surface.queryBest(a, b, true);
          if (w <= 1) { hit = dist + step * w; break; }
          let lo = 0, hiEdge = 1;
          for (let r = 0; r < 3; r++) {
            const mid = (lo + hiEdge) / 2;
            a.x = x + dx * step * mid; a.y = y + 3; a.z = z + dz * step * mid;
            if (surface.queryBest(a, this.down7, false) <= 1) lo = mid; else hiEdge = mid;
          }
          hit = dist + step * lo; drop = 1; break;
        }
        const ny = y + 3 - 7 * f;
        a.x = x; a.y = y + 0.6; a.z = z; b.x = nx - x; b.y = ny - y; b.z = nz - z;
        const w = surface.queryBest(a, b, true);
        if (w <= 1) { hit = dist + step * w; break; }
        x = nx; z = nz; y = ny; dist += step;
      }
      o[i + k] = Math.min(hit, range) / 80; o[i + rays + k] = drop;
    }
    const [last, metres] = finishContext(this.info.finish!, env.world.getRouteState(v), env.laps);
    o[80] = last; o[81] = metres / 1000;
    // 2026 gap features; appended after the legacy 82 so existing indices stay readable.
    o[82] = this.official ? Math.max(0, Math.min(1, (env.startAt + 100 - env.now) / 100)) : 0;
    const miniWindow = Math.max(0.001, (Number(v.tuning.driftBoostTick) || 500) / 1000);
    o[83] = Math.max(0, Math.min(1, (Number(v.runtime.driftLifecycleB44) || 0) / miniWindow));
    const usable = Number(v.tuning.instAccelGaugeMinUsable) || 0;
    o[84] = usable > 0 && v.runtime.instantGauge >= usable ? 1 : 0;
    o[85] = Math.max(0, Math.min(1, (st.boostGauge - 1) / 0.5));
    o[86] = st.drifting ? Math.max(0, 1 - Math.abs(st.slipAngle) / 0.8) : 0;
    const lineRef = LINE_OBS && !GEOM_OBS ? this.options.ksvReference : undefined;
    const geom = GEOM_OBS ? this.info.geometry : undefined;
    const routeNow = env.world.getRouteState(v);
    // Same cumulative progress the pace/reward code uses.  route.distance spans
    // laps in an official race; practice is rebuilt from the section table.
    const progressNow = this.routeProgressOf(routeNow);
    let li = 87;
    if (geom && geom.length && this.info.geometryStep) {
      // 12 lookahead points x 5 dims + 5 local dims = the same 65 slots as the line.
      const step = this.info.geometryStep, lap = this.info.lapDistance ?? this.info.lapLength;
      const at = (progress: number) => geom[Math.min(geom.length - 1,
        Math.floor((((progress % lap) + lap) % lap) / step))]!;
      const base = ((progressNow % lap) + lap) % lap;
      const current = at(base);
      for (const distance of [5, 10, 15, 22, 30, 40, 52, 65, 80, 100, 125, 155]) {
        const q = at(base + distance), dx = q.x - p.x, dz = q.z - p.z;
        o[li++] = Math.max(-4, Math.min(4, (dx * fx + dz * fz) / 100));
        o[li++] = Math.max(-4, Math.min(4, (dx * rx + dz * rz) / 100));
        o[li++] = Math.max(-2, Math.min(2, (q.y - p.y) / 30));
        o[li++] = Math.max(0, Math.min(3, q.left / 20));
        o[li++] = Math.max(0, Math.min(3, q.right / 20));
      }
      const lateral = (current.x - p.x) * rx + (current.z - p.z) * rz;
      o[li++] = Math.max(-3, Math.min(3, lateral / 20));
      o[li++] = Math.max(0, Math.min(3, (current.left + lateral) / 20));
      o[li++] = Math.max(0, Math.min(3, (current.right - lateral) / 20));
      const curve = (span: number) => {
        let best = 0;
        for (let q = 0; q <= span; q += step) {
          const value = at(base + q).curvature;
          if (Math.abs(value) > Math.abs(best)) best = value;
        }
        return Math.max(-4, Math.min(4, best * 10));
      };
      o[li++] = curve(30); o[li++] = curve(80);
    } else if (lineRef) {
      o[li++] = 1;
      for (let k = 0; k < LINE_POINTS; k++) {
        const s = Math.min(lineRef.finishProgress, progressNow + (k + 1) * LINE_STEP_M);
        const point = lineRef.pointAt(s);
        if (!point) { o[li++] = 0; o[li++] = 0; o[li++] = 0; o[li++] = 0; continue; }
        const dx = point.x - p.x, dz = point.z - p.z;
        o[li++] = Math.max(-4, Math.min(4, (dx * fx + dz * fz) / 100));
        o[li++] = Math.max(-4, Math.min(4, (dx * rx + dz * rz) / 100));
        o[li++] = Math.max(0, Math.min(6, lineRef.speedAt(s) / 60));
        o[li++] = Math.max(0, Math.min(4, lineRef.curvatureAt(s) * 10));
      }
    } else {
      o[li++] = 0;
      for (let k = 0; k < LINE_POINTS * 4; k++) o[li++] = 0;
    }
    return below;
  }
}
