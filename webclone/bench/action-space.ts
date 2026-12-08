// Shared by training and the page driver. Keep the original 0..71 IDs intact;
// append the 24 left+right chords so old policies and recorded actions still work.
export const N_ACTIONS = 96;

export function encodeAction(choice: readonly number[]): number {
  const steer = choice[0]!, accel = choice[1]!, drift = choice[2]!, boost = choice[3]!, exceed = choice[4]!;
  return steer === 3
    ? 72 + accel + 3 * drift + 6 * boost + 12 * exceed
    : steer + 3 * accel + 9 * drift + 18 * boost + 36 * exceed;
}

export function decodeAction(action: number): [number, number, number, number, number] {
  if (!Number.isInteger(action) || action < 0 || action >= N_ACTIONS) throw new Error(`Invalid driving action ${action}`);
  if (action >= 72) {
    const chord = action - 72;
    return [3, chord % 3, Math.floor(chord / 3) % 2, Math.floor(chord / 6) % 2, Math.floor(chord / 12) % 2];
  }
  return [action % 3, Math.floor(action / 3) % 3, Math.floor(action / 9) % 2,
    Math.floor(action / 18) % 2, Math.floor(action / 36) % 2];
}

/** The previous input observation: -1 left, +1 right; ±2 both held with that side pressed last.
 * Key edges are dispatched left then right. Entering both from right presses left last;
 * entering from none/left presses right last. Holding both preserves the last-pressed side.
 */
export function steerObservation(steer: number, previous: number): number {
  if (steer !== 3) return steer === 1 ? -1 : steer === 2 ? 1 : 0;
  return previous === 1 ? -2 : Math.abs(previous) === 2 ? previous : 2;
}

/** Held + Pulse action space: one 4-state choice per physical key, 2 bits each.
 *
 *  0 off      held=false: []        held=true: [up]          final false
 *  1 hold     held=false: [down]    held=true: []            final true
 *  2 re-press held=false: [down]    held=true: [up, down]    final true
 *  3 tap      held=false: [down,up] held=true: [up]          final false
 *
 * The state says the key's final held state and whether this 16 ms tick re-presses it;
 * unlike a raw edge delta it can never leave a key stuck when a prediction is missed.
 */
export const HELD_PULSE_KEYS = ["left", "right", "up", "down", "drift", "boost", "exceed"] as const;
export const HELD_PULSE_STATES = 4;
export const HELD_PULSE_ACTIONS = HELD_PULSE_STATES ** HELD_PULSE_KEYS.length;
const HELD_PULSE_EDGE: Record<string, number> = { left: 0, right: 1, up: 2, down: 3, drift: 4, boost: 5, exceed: 8 };
const HELD_PULSE_DISPATCH = ["up", "down", "left", "right", "drift", "boost", "exceed"] as const;

export interface HeldPulseKeys {
  left: boolean; right: boolean; up: boolean; down: boolean;
  drift: boolean; boost: boolean; exceed: boolean;
}

export interface HeldPulseStep {
  keys: HeldPulseKeys;
  held: HeldPulseKeys;
  edges: { action: number; down: boolean }[];
  steer: number; accel: number; drift: number; boost: number; exceed: number;
}

export function encodeHeldPulse(states: readonly number[]): number {
  if (states.length !== HELD_PULSE_KEYS.length) throw new Error(`Held+pulse needs ${HELD_PULSE_KEYS.length} key states`);
  let action = 0;
  for (let i = 0; i < states.length; i++) {
    const state = states[i]!;
    if (!Number.isInteger(state) || state < 0 || state >= HELD_PULSE_STATES) throw new Error(`Invalid held+pulse state ${state}`);
    action += state << (2 * i);
  }
  return action;
}

export function decodeHeldPulse(action: number, held: Partial<HeldPulseKeys>): HeldPulseStep {
  if (!Number.isInteger(action) || action < 0 || action >= HELD_PULSE_ACTIONS) throw new Error(`Invalid held+pulse action ${action}`);
  const sequences: Record<string, boolean[]> = {};
  const keys = {} as HeldPulseKeys;
  for (let i = 0; i < HELD_PULSE_KEYS.length; i++) {
    const key = HELD_PULSE_KEYS[i]!;
    const before = !!held[key];
    const state = (action >> (2 * i)) & 3;
    let seq: boolean[];
    if (state === 0) seq = before ? [false] : [];
    else if (state === 1) seq = before ? [] : [true];
    else if (state === 2) seq = before ? [false, true] : [true];
    else seq = before ? [false] : [true, false];
    sequences[key] = seq;
    keys[key] = seq.length ? seq[seq.length - 1]! : before;
  }
  const edges: { action: number; down: boolean }[] = [];
  for (const key of HELD_PULSE_DISPATCH) {
    for (const down of sequences[key]!) edges.push({ action: HELD_PULSE_EDGE[key]!, down });
  }
  const steer = keys.left && keys.right ? 3 : keys.left ? 1 : keys.right ? 2 : 0;
  const accel = keys.up ? 1 : keys.down ? 2 : 0;
  return { keys, held: { ...keys }, edges, steer, accel,
    drift: keys.drift ? 1 : 0, boost: keys.boost ? 1 : 0, exceed: keys.exceed ? 1 : 0 };
}
