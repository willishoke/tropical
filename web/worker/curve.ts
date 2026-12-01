/**
 * curve.ts — one cycle of a kernel output channel, evaluated by the kernel
 * itself (`WasmKernel.renderAt`) for the player's display. Nothing here
 * computes a sample: every point is `f(τ)` at a chosen clock value.
 */
import { CLOCK_FRAC_BITS, kernelParams, type KernelManifest, type WasmKernel } from '../runtime/index.js'

/** What a patch's manifest entry declares to display: output `channel` (an
 *  audio channel or a tap) over one cycle of a clock of frequency `freq`,
 *  fixed or the current value of the param `freqParam` (named without the
 *  `param:` prefix). `label` captions it. `hold` names a float param that
 *  the patch's modulator clocks read in place of τ while it is above
 *  `HOLD_ABOVE` (`clk: select(hold > HOLD_ABOVE, toInt(hold), clock)`; its
 *  default is `HOLD_OFF`): the curve writes the clock word of its first
 *  point there, so the modulators stay at that instant while the cycle is
 *  swept, and restores the param after. */
export type CycleDisplay = {
  channel: number; freq?: number; freqParam?: string; hold?: string; label?: string
  /** Raw params set, for the evaluation only, to draw a second, reference
   *  curve of the same cycle (`displayCurve`'s `overrides`): e.g. a patch's
   *  modulation depths at 0, the shape its control points make with every
   *  route off. The renderer posts it as layer `base`. */
  base?: Record<string, number>
  /** The control points the page draws and drags on this curve
   *  (`site/controls.ts`); the renderer does not read it. */
  controls?: ControlPoints
}

/** The control points of a spline a display draws, for the page's drag
 *  handles. `params` are the spline's `c0 … c(K−1)` in order, each a knob;
 *  `basis` says whether the curve passes through them (`catmull-rom`) or
 *  they are a control polygon off it (`b-spline`). `clip` names the
 *  `PhaseClip` width param when the spline is read through one: it then
 *  sweeps its cycle over the first `width` of the clock's cycle and holds.
 *  `modulated` says the drawn curve is not the plain spline of the params
 *  (routes move it), so the handles show the params' own values, off the
 *  curve. `range` is the plot's least half-height in output units. */
export type ControlPoints = {
  basis: 'catmull-rom' | 'b-spline'; params: string[]; clip?: string; modulated?: boolean; range?: number
}

/** A hold param's "not held" value, −2⁶², and the bound a held word must
 *  lie above, −2⁶¹. Both lie outside any clock word a display writes (a
 *  held word is a safe integer, |w| < 2⁵³; an anchored clock's offset can
 *  make it negative, `cycleTaus`) and are exact in binary64 and binary32,
 *  so the patch's comparison `hold > HOLD_ABOVE` means the same thing in
 *  every artifact. */
export const HOLD_OFF = -(2 ** 62)
export const HOLD_ABOVE = -(2 ** 61)

/** The value a hold param takes to hold the modulators at clock word `tau`:
 *  the word itself, as an exact float. Refuses a word a float param cannot
 *  carry exactly (|w| ≥ 2⁵³), which also keeps it above `HOLD_ABOVE`, so a
 *  held display can never be read as "not held" and silently sweep. */
export function holdWord(tau: bigint): number {
  const w = Number(tau)
  if (!Number.isSafeInteger(w) || !(w > HOLD_ABOVE))
    throw new RangeError(`clock word ${tau} cannot be held: a held word is an integer of magnitude below 2^53`)
  return w
}

/** Renderer → host: curve `index` of display list `generation` — `data`
 *  holds `points` samples of cycle `cycle` of the clock, starting at clock
 *  word `tau0` (kernel τ, Q48.16, as a decimal string). `layer` is `base`
 *  for the display's reference curve (`CycleDisplay.base`), else `curve`. */
export type Curve = {
  type: 'curve'; generation: number; index: number; layer: 'curve' | 'base'; cycle: number; tau0: string; freq: number
  data: Float64Array
}

/** The most points one curve may ask for. */
export const MAX_CURVE_POINTS = 8192

const TWO_POW_32 = 4294967296

/** The cycle's frequency now: fixed, or read from the kernel's own param
 *  cell (the value it renders with). `null` when there is no positive one. */
export function displayFreq(k: WasmKernel, d: CycleDisplay): number | null {
  let f = d.freq
  if (d.freqParam !== undefined) {
    const i = k.paramIndex(`param:${d.freqParam}`)
    if (i < 0) return null
    f = k.getParam(i)
  }
  return f !== undefined && f > 0 && Number.isFinite(f) ? f : null
}

/** The clock a display reads, as the kernel holds it now: its frequency and
 *  its phase offset `offset` on ℤ/2³² (the clock's phase at τ is
 *  `⌊inc·τ/2¹⁶⌋ + offset`). A fixed `freq` or a raw `freqParam` has offset 0.
 *  An `anchor` `freqParam` drives a `ClockPhasor` on τ whose offset input is
 *  the param's `#phase` companion: the compiler wires it there and allows
 *  no other reader of the param (design/host-param-dispatch.md, "Patch-bay
 *  params"). The offset is read from the companion's cell, the value the
 *  kernel renders with, as the kernel converts it: `trunc(φ·2³²)`. `null`
 *  when there is no positive frequency, or when the param runs on a clock
 *  law this host does not model (`anchor_clock`, the master clock, or any
 *  other discipline). */
export function displayClock(k: WasmKernel, manifest: KernelManifest, d: CycleDisplay):
    { freq: number; offset: bigint } | null {
  const freq = displayFreq(k, d)
  if (freq === null) return null
  if (d.freqParam === undefined) return { freq, offset: 0n }
  const port = kernelParams(manifest).find((p) => p.name === `param:${d.freqParam}`)
  const discipline = port?.discipline?.discipline ?? 'raw'
  if (discipline === 'raw') return { freq, offset: 0n }
  if (discipline !== 'anchor') return null
  const companion = port!.discipline!.companions?.[0]
  const j = companion === undefined ? -1 : k.paramIndex(`param:${companion}`)
  // No companion slot: the writer degrades to raw and the offset stays 0.
  if (j < 0) return { freq, offset: 0n }
  const phi = k.getParam(j)
  if (!Number.isFinite(phi)) return null
  return { freq, offset: BigInt.asUintN(32, BigInt(Math.trunc(phi * TWO_POW_32))) }
}

/** The phasor increment at `freq`: `trunc(freq · 2³² / rate)`, computed as
 *  the stdlib clock computes it (`EmitArrow.phasorPhaseSig`), so the clock's
 *  phase at clock word τ is `⌊inc · τ / 2¹⁶⌋ + offset mod 2³²`. */
export function phasorInc(freq: number, rate: number): bigint {
  return BigInt(Math.trunc((freq * 2 ** 32) / rate))
}

/** `⌈a / b⌉` for `b > 0` and either sign of `a` (BigInt `/` truncates). */
function ceilDiv(a: bigint, b: bigint): bigint {
  const q = a / b
  return q * b < a ? q + 1n : q
}

/** The clock words of `points` evenly spaced phases of the cycle containing
 *  kernel frame `frame`, for a clock of increment `inc` and phase offset
 *  `offset` (a `ClockPhasor` on τ, phase `⌊inc·τ/2¹⁶⌋ + offset`; with offset
 *  0, phase 0 is at τ = 0). In units of 2⁻⁴⁸ of a cycle the clock's
 *  unwrapped phase is `inc·τ + offset·2¹⁶`: the offset is a whole number of
 *  2⁻³², so it commutes with the floor. Point `j` is the first word at or
 *  after phase `cycle + j / points`: `⌈((cycle·points + j)·2⁴⁸ −
 *  offset·2¹⁶·points) / (inc · points)⌉`, exact in BigInt. Its phase is then
 *  that phase plus less than one word's worth, `inc / 2¹⁶` phase units, so
 *  point 0 is the cycle's phase 0 on the Q48.16 grid. With an offset, the
 *  first cycle's phase 0 can fall before τ = 0; those words are negative,
 *  and the kernel evaluates them like any other. */
export function cycleTaus(inc: bigint, frame: number, points: number, offset = 0n):
    { cycle: bigint; taus: BigInt64Array } {
  const F = BigInt(CLOCK_FRAC_BITS)
  const shift = offset << F
  const cycle = (inc * (BigInt(frame) << F) + shift) >> 48n
  const N = BigInt(points), den = inc * N
  const taus = BigInt64Array.from({ length: points }, (_, j) =>
    ceilDiv(((cycle * N + BigInt(j)) << 48n) - shift * N, den))
  return { cycle, taus }
}

/** Output `channel` at `taus`: the kernel's own values, one per τ. */
export function channelAt(k: WasmKernel, taus: BigInt64Array, channel: number): Float64Array {
  const all = k.renderAt(taus)
  const C = k.outputChannelCount
  const out = new Float64Array(taus.length)
  for (let j = 0; j < taus.length; j++) out[j] = all[j * C + channel]!
  return out
}

/** One cycle of output `channel`: the cycle of the clock (frequency `freq`
 *  at the kernel's `rate`, phase offset `offset` on ℤ/2³²) that contains
 *  kernel frame `frame`, from its phase 0, at `points` points. `null` when
 *  the clock does not advance. With `hold` (a param's port index, see
 *  `CycleDisplay.hold`), the param holds the first point's clock word during
 *  the evaluation and its old value after, also when the evaluation throws. */
export function cycleCurve(k: WasmKernel, rate: number, frame: number, channel: number,
    freq: number, points: number, offset = 0n, hold?: number): { cycle: bigint; taus: BigInt64Array; data: Float64Array } | null {
  if (!Number.isInteger(points) || points < 2 || points > MAX_CURVE_POINTS)
    throw new RangeError(`curve points must be an integer in [2, ${MAX_CURVE_POINTS}]`)
  if (!Number.isInteger(channel) || channel < 0 || channel >= k.outputChannelCount)
    throw new RangeError(`no kernel output channel ${channel}`)
  const inc = phasorInc(freq, rate)
  if (inc <= 0n) return null
  const { cycle, taus } = cycleTaus(inc, frame, points, BigInt.asUintN(32, offset))
  if (hold === undefined) return { cycle, taus, data: channelAt(k, taus, channel) }
  const word = holdWord(taus[0]!)
  const before = k.getParam(hold)
  k.setParam(hold, word)
  try { return { cycle, taus, data: channelAt(k, taus, channel) } }
  finally { k.setParam(hold, before) }
}

/** Display `d` of a kernel of type `manifest`, at kernel frame `frame`: the
 *  clock as the kernel holds it now (`displayClock`), then one cycle of the
 *  channel over it (`cycleCurve`), with the modulators held at its first
 *  point when `d` names a `hold` param. `null` when the display cannot be
 *  drawn: no such channel, no positive frequency, or a clock law the host
 *  does not model. A `hold` that names no param of the kernel is refused
 *  (`build_patches.ts` checks it, so only a stale index gets here). This is
 *  what the renderer posts.
 *
 *  The curve shows every glided param at its target, the value its knob was
 *  last set to, not wherever its ramp is: for the evaluation each glide's
 *  start companion `#v0` takes its target `#v1`, so the ramp is the target
 *  at every τ (`glideTargets`), and both go back after (`withParams`).
 *  Without that, the drawn cycle (the one containing the playhead, which
 *  lies before the newest splice) reads each ramp clamped at its start, the
 *  value at the splice, and trails a drag. `overrides` sets further raw
 *  params (named without the `param:` prefix) for the evaluation only, the
 *  same way: a display's `base`. */
export function displayCurve(k: WasmKernel, manifest: KernelManifest, frame: number, d: CycleDisplay,
    points: number, overrides?: Record<string, number>):
    { freq: number; cycle: bigint; taus: BigInt64Array; data: Float64Array } | null {
  if (d.channel >= k.outputChannelCount) return null
  let hold: number | undefined
  if (d.hold !== undefined) {
    hold = k.paramIndex(`param:${d.hold}`)
    if (hold < 0) throw new RangeError(`display hold '${d.hold}' names no param of the kernel`)
  }
  const writes: Array<[number, number]> = glideTargets(k, manifest).map(({ v0, v1 }) => [v0, k.getParam(v1)])
  for (const [name, value] of Object.entries(overrides ?? {})) {
    const j = k.paramIndex(`param:${name}`)
    if (j < 0) throw new RangeError(`display override '${name}' names no param of the kernel`)
    writes.push([j, value])
  }
  // The clock is read under the same values, so an override that names the
  // clock's own param moves the clock too.
  return withParams(k, writes, () => {
    const clock = displayClock(k, manifest, d)
    if (clock === null) return null
    const c = cycleCurve(k, manifest.rate, frame, d.channel, clock.freq, points, clock.offset, hold)
    return c && { freq: clock.freq, ...c }
  })
}

/** The glides a kernel of type `manifest` carries, as the port indices of
 *  each one's start and target companions (`#v0`, `#v1`). The kernel reads a
 *  glided param as `v0 + (v1 − v0)·s²(3 − 2s)`; with `v0 = v1` that is `v1`
 *  exactly, at every τ. */
export function glideTargets(k: WasmKernel, manifest: KernelManifest): Array<{ v0: number; v1: number }> {
  const out: Array<{ v0: number; v1: number }> = []
  for (const port of kernelParams(manifest)) {
    const d = port.discipline
    if (d?.discipline !== 'glide' || d.base === undefined) continue
    const v0 = k.paramIndex(`param:${d.base}#v0`), v1 = k.paramIndex(port.name)
    if (v0 >= 0 && v1 >= 0) out.push({ v0, v1 })
  }
  return out
}

/** Run `f` with the param inputs `writes` (port index, value) set, then put
 *  back every value found there, in reverse order, also when `f` throws.
 *  The kernel is pure and the renderer is one thread, so no chunk is ever
 *  rendered under the temporary values. */
export function withParams<T>(k: WasmKernel, writes: Array<[number, number]>, f: () => T): T {
  const saved: Array<[number, number]> = []
  try {
    for (const [j, v] of writes) { saved.push([j, k.getParam(j)]); k.setParam(j, v) }
    return f()
  } finally {
    for (let i = saved.length - 1; i >= 0; i--) k.setParam(saved[i]![0], saved[i]![1])
  }
}
