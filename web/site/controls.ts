/**
 * controls.ts — the page's knob values and the drag handles on its curves,
 * free of the DOM so a test can drive them (`app.ts` draws and listens).
 *
 * A knob has one value and one write path: `KnobBank.set` keeps it, tells
 * the page's views (a slider, a curve's handles), and sends it to the
 * renderer (`host.setParam`), which writes it at the next splice under the
 * param's discipline. A slider and a dragged handle both call `set`.
 *
 * Where a control point sits on its curve (`design/spline.md`): a periodic
 * spline of K points reads segment `i = ⌊pK⌋` from the window
 * `c[i−1], c[i], c[i+1], c[i+2]`, so at knot `i` (phase `i/K`, local `t = 0`)
 * Catmull-Rom is `c[i]` and the uniform B-spline is
 * `(c[i−1] + 4c[i] + c[i+1]) / 6`. Point `c[i]` therefore sits at phase
 * `i/K` for both: on the curve for Catmull-Rom, which interpolates, and as a
 * vertex of the control polygon for the B-spline, which only approaches it.
 * Read through `PhaseClip` of width `w`, the spline's phase is `min(p/w, 1)`
 * of the clock's phase `p`, so point `i` sits at clock phase `w·i/K`, and
 * the curve holds at its phase-1 value (phase 0's) from `w` on.
 */
import type { ControlPoints } from '../worker/curve.js'

/** A knob (see `web/build_patches.ts`): a `param:` slot, named without the
 *  prefix, with its slider range. */
export type Knob = { param: string; label: string; min: number; max: number; log?: boolean; unit?: string }

/** A handle: control point `index` of a display's spline, the param it
 *  sets, where it sits in the clock's cycle (`phase`, in [0, 1]) and its
 *  value. `wrap` marks the copy of point 0 drawn at the end of the cycle
 *  (phase 1, or the clip width): the same param, so it drags the same. */
export type Handle = { index: number; param: string; phase: number; value: number; wrap: boolean }

/** The clock phase, in cycles, at which control point `i` of `K` sits, for a
 *  spline read through a `PhaseClip` of width `clip` (1: no clip). The
 *  kernel clamps a live width to `(0, 1]`; so does this. */
export function controlPhase(i: number, K: number, clip = 1): number {
  const w = Math.min(Math.max(clip, 0), 1)
  return (w * i) / K
}

/** The handles of `cp`, from the knob values `valueOf` gives (by param
 *  name, without the prefix): one per control point, plus point 0 again at
 *  the end of the spline's cycle, which closes the shape (a periodic spline
 *  reads phase 1 as phase 0). */
export function controlHandles(cp: ControlPoints, valueOf: (param: string) => number): Handle[] {
  const K = cp.params.length
  const clip = cp.clip === undefined ? 1 : valueOf(cp.clip)
  const hs: Handle[] = cp.params.map((param, index) =>
    ({ index, param, phase: controlPhase(index, K, clip), value: valueOf(param), wrap: false }))
  if (K > 0) hs.push({ index: 0, param: cp.params[0]!, phase: controlPhase(K, K, clip), value: valueOf(cp.params[0]!), wrap: true })
  return hs
}

/** The plot: a canvas `width` × `height` (device pixels) with `padX`/`padY`
 *  margins, showing one cycle (phase 0 at the left margin, phase 1 at the
 *  right) and values in `[−scale, scale]` (0 at the middle). */
export type Plot = { width: number; height: number; padX: number; padY: number; scale: number }

export const plotX = (p: Plot, phase: number): number => p.padX + phase * (p.width - 2 * p.padX)
export const plotY = (p: Plot, value: number): number =>
  p.height / 2 - (value / p.scale) * (p.height / 2 - p.padY)
/** The value at height `y`: the inverse of `plotY`. */
export const plotValue = (p: Plot, y: number): number =>
  ((p.height / 2 - y) / (p.height / 2 - p.padY)) * p.scale

/** The handle nearest `(x, y)` within `radius` (device pixels), or `null`.
 *  Ties go to the first, so point 0 wins over its wrapped copy. */
export function pickHandle(p: Plot, handles: Handle[], x: number, y: number, radius: number): Handle | null {
  let best: Handle | null = null, bestD = radius * radius
  for (const h of handles) {
    const dx = plotX(p, h.phase) - x, dy = plotY(p, h.value) - y
    const d = dx * dx + dy * dy
    if (d <= bestD && (best === null || d < bestD)) { best = h; bestD = d }
  }
  return best
}

/** The value a drag to height `y` sets: the plot's value there, clamped to
 *  the knob's range. A drag is vertical only: a handle's phase is fixed. */
export function dragValue(p: Plot, knob: Knob, y: number): number {
  const v = plotValue(p, y)
  return Math.min(Math.max(v, knob.min), knob.max)
}

/** One drag of one handle. Grabbing does not write: the value moves by
 *  the pointer's travel from where it grabbed (`offset`), so a tap that
 *  lands a few pixels off the dot changes nothing. `move` only records the
 *  value under the pointer; `flush` writes it (the page calls it once per
 *  animation frame); `end` (pointer up) writes the last one, so a flick
 *  lands where it stopped; `cancel` (pointer cancelled) drops it. The bank,
 *  the param and the plot are the ones at the grab, so a write after a
 *  patch switch goes to the bank it was grabbed in, and nothing writes
 *  after `end` or `cancel`. */
export class HandleDrag {
  private pending: number | null = null
  private finished = false
  private readonly offset: number
  private readonly knob: Knob

  constructor(readonly bank: KnobBank, readonly param: string, private readonly plot: Plot, y0: number,
      private readonly source?: unknown) {
    const knob = bank.knob(param)
    if (!knob) throw new RangeError(`no knob '${param}'`)
    this.knob = knob
    this.offset = bank.get(param) - plotValue(plot, y0)
  }

  get active(): boolean { return !this.finished }

  /** The pointer is at height `y`: the value it sets, clamped to the knob,
   *  kept until the next `flush`. */
  move(y: number): number {
    const v = Math.min(Math.max(plotValue(this.plot, y) + this.offset, this.knob.min), this.knob.max)
    if (!this.finished) this.pending = v
    return v
  }

  /** Write the value the last `move` recorded, if it has not been. */
  flush(): void {
    if (this.finished || this.pending === null) return
    const v = this.pending
    this.pending = null
    this.bank.set(this.param, v, this.source)
  }

  /** The pointer is released: its last value lands, then nothing more. */
  end(): void { this.flush(); this.finished = true }

  /** The pointer is cancelled: drop what is pending (what was written stays). */
  cancel(): void { this.pending = null; this.finished = true }
}

/** One patch's knob values and the single path that writes them. `send`
 *  posts a write (a `param:` name and value) to the renderer; listeners
 *  (the page's views) hear every change, with `source` saying which view
 *  made it so it need not redraw itself. */
export class KnobBank {
  readonly values = new Map<string, number>()
  private readonly knobs = new Map<string, Knob>()
  private readonly listeners: Array<(param: string, value: number, source: unknown) => void> = []

  constructor(knobs: Knob[], defaults: (param: string) => number | undefined,
      private send: ((name: string, value: number) => void) | null) {
    for (const k of knobs) {
      this.knobs.set(k.param, k)
      this.values.set(k.param, defaults(k.param) ?? k.min)
    }
  }

  knob(param: string): Knob | undefined { return this.knobs.get(param) }
  get(param: string): number {
    const v = this.values.get(param)
    if (v === undefined) throw new RangeError(`no knob '${param}'`)
    return v
  }

  /** Where writes go (the running host), or nowhere while stopped. */
  connect(send: ((name: string, value: number) => void) | null): void { this.send = send }

  /** Listen to every change; returns the function that stops listening. */
  onChange(f: (param: string, value: number, source: unknown) => void): () => void {
    this.listeners.push(f)
    return () => { const i = this.listeners.indexOf(f); if (i >= 0) this.listeners.splice(i, 1) }
  }

  /** Set knob `param` to `value`, clamped to its range: keep it, tell the
   *  views, and send it to the renderer as `param:<param>`. */
  set(param: string, value: number, source?: unknown): number {
    const k = this.knobs.get(param)
    if (!k) throw new RangeError(`no knob '${param}'`)
    if (!Number.isFinite(value)) throw new RangeError(`knob '${param}': ${value} is not a finite number`)
    const v = Math.min(Math.max(value, k.min), k.max)
    this.values.set(param, v)
    for (const f of this.listeners) f(param, v, source)
    this.send?.(`param:${param}`, v)
    return v
  }

  /** Send every kept value (after a load: the kernel starts from its
   *  defaults). */
  sendAll(): void {
    if (!this.send) return
    for (const [param, v] of this.values) this.send(`param:${param}`, v)
  }
}
