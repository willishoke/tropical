/**
 * spline_handles.test.ts — the page's drag handles on the spline curves
 * (`web/site/controls.ts`) and the display's glide targets
 * (`web/worker/curve.ts`, `displayCurve`), on the shipped spline patches.
 *
 *  1. Where a handle sits. Control point `i` of a K-point periodic spline
 *     sits at phase `i/K` (`w·i/K` read through a `PhaseClip` of width `w`):
 *     the kernel's Catmull-Rom wave passes through it there, and the
 *     B-spline envelope does not (it is `(c[i−1] + 4c[i] + c[i+1]) / 6`),
 *     so its points are a control polygon. `spline-mod`'s reference curve
 *     (its routes at 0) passes through its handles; its drawn wave does not.
 *  2. A drag writes through the knob's one path: a handle picked on the
 *     plot, dragged, is `KnobBank.set`, posted to `RenderAhead.setParam`,
 *     spliced by `ParamWriter` under the glide discipline; the curve then
 *     passes through the handle at its new value.
 *  3. The display draws glided params at their targets: right after a write,
 *     with the drawn cycle before the ramp's start (or mid-ramp), the curve
 *     is the kernel at rest at the targets, bit for bit (it would read the
 *     old value without the target logic); the companions are restored after
 *     it bit for bit, also when the evaluation throws, and the audio after a
 *     display is the audio without one.
 *
 * Needs web/dist/patches (`bun web/build_patches.ts`).
 */
import { describe, test, expect } from 'bun:test'
import { readFileSync, existsSync } from 'fs'
import { join, resolve, dirname } from 'path'
import { fileURLToPath } from 'url'
import { WasmKernel, ParamWriter, kernelParams, controlPort, type KernelManifest } from '../../web/runtime/index'
import { cycleCurve, displayClock, displayCurve, glideTargets, withParams, type CycleDisplay } from '../../web/worker/curve'
import { RenderAhead } from '../../web/worker/render_ahead'
import {
  KnobBank, HandleDrag, controlHandles, controlPhase, dragValue, pickHandle, plotValue, plotX, plotY, type Knob, type Plot,
} from '../../web/site/controls'

const __dirname = dirname(fileURLToPath(import.meta.url))
const distDir = resolve(__dirname, '../../web/dist/patches')
const FAR = 44100 * 36000 // ten hours in

type Entry = { slug: string; audio: number[]; knobs: Knob[]; displays: CycleDisplay[] }
const entry = (slug: string): Entry =>
  (JSON.parse(readFileSync(join(distDir, 'index.json'), 'utf-8')) as Entry[]).find((e) => e.slug === slug)!
async function shipped(slug: string): Promise<{ k: WasmKernel; m: KernelManifest }> {
  const m = JSON.parse(readFileSync(join(distDir, `${slug}.manifest.json`), 'utf-8')) as KernelManifest
  return { k: await WasmKernel.instantiate(new Uint8Array(readFileSync(join(distDir, `${slug}.wasm`))), m), m }
}
/** A control's current value as the kernel holds it: a glided param's
 *  target (`#v1`), else its own input. */
const value = (k: WasmKernel, m: KernelManifest, param: string): number =>
  k.getParam(k.paramIndex(controlPort(m, `param:${param}`)!.name))
/** Every param input's value, for a bitwise restore check. */
const snapshot = (k: WasmKernel, m: KernelManifest): number[] =>
  kernelParams(m).map((_, j) => k.getParam(j))
const expectSame = (a: ArrayLike<number>, b: ArrayLike<number>) => {
  expect(a.length).toBe(b.length)
  for (let i = 0; i < a.length; i++) if (!Object.is(a[i], b[i])) expect([i, a[i]]).toEqual([i, b[i]])
}
/** The knots of a display's spline as the kernel draws them: the display's
 *  own path (`displayCurve`, glide targets included) at `points` points per
 *  cycle, so point `j` is the first clock word at or after phase `j/points`. */
const knotsOf = (k: WasmKernel, m: KernelManifest, frame: number, d: CycleDisplay, points: number) =>
  displayCurve(k, m, frame, d, points)!.data
/** One clock word past a knot moves a spline by far less than this. */
const KNOT = 1e-5

const haveDist = ['spline-voice', 'spline-mod'].every((s) => existsSync(join(distDir, `${s}.wasm`)))

describe('handle placement (pure)', () => {
  test('control point i of K sits at phase i/K, or w·i/K through a PhaseClip; point 0 closes the cycle', () => {
    expect(controlPhase(3, 12)).toBe(0.25)
    expect(controlPhase(2, 8, 0.5)).toBe(0.125)
    expect(controlPhase(8, 8, 0.5)).toBe(0.5)
    expect(controlPhase(1, 4, 2)).toBe(0.25) // a width above 1 is the full cycle, as in the kernel
    const vals: Record<string, number> = { a: 0.1, b: -0.2, c: 0.3, w: 0.5 }
    const hs = controlHandles({ basis: 'b-spline', params: ['a', 'b', 'c'], clip: 'w' }, (p) => vals[p]!)
    expect(hs.map((h) => [h.param, h.phase, h.value, h.wrap])).toEqual([
      ['a', 0, 0.1, false], ['b', 0.5 / 3, -0.2, false], ['c', 1 / 3, 0.3, false], ['a', 0.5, 0.1, true]])
  })

  test('the plot maps values to heights and back; a pick finds the nearest handle; a drag clamps to the knob', () => {
    const plot: Plot = { width: 1000, height: 300, padX: 12, padY: 10, scale: 1.25 }
    for (const v of [-1.25, -0.3, 0, 0.9, 1.25]) expect(plotValue(plot, plotY(plot, v))).toBeCloseTo(v, 12)
    expect(plotY(plot, 1.25)).toBe(10)
    expect(plotX(plot, 0)).toBe(12)
    expect(plotX(plot, 1)).toBe(988)
    const hs = controlHandles({ basis: 'catmull-rom', params: ['p', 'q'] }, (p) => (p === 'p' ? 0.5 : -0.5))
    expect(pickHandle(plot, hs, plotX(plot, 0.5) + 3, plotY(plot, -0.5) - 4, 10)?.param).toBe('q')
    expect(pickHandle(plot, hs, plotX(plot, 0.5) + 30, plotY(plot, -0.5), 10)).toBeNull()
    // point 0 and its wrapped copy are the same param
    expect(pickHandle(plot, hs, plotX(plot, 1) - 2, plotY(plot, 0.5), 10)).toMatchObject({ param: 'p', wrap: true })
    const knob: Knob = { param: 'q', label: 'q', min: -1, max: 1 }
    expect(dragValue(plot, knob, plotY(plot, -0.4))).toBeCloseTo(-0.4, 12)
    expect(dragValue(plot, knob, 0)).toBe(1) // above the plot's top (1.25): the knob's max
    expect(dragValue(plot, knob, 300)).toBe(-1)
  })

  test('KnobBank: one write path, clamped to the knob, heard by every view', () => {
    const sent: Array<[string, number]> = []
    const seen: Array<[string, number, unknown]> = []
    const b = new KnobBank([{ param: 'c3', label: 'c3', min: -1, max: 1 }], () => 0.9, (n, v) => sent.push([n, v]))
    const off = b.onChange((p, v, s) => seen.push([p, v, s]))
    expect(b.get('c3')).toBe(0.9)
    expect(b.set('c3', 3, 'drag')).toBe(1)
    expect(sent).toEqual([['param:c3', 1]])
    expect(seen).toEqual([['c3', 1, 'drag']])
    off()
    b.set('c3', -0.5)
    expect(seen.length).toBe(1)
    expect(() => b.set('nope', 0)).toThrow(RangeError)
    expect(() => b.set('c3', NaN)).toThrow(RangeError)
    b.connect(null)
    b.set('c3', 0.25) // stopped: kept, not sent
    expect(sent.length).toBe(2)
    expect(b.get('c3')).toBe(0.25)
  })

  test('HandleDrag: grabbing writes nothing; the value follows the travel; release lands the last move; cancel drops it', () => {
    const plot: Plot = { width: 1000, height: 300, padX: 12, padY: 10, scale: 1.25 }
    const sent: Array<[string, number]> = []
    const knob: Knob = { param: 'c3', label: 'c3', min: -1, max: 1 }
    const bank = () => new KnobBank([knob], () => 0.5, (n, v) => sent.push([n, v]))
    const unit = plotY(plot, 0) - plotY(plot, 1) // pixels per unit of value
    // A grab 20 px off the dot (inside a touch pick radius) and a tap with no
    // move: nothing is written, the value stays.
    let b = bank()
    let d = new HandleDrag(b, 'c3', plot, plotY(plot, 0.5) + 20)
    d.flush()
    d.end()
    expect(sent).toEqual([])
    expect(b.get('c3')).toBe(0.5)
    // A move writes only on flush, by the travel from the grab, not to the
    // pointer's own height.
    b = bank()
    const y0 = plotY(plot, 0.5) + 20
    d = new HandleDrag(b, 'c3', plot, y0, 'drag')
    expect(d.move(y0 - 0.25 * unit)).toBeCloseTo(0.75, 12)
    expect(sent).toEqual([])
    d.flush()
    expect(sent.length).toBe(1)
    expect(sent[0]![1]).toBeCloseTo(0.75, 12)
    d.flush() // nothing new to write
    expect(sent.length).toBe(1)
    // A flick: two moves within a frame, then release; the last one lands.
    d.move(y0 - 0.1 * unit)
    d.move(y0 + 0.6 * unit)
    d.end()
    expect(sent.length).toBe(2)
    expect(sent[1]![1]).toBeCloseTo(-0.1, 12)
    expect(b.get('c3')).toBeCloseTo(-0.1, 12)
    // after release, a stale frame callback writes nothing
    d.move(y0)
    d.flush()
    expect(sent.length).toBe(2)
    expect(d.active).toBe(false)
    // Clamped to the knob.
    b = bank()
    d = new HandleDrag(b, 'c3', plot, y0)
    expect(d.move(y0 - 10 * unit)).toBe(1)
    d.cancel() // cancelled: the pending move is dropped
    expect(sent.length).toBe(2)
    expect(b.get('c3')).toBe(0.5)
    d.flush()
    expect(sent.length).toBe(2)
    // The bank is the one at the grab: another patch's bank is never written.
    const other = new KnobBank([knob], () => 0, (n, v) => sent.push([n, v]))
    d = new HandleDrag(b, 'c3', plot, y0)
    d.move(y0 + unit * 0.5)
    d.end()
    expect(other.get('c3')).toBe(0)
    expect(b.get('c3')).toBeCloseTo(0, 12)
    expect(() => new HandleDrag(b, 'nope', plot, 0)).toThrow(RangeError)
  })
})

;(haveDist ? describe : describe.skip)('handles on the shipped spline curves', () => {
  test('spline-voice: the Catmull-Rom wave passes through each handle; the B-spline envelope\'s handles are a polygon off it', async () => {
    const { k, m } = await shipped('spline-voice')
    const writer = new ParamWriter(m)
    const [wave, env] = entry('spline-voice').displays
    expect(wave!.controls?.basis).toBe('catmull-rom')
    expect(env!.controls).toMatchObject({ basis: 'b-spline', clip: 'width' })
    // Move every point (and the width), ten hours in, then let the ramps land.
    const rnd = (i: number) => Math.sin(1.7 * i + 0.3) * 0.9
    wave!.controls!.params.forEach((p, i) => writer.write(k, `param:${p}`, rnd(i), FAR))
    env!.controls!.params.forEach((p, i) => writer.write(k, `param:${p}`, rnd(i + 20), FAR))
    writer.write(k, 'param:width', 0.25, FAR)
    for (const frame of [FAR - 3000, FAR + 300, FAR + 5000]) { // before, during and after the ramps
      const val = (p: string) => value(k, m, p)
      const K = wave!.controls!.params.length
      const knots = knotsOf(k, m, frame, wave!, K)
      const hs = controlHandles(wave!.controls!, val)
      for (const h of hs.filter((h) => !h.wrap)) {
        expect(h.phase).toBe(h.index / K)
        expect(Math.abs(knots[h.index]! - h.value)).toBeLessThan(KNOT) // on the curve
      }
      // The envelope: K = 8 through width 1/4, so point i of a 32-point
      // cycle is knot i (phase i/32 of the pulse clock).
      const E = env!.controls!.params
      const ek = knotsOf(k, m, frame, env!, 4 * E.length)
      const eh = controlHandles(env!.controls!, val)
      expect(eh.at(-1)).toMatchObject({ phase: 0.25, wrap: true, param: 'e0' })
      let off = 0
      for (const h of eh.filter((h) => !h.wrap)) {
        expect(h.phase).toBe((0.25 * h.index) / E.length)
        const c = (i: number) => val(E[(i + E.length) % E.length]!)
        const curve = ek[h.index]!
        expect(Math.abs(curve - (c(h.index - 1) + 4 * c(h.index) + c(h.index + 1)) / 6)).toBeLessThan(KNOT)
        off = Math.max(off, Math.abs(curve - h.value))
      }
      expect(off).toBeGreaterThan(0.1) // the curve does not pass through its control points
      // past the width it holds at its phase-0 value
      const held = (c0: number) => (val(E.at(-1)!) + 4 * c0 + val(E[1]!)) / 6
      expect(Math.abs(ek[20]! - held(val(E[0]!)))).toBeLessThan(KNOT)
    }
  })

  test('spline-mod: the handles sit on the reference curve (routes at 0), not on the modulated wave', async () => {
    const { k, m } = await shipped('spline-mod')
    const d = entry('spline-mod').displays[0]!
    expect(d.controls).toMatchObject({ basis: 'catmull-rom', modulated: true })
    expect(d.base).toEqual({ morph: 0, pd: 0, pm: 0 })
    const before = snapshot(k, m)
    const K = d.controls!.params.length
    for (const frame of [Math.round(0.3 * m.rate), FAR + 1234]) {
      const base = displayCurve(k, m, frame, d, K, d.base)!.data
      const heard = displayCurve(k, m, frame, d, K)!.data
      let off = 0
      for (const h of controlHandles(d.controls!, (p) => value(k, m, p)).filter((h) => !h.wrap)) {
        expect(Math.abs(base[h.index]! - h.value)).toBeLessThan(KNOT)
        off = Math.max(off, Math.abs(heard[h.index]! - h.value))
      }
      expect(off).toBeGreaterThan(0.05)
    }
    expectSame(snapshot(k, m), before) // the overrides and the hold are put back
    expect(() => displayCurve(k, m, 0, d, K, { nope: 0 })).toThrow(RangeError)
    expectSame(snapshot(k, m), before)
  })

  for (const slug of ['spline-voice', 'spline-mod']) {
    test(`${slug}: a drag is a glided knob write: grabbed on the plot, set through KnobBank, spliced by RenderAhead, drawn through the handle`, async () => {
      const { k, m } = await shipped(slug)
      const e = entry(slug)
      const ra = new RenderAhead(m.rate, () => {}, () => 0, {}, (err) => { throw new Error(err) })
      const t = ra.beginLoad()
      ra.adopt(t, k, m, e.audio)
      ra.playhead(0)
      while (ra.step()) { /* splice the patch in and render ahead */ }
      const bank = new KnobBank(e.knobs, (p) => controlPort(m, `param:${p}`)?.default, (n, v) => ra.setParam(n, v))
      const d = e.displays[0]!
      const K = d.controls!.params.length
      // the curve the handles sit on: the wave, or spline-mod's reference curve
      const knots = (frame: number) => displayCurve(k, m, frame, d, K, d.base)!.data
      const plot: Plot = { width: 1000, height: 300, padX: 12, padY: 10, scale: d.controls!.range! }
      const c3 = bank.get('c3')
      // Every control point glides (spline-mod's too), and so does level.
      for (const p of [...d.controls!.params, 'level'])
        expect(controlPort(m, `param:${p}`)?.discipline).toMatchObject({ discipline: 'glide', glide_dur_sec: 0.03, base: p })
      // a pointer a few pixels off c3 (phase 3/K)
      const x = plotX(plot, 3 / K) + 3, y0 = plotY(plot, c3) - 4
      const h = pickHandle(plot, controlHandles(d.controls!, (p) => bank.get(p)), x, y0, 10)!
      expect(h).toMatchObject({ param: 'c3', index: 3, value: c3 })
      const before = knots(0)
      expect(Math.abs(before[3]! - c3)).toBeLessThan(KNOT)
      // grab, then travel down by the height of (c3 − (−0.4)): lands at −0.4
      const drag = new HandleDrag(bank, h.param, plot, y0, 'drag')
      expect(drag.move(y0 + plotY(plot, -0.4) - plotY(plot, c3))).toBeCloseTo(-0.4, 12)
      drag.end()
      const v = bank.get('c3')
      expect(v).toBeCloseTo(-0.4, 12)
      expect(value(k, m, 'c3')).toBe(c3) // a write waits for the next splice
      ra.step()
      expect(value(k, m, 'c3')).toBe(v) // spliced: the glide's target
      const port = (s: string) => k.paramIndex(`param:c3${s}`)
      expect(k.getParam(port('#v0'))).toBe(c3) // a ramp from where it was
      const src = ra.displaySource()!
      expect(src.kernel).toBe(k)
      const after = knots(src.frame)
      expect(Math.abs(after[3]! - v)).toBeLessThan(KNOT) // the curve passes through the moved handle
      for (const i of [0, 1, 5, 6]) expect(Math.abs(after[i]! - before[i]!)).toBeLessThan(KNOT)
    })
  }

  test('a display override that names its clock\'s param moves the clock too, and is put back', async () => {
    const { k, m } = await shipped('spline-mod')
    const d = entry('spline-mod').displays[0]!
    const before = snapshot(k, m)
    const c = displayCurve(k, m, 5000, d, 64, { pitch: 220 })!
    expect(c.freq).toBe(220)
    expect(displayCurve(k, m, 5000, d, 64)!.freq).toBe(110)
    expectSame(snapshot(k, m), before)
  })
})

;(haveDist ? describe : describe.skip)('the display draws glided params at their targets', () => {
  const P = 512
  /** spline-voice with `c3` and `width` written ten hours in, at `at`. */
  async function written(at: number) {
    const s = await shipped('spline-voice')
    const w = new ParamWriter(s.m)
    w.write(s.k, 'param:c3', -0.6, at)
    w.write(s.k, 'param:width', 0.3, at)
    return s
  }
  /** The same patch at rest at those targets (both ramp ends set; a
   *  fresh kernel's t0), which a raw write would play. */
  async function atRest() {
    const s = await shipped('spline-voice')
    for (const [p, v] of [['c3', -0.6], ['width', 0.3]] as const)
      for (const c of ['#v0', '#v1']) s.k.setParam(s.k.paramIndex(`param:${p}${c}`), v)
    return s
  }

  test('before the ramp starts and mid-ramp, the curve is the kernel at rest at the targets, bit for bit', async () => {
    const S = FAR + 5000
    const { k, m } = await written(S)
    const rest = await atRest()
    const [wave, env] = entry('spline-voice').displays
    expect(glideTargets(k, m).length).toBe(22) // c0–c11, e0–e7, width, level
    for (const frame of [FAR, S + 600]) { // the playhead's cycle before the splice, and mid-ramp
      for (const d of [wave!, env!]) {
        const c = displayCurve(k, m, frame, d, P)!
        const r = displayCurve(rest.k, rest.m, frame, d, P)!
        expectSame(c.taus, r.taus)
        expectSame(c.data, r.data)
      }
      // the knot moved: the curve shows the target
      expect(Math.abs(knotsOf(k, m, frame, wave!, 12)[3]! + 0.6)).toBeLessThan(KNOT)
    }
    // Without the target logic the cycle before the splice reads the ramp's
    // start: the old value (0.9) at knot 3, and the old width. This is what
    // the display drew before.
    const clock = displayClock(k, m, wave!)!
    const raw = cycleCurve(k, m.rate, FAR, wave!.channel, clock.freq, 12, clock.offset)!
    expect(Math.abs(raw.data[3]! - 0.9)).toBeLessThan(KNOT)
  })

  test('the companions are restored bit for bit, and the audio after a display is the audio without one', async () => {
    const S = FAR + 5000
    const { k, m } = await written(S)
    const twin = await written(S)
    const before = snapshot(k, m)
    for (const d of entry('spline-voice').displays) {
      displayCurve(k, m, S + 300, d, P)
      displayCurve(k, m, FAR, d, P)
    }
    expectSame(snapshot(k, m), before)
    k.seek(S - 200); twin.k.seek(S - 200)
    expectSame(k.render(3000), twin.k.render(3000)) // across the ramp
  })

  test('the companions are restored when the evaluation throws', async () => {
    const { k, m } = await written(FAR + 5000)
    const before = snapshot(k, m)
    // the same kernel (its memory and param cells), with a failing renderAt
    const stub = Object.create(k) as WasmKernel
    let seen: number | null = null
    stub.renderAt = () => {
      // inside the evaluation the start companion holds the target
      seen = k.getParam(k.paramIndex('param:c3#v0'))
      throw new Error('renderAt failed')
    }
    for (const d of entry('spline-voice').displays)
      expect(() => displayCurve(stub, m, FAR, d, P)).toThrow('renderAt failed')
    expect(seen).toBe(-0.6)
    expectSame(snapshot(k, m), before)
    expect(k.getParam(k.paramIndex('param:c3#v0'))).toBe(0.9)
    // withParams on its own: a write that fails half-way is undone too
    const j = k.paramIndex('param:c3#v0')
    expect(() => withParams(k, [[j, 0.25], [9999, 1]], () => 0)).toThrow(RangeError)
    expect(k.getParam(j)).toBe(0.9)
  })
})
