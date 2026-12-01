/**
 * spline_mod.test.ts — the shipped `spline-mod` patch (`web/patches/`):
 * splines modulating splines through fixed routes, each scaled by a depth
 * knob.
 *
 *  1. The shipped wasm equals the JIT on every channel, at τ = 0 and ten
 *     hours in, with every route active (`web_plans_vs_jit` covers only the
 *     first 512 frames).
 *  2. Every route is its reference: at fractional τ, the four channels equal
 *     an f64 model of the patch (spline, PhaseClip and phasor laws of
 *     `design/spline.md`) built from τ alone.
 *  3. The LFO moves the control points: with the phase routes off, the wave
 *     at its knot 1 is `c1 + morph · lfo(τ)` (Catmull-Rom interpolates),
 *     read against the kernel's own LFO tap, and swings over an LFO cycle;
 *     with `morph = 0` it does not move.
 *  4. The held display, from the shipped display entry through the
 *     renderer's path (`displayCurve`): a cycle of the wave is the model
 *     with the LFO and the envelope frozen at τ₀, both taps are constant
 *     when held, and the param is restored after (also when the evaluation
 *     throws), so `render` is a fresh kernel's. A held word is exact and
 *     above the "not held" bound, negative words included, or refused.
 *
 * Needs web/dist/patches (`bun web/build_patches.ts`).
 */
import { describe, test, expect, afterAll } from 'bun:test'
import { spawnSync } from 'bun'
import { readFileSync, existsSync, writeFileSync, mkdtempSync, rmSync } from 'fs'
import { tmpdir } from 'os'
import { join, resolve, dirname } from 'path'
import { fileURLToPath } from 'url'
import { WasmKernel, tauOfFrame, type KernelManifest } from '../../web/runtime/index'
import { cycleCurve, displayCurve, holdWord, phasorInc, HOLD_ABOVE, HOLD_OFF, type CycleDisplay } from '../../web/worker/curve'

const __dirname = dirname(fileURLToPath(import.meta.url))
const repoRoot = resolve(__dirname, '../..')
const distDir = resolve(repoRoot, 'web/dist/patches')
const source = resolve(repoRoot, 'web/patches/spline-mod.json')
const diffcli = resolve(repoRoot, 'lean/.lake/build/bin/diffcli')
const cliEnv = { ...process.env, PATH: `${process.env.HOME}/.elan/bin:${process.env.PATH}` }
const TMP = mkdtempSync(join(tmpdir(), 'spline-mod-'))
afterAll(() => rmSync(TMP, { recursive: true, force: true }))

const FAR = 44100 * 36000 // ten hours in
const C = 4 // audio, wave tap, LFO tap, envelope tap

async function load(): Promise<{ k: WasmKernel; m: KernelManifest }> {
  const m = JSON.parse(readFileSync(join(distDir, 'spline-mod.manifest.json'), 'utf-8')) as KernelManifest
  const k = await WasmKernel.instantiate(new Uint8Array(readFileSync(join(distDir, 'spline-mod.wasm'))), m)
  return { k, m }
}

// ── The model: the patch's routes in f64 and BigInt, from τ alone ──────────

const MASK = 0xffffffffn
const CYCLE = 1n << 32n
/** The control values the patch fixes (`spline-mod.json`). */
const LFO = [0, 0.7, 1, 0.7, 0, -0.7, -1, -0.7]
const ENV = [-0.1, 0.2, 1, 0.8, 0.6, 0.4, 0.25, 0.2]
const MOD = [0, 0.7, 1, 0.7, 0, -0.7, -1, -0.7]
/** The wave's control points the LFO moves, and the sign of each route. */
const MOVED: Record<number, number> = { 1: 1, 3: -1, 5: 1, 7: -1 }

type Knobs = Record<string, number>

/** The phase on ℤ/2³² at Q48.16 clock word `tau` (stdlib phasor law). */
const phaseAt = (inc: bigint, tau: bigint) => ((inc * tau) >> 16n) & MASK

function weights(basis: 'CR' | 'BS', t: number): number[] {
  const t2 = t * t, t3 = t2 * t
  if (basis === 'CR')
    return [(-t3 + 2 * t2 - t) / 2, (3 * t3 - 5 * t2 + 2) / 2, (-3 * t3 + 4 * t2 + t) / 2, (t3 - t2) / 2]
  const u = 1 - t
  return [(u * u * u) / 6, (3 * t3 - 6 * t2 + 4) / 6, (-3 * t3 + 3 * t2 + 3 * t + 1) / 6, t3 / 6]
}

/** The periodic spline at integer phase `p`, taken modulo the cycle. */
function splineAt(basis: 'CR' | 'BS', cs: number[], p: bigint): number {
  const K = cs.length, s = (p & MASK) * BigInt(K)
  const i = Number(s >> 32n), t = Number(s & MASK) / 2 ** 32
  const w = weights(basis, t)
  let v = 0
  for (let j = 0; j < 4; j++) v += w[j]! * cs[(i - 1 + j + K) % K]!
  return v
}

/** `PhaseClip` at width `w` (a float signal): the clipped phase. */
function phaseClip(p: bigint, w: number): bigint {
  const raw = BigInt(Math.round(w * 2 ** 32))
  const W = raw < 1n ? 1n : raw > CYCLE ? CYCLE : raw
  const q = p & MASK
  return q < W ? (q << 32n) / W : CYCLE
}

/** The modulators at clock word `tau`. */
function modulators(knobs: Knobs, rate: number, tau: bigint) {
  const lfo = splineAt('BS', LFO, phaseAt(phasorInc(knobs.lfo!, rate), tau))
  const env = splineAt('BS', ENV, phaseClip(phaseAt(phasorInc(knobs.rate!, rate), tau), knobs.width!))
  return { lfo, env }
}

/** All four channels at `tau`; the LFO and the envelope at `held` if given. */
function model(knobs: Knobs, rate: number, tau: bigint, held?: bigint): number[] {
  const { lfo, env } = modulators(knobs, rate, held ?? tau)
  const mod = splineAt('BS', MOD, phaseAt(phasorInc(knobs.pitch! * knobs.ratio!, rate), tau))
  const offset = BigInt(Math.trunc(knobs.pm! * mod * 2 ** 32))
  const phase = phaseClip(phaseAt(phasorInc(knobs.pitch!, rate), tau) + offset, 1 - knobs.pd! * env)
  const cs = Array.from({ length: 8 }, (_, j) =>
    j in MOVED ? knobs[`c${j}`]! + knobs.morph! * (MOVED[j]! * lfo) : knobs[`c${j}`]!)
  const wave = splineAt('CR', cs, phase)
  return [wave * (env * knobs.level!), wave, lfo, env]
}

/** The kernel's current knob values, by name (without `param:`). A glided
 *  knob (the control points and `level`) has no input of its own: its value
 *  is its target companion `#v1`, which its ramp equals at rest. */
function knobsOf(k: WasmKernel, m: KernelManifest): Knobs {
  const out: Knobs = {}
  m.inputs.forEach((p, i) => {
    if (i === 0) return
    const base = p.discipline?.discipline === 'glide' ? p.discipline.base : undefined
    out[base ?? p.name.replace(/^param:/, '')] = k.getParam(i - 1)
  })
  return out
}

function set(k: WasmKernel, name: string, value: number) {
  const i = k.paramIndex(`param:${name}`)
  if (i < 0) throw new Error(`no param ${name}`)
  k.setParam(i, value)
}

const shipped = existsSync(join(distDir, 'spline-mod.wasm'))

describe.skipIf(!shipped)('spline-mod (splines modulating splines)', () => {
  test('the shipped wasm ≡ the JIT on every channel, at τ = 0 and ten hours in', async () => {
    const plan = join(TMP, 'plan.json')
    const c = spawnSync([diffcli, 'compile', source, '--mode=fused'], { cwd: repoRoot, env: cliEnv })
    if (c.exitCode !== 0) throw new Error(`compile failed: ${c.stderr?.toString()}`)
    writeFileSync(plan, c.stdout.toString())
    const { k } = await load()
    const N = 44100
    for (const start of [0, FAR]) {
      const r = spawnSync([diffcli, 'render-bytes', plan, '--all-channels', '--frames', '1',
        '--buffer', String(N), '--start', String(start)], { cwd: repoRoot, env: cliEnv })
      if (r.exitCode !== 0) throw new Error(`render-bytes failed: ${r.stderr?.toString()}`)
      const b = r.stdout
      const jit = new Float64Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength))
      k.seek(start)
      const wasm = k.render(N)
      expect(wasm.length).toBe(N * C)
      expect(jit.length).toBe(wasm.length)
      let differ = 0
      for (let i = 0; i < wasm.length; i++) if (!Object.is(wasm[i], jit[i])) differ++
      expect(differ).toBe(0)
    }
  })

  test('every route is its reference at fractional τ (τ = 0 and ten hours in)', async () => {
    const { k, m } = await load()
    const knobs = knobsOf(k, m)
    // Every route is on at the defaults.
    for (const name of ['morph', 'pd', 'pm']) expect(knobs[name]!).toBeGreaterThan(0)
    // Two LFO periods (4 s) at 4000 points, each with a fractional frame.
    const span = tauOfFrame(4 * m.rate)
    for (const start of [0, FAR]) {
      const tau0 = tauOfFrame(start)
      const taus = BigInt64Array.from({ length: 4000 }, (_, j) => tau0 + (span * BigInt(j)) / 4000n + 12345n)
      const got = k.renderAt(taus)
      const worst = [0, 0, 0, 0]
      for (let j = 0; j < taus.length; j++) {
        const want = model(knobs, m.rate, taus[j]!)
        for (let c = 0; c < C; c++) worst[c] = Math.max(worst[c]!, Math.abs(got[j * C + c]! - want[c]!))
      }
      // The taps are float arithmetic on exact phases: rounding only.
      expect(worst[2]!).toBeLessThanOrEqual(1e-12)
      expect(worst[3]!).toBeLessThanOrEqual(1e-12)
      // The wave's phase passes the PM offset and the warp width through
      // float → int conversions, which a last-bit difference in the model's
      // modulator values can move by a phase unit or two (2⁻³² of a cycle).
      expect(worst[0]!).toBeLessThanOrEqual(1e-7)
      expect(worst[1]!).toBeLessThanOrEqual(1e-7)
    }
  })

  test('the LFO moves the control points: the wave at knot 1 is c1 + morph · lfo(τ)', async () => {
    const { k, m } = await load()
    set(k, 'pm', 0) // the phase is the clock's
    set(k, 'pd', 0) // the warp is the identity
    const knobs = knobsOf(k, m)
    const inc = phasorInc(knobs.pitch!, m.rate)
    // The first clock word at or after phase 1/8 (knot 1) of each of 200
    // pitch cycles spread over one LFO period.
    const perLfo = BigInt(Math.round(knobs.pitch! / knobs.lfo!))
    const knotTaus = (from: bigint) => BigInt64Array.from({ length: 200 }, (_, j) => {
      const cycle = from + (perLfo * BigInt(j)) / 200n
      const num = ((cycle << 32n) + (CYCLE >> 3n)) << 16n
      return (num + inc - 1n) / inc
    })
    for (const from of [0n, 1_000_000n]) {
      const taus = knotTaus(from)
      const at = (morph: number) => { set(k, 'morph', morph); return k.renderAt(taus) }
      const moved = at(knobs.morph!), still = at(0)
      const c1s: number[] = []
      for (let j = 0; j < taus.length; j++) {
        const wave = moved[j * C + 1]!, lfo = moved[j * C + 2]!
        // within one clock word of the knot (≈ 2⁻²³ of a cycle)
        expect(Math.abs(wave - (knobs.c1! + knobs.morph! * lfo))).toBeLessThanOrEqual(1e-5)
        expect(Math.abs(still[j * C + 1]! - knobs.c1!)).toBeLessThanOrEqual(1e-5)
        c1s.push(wave)
      }
      // over an LFO cycle the point swings by about 2 · morph · 0.9
      const swing = Math.max(...c1s) - Math.min(...c1s)
      expect(swing).toBeGreaterThan(2 * knobs.morph! * 0.85)
      expect(swing).toBeLessThan(2 * knobs.morph! * 0.95)
    }
  })

  /** The shipped display entries (`index.json`), as the page sends them. */
  function shippedDisplays(): CycleDisplay[] {
    const index = JSON.parse(readFileSync(join(distDir, 'index.json'), 'utf-8')) as { slug: string; displays?: CycleDisplay[] }[]
    return index.find((e) => e.slug === 'spline-mod')!.displays!
  }

  test('the held display: modulators frozen at τ₀ while the wave\'s cycle is swept', async () => {
    const { k, m } = await load()
    const knobs = knobsOf(k, m)
    const display = shippedDisplays()[0]!
    expect(display.channel).toBe(1)
    expect(display.hold).toBe('hold_tau')
    const hold = k.paramIndex('param:hold_tau')
    expect(k.getParam(hold)).toBe(HOLD_OFF)
    const fresh = (await load()).k
    const P = 512
    // A frame in the envelope's rise (the pulse is 1 Hz: 30 ms in), where the
    // unheld sweep is most wrong, and one ten hours in.
    const lines: string[] = []
    for (const frame of [Math.round(0.03 * m.rate), FAR + 1323]) {
      // the renderer's own path, from the shipped entry
      const curve = displayCurve(k, m, frame, display, P)!
      expect(curve.freq).toBe(knobs.pitch!)
      // restored, and the audio after it is a fresh kernel's
      expect(k.getParam(hold)).toBe(HOLD_OFF)
      k.seek(frame); fresh.seek(frame)
      const a = k.render(600), b = fresh.render(600)
      for (let i = 0; i < a.length; i++) expect(a[i]).toBe(b[i]!)
      const tau0 = curve.taus[0]!
      // the taps at every point, held: constant, the values at τ₀
      set(k, 'hold_tau', Number(tau0))
      const held = k.renderAt(curve.taus)
      set(k, 'hold_tau', HOLD_OFF)
      const free = k.renderAt(curve.taus)
      for (let j = 0; j < P; j++) {
        expect(held[j * C + 1]).toBe(curve.data[j]!)
        expect(held[j * C + 2]).toBe(free[2]!)
        expect(held[j * C + 3]).toBe(free[3]!)
      }
      expect(curve.data[0]).toBe(free[1]!) // the first point is the sound at τ₀
      let worst = 0, smear = 0
      for (let j = 0; j < P; j++) {
        worst = Math.max(worst, Math.abs(curve.data[j]! - model(knobs, m.rate, curve.taus[j]!, tau0)[1]!))
        smear = Math.max(smear, Math.abs(curve.data[j]! - free[j * C + 1]!))
      }
      expect(worst).toBeLessThanOrEqual(1e-7)
      // in the rise, a display that dropped its hold would draw the sweep
      if (frame < FAR) expect(smear).toBeGreaterThan(0.05)
      lines.push(`frame ${frame}: held curve ≡ model within ${worst.toExponential(1)}; the unheld sweep differs by up to ${smear.toFixed(3)}`)
    }
    console.log(`\n${lines.join('\n')}\n`)
  })

  test('the hold param is restored when the evaluation throws', async () => {
    const { k, m } = await load()
    const hold = k.paramIndex('param:hold_tau')
    // the same kernel (its memory, its param cells), with a failing renderAt
    const stub = Object.create(k) as WasmKernel
    stub.renderAt = () => { throw new Error('renderAt failed') }
    expect(() => cycleCurve(stub, m.rate, 1323, 1, 110, 512, 0n, hold)).toThrow('renderAt failed')
    expect(k.getParam(hold)).toBe(HOLD_OFF)
  })

  test('a held word is exact and above the "not held" bound, or refused', async () => {
    expect(holdWord(0n)).toBe(0)
    expect(holdWord(-5n)).toBe(-5) // a negative word is held, not read as "off"
    expect(holdWord(2n ** 53n - 1n)).toBe(2 ** 53 - 1)
    expect(() => holdWord(2n ** 53n)).toThrow(RangeError)
    expect(() => holdWord(-(2n ** 61n))).toThrow(RangeError)
    expect(HOLD_OFF < HOLD_ABOVE).toBe(true)
    // the patch's default is the sentinel, and its comparison is `> HOLD_ABOVE`
    const { m } = await load()
    expect(m.inputs.find((p) => p.name === 'param:hold_tau')!.default).toBe(HOLD_OFF)
    const bounds: unknown[] = []
    JSON.parse(readFileSync(source, 'utf-8'), (_key, v) => {
      if (v?.op === 'gt' && v.args?.[0]?.op === 'param' && v.args[0].name === 'hold_tau') bounds.push(v.args[1])
      return v
    })
    expect(bounds).toEqual([HOLD_ABOVE, HOLD_ABOVE]) // the LFO clock and the pulse clock
  })

  test('a negative clock word (an anchored offset before τ = 0) is held, not swept', async () => {
    const { k, m } = await load()
    const hold = k.paramIndex('param:hold_tau')
    const P = 256
    // Half a cycle of offset puts the first cycle's phase 0 before τ = 0.
    const curve = cycleCurve(k, m.rate, 0, 1, 110, P, 1n << 31n, hold)!
    expect(curve.taus[0]! < 0n).toBe(true)
    expect(k.getParam(hold)).toBe(HOLD_OFF)
    k.setParam(hold, holdWord(curve.taus[0]!))
    const held = k.renderAt(curve.taus)
    k.setParam(hold, HOLD_OFF)
    const free = k.renderAt(curve.taus)
    let moved = 0
    for (let j = 0; j < P; j++) {
      expect(held[j * C + 1]).toBe(curve.data[j]!)
      expect(held[j * C + 2]).toBe(held[2]!) // the LFO and the envelope stay put
      expect(held[j * C + 3]).toBe(held[3]!)
      if (free[j * C + 3] !== free[3]) moved++
    }
    expect(moved).toBeGreaterThan(0) // unheld, the envelope moves over the cycle
  })
})
