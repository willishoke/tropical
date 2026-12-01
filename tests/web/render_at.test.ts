/**
 * render_at.test.ts — `WasmKernel.renderAt`: the kernel evaluated at
 * caller-chosen Q48.16 clock values, and the player's curve display built on
 * it (`web/worker/curve.ts`).
 *
 *  1. One period of a spline oscillator across N fractional-frame τ values
 *     equals the f64 reference spline at the exact integer phase each τ
 *     gives (`design/spline.md`), for both bases, at τ near 0 and ten hours
 *     in, on a two-channel kernel (so a channel-stride bug cannot pass). The
 *     τ values carry fraction bits the reference reads, so a kernel that
 *     dropped them would fail.
 *  2. At whole frames, `renderAt` is `render` bit for bit.
 *  3. The display path: `cycleCurve` is `renderAt` on its τ grid bit for bit,
 *     starts at the cycle's phase 0, closes, follows a param write, and two
 *     redraws within one cycle at fixed knobs draw the same curve.
 *  4. The display of an anchored clock (the shipped spline patches, whose
 *     frequency knobs are anchored): after an anchored write ten hours in,
 *     each display still starts at its clock's phase 0, now offset by the
 *     `#phase` companion, and draws the same shape (the wave channels equal
 *     the reference spline at each point's exact phase); the curve read with
 *     offset 0, as the display did before, is rotated. Under fixed knobs two
 *     redraws within one cycle are identical and a later cycle is the same
 *     shape. Through `RenderAhead`, a knob spliced in redraws the same way.
 */
import { describe, test, expect, afterAll } from 'bun:test'
import { spawnSync } from 'bun'
import { readFileSync, writeFileSync, existsSync, mkdtempSync, rmSync } from 'fs'
import { join, resolve, dirname } from 'path'
import { tmpdir } from 'os'
import { fileURLToPath } from 'url'
import { WasmKernel, ParamWriter, tauOfFrame, type KernelManifest } from '../../web/runtime/index'
import {
  channelAt, cycleCurve, cycleTaus, displayClock, displayCurve, displayFreq, phasorInc, type CycleDisplay,
} from '../../web/worker/curve'
import { RenderAhead } from '../../web/worker/render_ahead'

const __dirname = dirname(fileURLToPath(import.meta.url))
const repoRoot = resolve(__dirname, '../..')
const diffcli = resolve(repoRoot, 'lean/.lake/build/bin/diffcli')
const distDir = resolve(repoRoot, 'web/dist/patches')
const cliEnv = { ...process.env, PATH: `${process.env.HOME}/.elan/bin:${process.env.PATH}` }
const scratch = mkdtempSync(join(tmpdir(), 'render-at-'))
afterAll(() => rmSync(scratch, { recursive: true, force: true }))

type Basis = 'CatmullRom' | 'BSpline'
const FREQ = 220
const WAVE12 = [0, 0.8, 0.5, 0.9, 0.2, 0.4, 0, -0.4, -0.2, -0.9, -0.5, -0.8]
const WAVE5 = [0.25, -0.5, 0.75, 1, -0.125]

const phaseOf = (instance: string) => ({ op: 'toInt', args: [
  { op: 'mul', args: [{ op: 'ref', instance, output: 'phase' }, 4294967296] }] })

/** One clock at `FREQ` reading two periodic splines: channel 0 a Catmull-Rom
 *  over `WAVE12` whose points are params `c0…`, channel 1 a B-spline over
 *  `WAVE5` at fixed points. */
function twoSplines() {
  return {
    schema: 'tropical_program_2', name: 'render_at_splines',
    body: { op: 'block', decls: [
      ...WAVE12.map((value, j) => ({ op: 'paramDecl', name: `c${j}`, value })),
      { op: 'instanceDecl', name: 'clock', program: 'ClockPhasor', inputs: { clk: { op: 'clock' }, freq: FREQ } },
      { op: 'instanceDecl', name: 'cr', program: `PeriodicCatmullRom${WAVE12.length}`, inputs: {
        phase: phaseOf('clock'), ...Object.fromEntries(WAVE12.map((_, j) => [`c${j}`, { op: 'param', name: `c${j}` }])) } },
      { op: 'instanceDecl', name: 'bs', program: `PeriodicBSpline${WAVE5.length}`, inputs: {
        phase: phaseOf('clock'), ...Object.fromEntries(WAVE5.map((v, j) => [`c${j}`, v])) } },
    ], assigns: [
      { op: 'outputAssign', name: 'dac.out', expr: { op: 'ref', instance: 'cr', output: 'out' } },
      { op: 'outputAssign', name: 'dac.out', channel: 1, expr: { op: 'ref', instance: 'bs', output: 'out' } },
    ] },
  }
}

async function compile(name: string, program: unknown): Promise<{ k: WasmKernel; m: KernelManifest }> {
  const src = join(scratch, `${name}.json`), wasm = join(scratch, `${name}.wasm`)
  writeFileSync(src, JSON.stringify(program))
  const w = spawnSync([diffcli, 'compile-wasm', src, `--out=${wasm}`, '--frames', '128'], { cwd: repoRoot, env: cliEnv })
  if (w.exitCode !== 0) throw new Error(`compile-wasm failed: ${w.stderr?.toString()}`)
  const c = spawnSync([diffcli, 'compile-kernel', src, '--frames', '128'], { cwd: repoRoot, env: cliEnv })
  if (c.exitCode !== 0) throw new Error(`compile-kernel failed: ${c.stderr?.toString()}`)
  const m = JSON.parse(c.stdout.toString()) as KernelManifest
  return { k: await WasmKernel.instantiate(new Uint8Array(readFileSync(wasm)), m), m }
}

// ── The reference ─────────────────────────────────────────────────────────

/** The phase on ℤ/2³² at Q48.16 clock `tau`: `⌊inc · τ / 2¹⁶⌋ mod 2³²`. */
const phaseAt = (inc: bigint, tau: bigint) => ((inc * tau) >> 16n) & 0xffffffffn

/** The cardinal weights of the window at `t` (Tropicaltest/Spline.lean). */
function weights(basis: Basis, t: number): number[] {
  const t2 = t * t, t3 = t2 * t
  if (basis === 'CatmullRom')
    return [(-t3 + 2 * t2 - t) / 2, (3 * t3 - 5 * t2 + 2) / 2, (-3 * t3 + 4 * t2 + t) / 2, (t3 - t2) / 2]
  const u = 1 - t
  return [(u * u * u) / 6, (3 * t3 - 6 * t2 + 4) / 6, (-3 * t3 + 3 * t2 + 3 * t + 1) / 6, t3 / 6]
}

/** The periodic spline at integer phase `p` (Q0.32): segment `⌊p·K / 2³²⌋`,
 *  local coordinate the fraction, window `c[i−1 … i+2]` mod K. */
function splineAt(basis: Basis, cs: number[], p: bigint): number {
  const K = cs.length, s = p * BigInt(K)
  const i = Number(s >> 32n), t = Number(s & 0xffffffffn) / 2 ** 32
  const w = weights(basis, t)
  let v = 0
  for (let j = 0; j < 4; j++) v += w[j]! * cs[(((i - 1 + j) % K) + K) % K]!
  return v
}

const CHANNELS: [Basis, number[]][] = [['CatmullRom', WAVE12], ['BSpline', WAVE5]]
const FAR = 44100 * 36000 // ten hours in

describe('WasmKernel.renderAt', () => {
  const N = 1000

  test(`one period at ${N} fractional τ ≡ the f64 reference spline, both channels`, async () => {
    const { k, m } = await compile('two', twoSplines())
    expect(k.outputChannelCount).toBe(2)
    const inc = phasorInc(FREQ, m.rate)
    const cycle = (1n << 48n) / inc // one cycle in clock words
    for (const start of [0, FAR]) {
      const tau0 = tauOfFrame(start)
      const taus = BigInt64Array.from({ length: N }, (_, j) => tau0 + (cycle * BigInt(j)) / BigInt(N))
      const got = k.renderAt(taus)
      expect(got.length).toBe(2 * N)
      CHANNELS.forEach(([basis, cs], c) => {
        let worst = 0, fractional = 0, fractionMatters = 0
        for (let j = 0; j < N; j++) {
          const want = splineAt(basis, cs, phaseAt(inc, taus[j]!))
          worst = Math.max(worst, Math.abs(got[2 * j + c]! - want))
          if ((taus[j]! & 0xffffn) !== 0n) {
            fractional++
            if (splineAt(basis, cs, phaseAt(inc, taus[j]! & ~0xffffn)) !== want) fractionMatters++
          }
        }
        expect(worst).toBeLessThanOrEqual(1e-12)
        expect(fractional).toBeGreaterThan(N * 0.9)
        expect(fractionMatters).toBeGreaterThan(N * 0.9)
      })
    }
  })

  async function expectWholeFramesAreRender(k: WasmKernel, start: number, M: number) {
    k.seek(start)
    const rendered = k.render(M)
    const at = k.renderAt(BigInt64Array.from({ length: M }, (_, n) => tauOfFrame(start + n)))
    expect(at.length).toBe(rendered.length)
    for (let i = 0; i < at.length; i++) expect(at[i]).toBe(rendered[i]!)
    // renderAt leaves the frame counter alone
    expect(k.frame).toBe(start + M)
  }

  test('at whole frames renderAt ≡ render bit for bit (τ = 0 and ten hours in)', async () => {
    const { k } = await compile('whole', twoSplines())
    await expectWholeFramesAreRender(k, 0, 1000)
    await expectWholeFramesAreRender(k, FAR + 17, 300)
  })

  const shipped = existsSync(join(distDir, 'spline-voice.wasm'))
  ;(shipped ? test : test.skip)('at whole frames renderAt ≡ render bit for bit (shipped spline-voice, 3 channels)', async () => {
    const m = JSON.parse(readFileSync(join(distDir, 'spline-voice.manifest.json'), 'utf-8')) as KernelManifest
    const k = await WasmKernel.instantiate(new Uint8Array(readFileSync(join(distDir, 'spline-voice.wasm'))), m)
    expect(k.outputChannelCount).toBe(3)
    await expectWholeFramesAreRender(k, 3000, 777)
  })

  test('tauOfFrame is exact or refuses', () => {
    expect(tauOfFrame(1.5)).toBe(98304n)
    expect(tauOfFrame(2 ** -16)).toBe(1n)
    expect(() => tauOfFrame(1 / 3)).toThrow(RangeError)
    expect(() => tauOfFrame(2 ** 40)).toThrow(RangeError)
  })
})

describe('cycleCurve (the player\'s curve display)', () => {
  const P = 512

  test('is renderAt on its τ grid bit for bit, on each channel, and the reference spline', async () => {
    const { k, m } = await compile('display', twoSplines())
    const inc = phasorInc(FREQ, m.rate)
    for (const frame of [123457, FAR + 5]) {
      CHANNELS.forEach(([basis, cs], c) => {
        const curve = cycleCurve(k, m.rate, frame, c, FREQ, P)!
        const again = k.renderAt(curve.taus)
        for (let j = 0; j < P; j++) {
          expect(curve.data[j]).toBe(again[2 * j + c]!)
          expect(Math.abs(curve.data[j]! - splineAt(basis, cs, phaseAt(inc, curve.taus[j]!)))).toBeLessThanOrEqual(1e-12)
        }
      })
    }
  })

  test('starts at phase 0 of the cycle containing the frame, and closes', async () => {
    const { k, m } = await compile('phase0', twoSplines())
    const inc = phasorInc(FREQ, m.rate)
    const oneWord = inc >> 16n // the phase one clock word advances, at most
    for (const frame of [0, 99, 123457, FAR + 5]) {
      const c = cycleCurve(k, m.rate, frame, 0, FREQ, P)!
      const T = tauOfFrame(frame)
      // the frame lies in the drawn cycle
      expect(c.taus[0]! <= T).toBe(true)
      expect(T < c.taus[0]! + ((1n << 48n) + inc - 1n) / inc).toBe(true)
      // point 0 is the cycle's phase 0 on the Q48.16 grid, point j phase j/P
      for (let j = 0; j < P; j += 37) {
        const want = (BigInt(j) << 32n) / BigInt(P)
        const got = phaseAt(inc, c.taus[j]!)
        expect(got >= want && got <= want + oneWord + 1n).toBe(true)
      }
      // the cycle closes: phase 1 of this cycle (phase 0 of the next) is
      // point 0's value, to within one clock word of phase
      const next = BigInt64Array.of((((c.cycle + 1n) << 48n) + inc - 1n) / inc)
      expect(next[0]! > c.taus[P - 1]!).toBe(true)
      const end = channelAt(k, next, 0)[0]!
      expect(Math.abs(end - c.data[0]!)).toBeLessThan(1e-6)
    }
  })

  test('two redraws within one cycle draw the same curve; a later cycle the same shape', async () => {
    const { k, m } = await compile('redraw', twoSplines())
    // frames 10 and 150 into the cycle containing frame 100 000 (≈ 200 frames long)
    const start = Number(cycleCurve(k, m.rate, 100_000, 0, FREQ, 2)!.taus[0]! >> 16n) + 1
    const a = cycleCurve(k, m.rate, start + 10, 0, FREQ, P)!
    const b = cycleCurve(k, m.rate, start + 150, 0, FREQ, P)!
    expect(b.cycle).toBe(a.cycle)
    for (let j = 0; j < P; j++) expect(b.data[j]).toBe(a.data[j]!)
    const later = cycleCurve(k, m.rate, 100_000 + 44100 * 60, 0, FREQ, P)!
    expect(later.cycle > a.cycle).toBe(true)
    for (let j = 0; j < P; j++) expect(Math.abs(later.data[j]! - a.data[j]!)).toBeLessThan(1e-6)
  })

  test('follows a param write (the curve is the kernel, not a host recomputation)', async () => {
    const { k, m } = await compile('follows', twoSplines())
    const inc = phasorInc(FREQ, m.rate)
    const before = cycleCurve(k, m.rate, 5000, 0, FREQ, P)!
    const i = k.paramIndex('param:c3')
    expect(i).toBeGreaterThanOrEqual(0)
    k.setParam(i, -0.7)
    const after = cycleCurve(k, m.rate, 5000, 0, FREQ, P)!
    const moved = WAVE12.map((v, j) => (j === 3 ? -0.7 : v))
    let changed = 0
    for (let j = 0; j < P; j++) {
      if (after.data[j] !== before.data[j]) changed++
      expect(Math.abs(after.data[j]! - splineAt('CatmullRom', moved, phaseAt(inc, after.taus[j]!)))).toBeLessThanOrEqual(1e-12)
    }
    expect(changed).toBeGreaterThan(P / 4)
  })

  test('the display frequency comes from the kernel\'s own param cell', async () => {
    const { k } = await compile('freq', twoSplines())
    expect(displayFreq(k, { channel: 0, freq: FREQ })).toBe(FREQ)
    expect(displayFreq(k, { channel: 0, freqParam: 'missing' })).toBeNull()
    expect(displayFreq(k, { channel: 0, freqParam: 'c1' })).toBe(0.8)
    k.setParam(k.paramIndex('param:c1'), 3.5)
    expect(displayFreq(k, { channel: 0, freqParam: 'c1' })).toBe(3.5)
    expect(() => cycleCurve(k, 44100, 0, 0, FREQ, 1)).toThrow(RangeError)
    expect(() => cycleCurve(k, 44100, 0, 2, FREQ, 16)).toThrow(RangeError)
  })
})

// ── 4. The display of an anchored clock ───────────────────────────────────

const shippedSplines = ['spline-voice', 'spline-tremolo'].every((slug) => existsSync(join(distDir, `${slug}.wasm`)))
;(shippedSplines ? describe : describe.skip)('the display of an anchored clock (shipped spline patches)', () => {
  const P = 512
  type Entry = { slug: string; audio: number[]; displays: CycleDisplay[] }
  const entry = (slug: string): Entry => {
    const index = JSON.parse(readFileSync(join(distDir, 'index.json'), 'utf-8')) as Entry[]
    return index.find((e) => e.slug === slug)!
  }
  async function shipped(slug: string): Promise<{ k: WasmKernel; m: KernelManifest }> {
    const m = JSON.parse(readFileSync(join(distDir, `${slug}.manifest.json`), 'utf-8')) as KernelManifest
    return { k: await WasmKernel.instantiate(new Uint8Array(readFileSync(join(distDir, `${slug}.wasm`))), m), m }
  }
  /** The anchored write each display's clock gets. */
  const MOVE: Record<string, number> = { pitch: 311, rate: 3.7, lfo: 5.3 }
  /** Channel 1 of both patches taps the 12-point Catmull-Rom wave over
   *  `WAVE12` (the patches' `c0…c11` defaults); its value at an exact phase
   *  is the reference spline there. Channel 2 (an envelope through
   *  PhaseClip, or the same wave at LFO rate) is checked against the shape
   *  drawn before the write. */
  const exactWave = (d: CycleDisplay) => d.channel === 1
  const maxDiff = (a: Float64Array, b: Float64Array) => a.reduce((w, x, j) => Math.max(w, Math.abs(x - b[j]!)), 0)

  /** Point j of `c` lies at the clock's phase j/P (at most one word past it)
   *  by the kernel's phase law with offset `off`, and a wave channel is the
   *  reference spline at that exact phase. */
  function expectPhase0(c: { taus: BigInt64Array; data: Float64Array }, d: CycleDisplay, inc: bigint, off: bigint) {
    const oneWord = inc >> 16n
    for (let j = 0; j < P; j++) {
      const phase = (((inc * c.taus[j]!) >> 16n) + off) & 0xffffffffn
      const want = (BigInt(j) << 32n) / BigInt(P)
      expect(phase >= want && phase <= want + oneWord + 1n).toBe(true)
      if (exactWave(d))
        expect(Math.abs(c.data[j]! - splineAt('CatmullRom', WAVE12, phase))).toBeLessThanOrEqual(1e-12)
    }
  }

  test('follows an anchored write ten hours in, from its clock\'s phase 0; offset 0 draws it rotated', async () => {
    for (const slug of ['spline-voice', 'spline-tremolo']) {
      const { k, m } = await shipped(slug)
      const writer = new ParamWriter(m)
      const displays = entry(slug).displays
      expect(displays.length).toBe(2)
      // the shapes before any write (offset 0)
      const before = displays.map((d) => displayCurve(k, m, 1000, d, P)!.data)
      for (const [i, d] of displays.entries()) {
        const name = `param:${d.freqParam!}`
        expect(m.inputs.find((p) => p.name === name)?.discipline?.discipline).toBe('anchor')
        expect(displayClock(k, m, d)!.offset).toBe(0n)
        writer.write(k, name, MOVE[d.freqParam!]!, FAR)
        const clock = displayClock(k, m, d)!
        expect(clock.freq).toBe(MOVE[d.freqParam!]!)
        expect(clock.offset).not.toBe(0n) // the write moved the #phase companion
        const inc = phasorInc(clock.freq, m.rate)
        for (const frame of [FAR, FAR + 4321]) {
          const c = displayCurve(k, m, frame, d, P)!
          // the frame lies in the drawn cycle
          const T = tauOfFrame(frame)
          expect(c.taus[0]! <= T && T < c.taus[0]! + ((1n << 48n) + inc - 1n) / inc).toBe(true)
          expectPhase0(c, d, inc, clock.offset)
          // the same shape as before the write
          expect(maxDiff(c.data, before[i]!)).toBeLessThan(1e-5)
          // read with offset 0 (the display before this change), it is rotated
          const naive = cycleCurve(k, m.rate, frame, d.channel, clock.freq, P)!
          expect(maxDiff(naive.data, before[i]!)).toBeGreaterThan(0.05)
        }
      }
    }
  })

  test('holds still under fixed knobs after an anchored write: redraws within a cycle identical, a later cycle the same shape', async () => {
    for (const slug of ['spline-voice', 'spline-tremolo']) {
      const { k, m } = await shipped(slug)
      const writer = new ParamWriter(m)
      for (const d of entry(slug).displays) writer.write(k, `param:${d.freqParam!}`, MOVE[d.freqParam!]!, FAR)
      for (const d of entry(slug).displays) {
        const { freq, offset } = displayClock(k, m, d)!
        const inc = phasorInc(freq, m.rate)
        const first = displayCurve(k, m, FAR + 10_000, d, P)!
        // two frames inside the cycle that holds FAR + 10 000: just past its
        // phase 0, and 0.9 of a cycle later
        const start = Number(first.taus[0]! >> 16n) + 1
        const span = Number((1n << 48n) / inc >> 16n)
        const a = displayCurve(k, m, start, d, P)!
        const b = displayCurve(k, m, start + Math.floor(0.9 * span), d, P)!
        expect(b.cycle).toBe(a.cycle)
        for (let j = 0; j < P; j++) expect(b.data[j]).toBe(a.data[j]!)
        const later = displayCurve(k, m, FAR + m.rate * 60, d, P)!
        expect(later.cycle > a.cycle).toBe(true)
        expect(maxDiff(later.data, a.data)).toBeLessThan(1e-5)
        // the grid is the one cycleTaus gives for this clock
        expect(later.taus).toEqual(cycleTaus(inc, FAR + m.rate * 60, P, offset).taus)
      }
    }
  })

  test('at τ = 0 an offset clock\'s first phase 0 can precede τ = 0: the curve starts at a negative word, still phase 0', async () => {
    const { k, m } = await shipped('spline-voice')
    const d = entry('spline-voice').displays[0]!
    const before = displayCurve(k, m, 0, d, P)!
    k.setParam(k.paramIndex('param:pitch#phase'), 0.75)
    const { freq, offset } = displayClock(k, m, d)!
    expect(offset).toBe(3n << 30n)
    const c = displayCurve(k, m, 0, d, P)!
    expect(c.taus[0]! < 0n).toBe(true)
    expect(c.cycle).toBe(0n)
    expectPhase0(c, d, phasorInc(freq, m.rate), offset)
    expect(maxDiff(c.data, before.data)).toBeLessThan(1e-5)
  })

  test('through the renderer: a pitch knob spliced by RenderAhead ten hours in redraws from the new clock\'s phase 0', async () => {
    for (const slug of ['spline-voice', 'spline-tremolo']) {
      const { k, m } = await shipped(slug)
      const ra = new RenderAhead(m.rate, () => {}, () => 0, {}, (e) => { throw new Error(e) })
      const t = ra.beginLoad()
      ra.adopt(t, k, m, entry(slug).audio)
      ra.playhead(0)
      while (ra.step()) { /* splice the patch in and render ahead */ }
      const d = entry(slug).displays[0]!
      const before = displayCurve(k, m, 1000, d, P)!.data
      ra.playhead(FAR)
      while (ra.step()) { /* the playhead jumped: resume there */ }
      ra.setParam('param:pitch', MOVE.pitch!)
      ra.step()
      const src = ra.displaySource()!
      expect(src.kernel).toBe(k)
      const clock = displayClock(k, m, d)!
      expect(clock.freq).toBe(MOVE.pitch!)
      expect(clock.offset).not.toBe(0n)
      const c = displayCurve(src.kernel, m, src.frame, d, P)!
      expectPhase0(c, d, phasorInc(clock.freq, m.rate), clock.offset)
      expect(maxDiff(c.data, before)).toBeLessThan(1e-5)
    }
  })
})
