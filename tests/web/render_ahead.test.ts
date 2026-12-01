/**
 * render_ahead.test.ts — the browser player's underrun resilience, measured
 * in virtual time against shipped kernels (`playout_sim.ts`; no audio device,
 * no browser). The same stall schedule hits the thread that renders the
 * kernel: the audio thread for the old direct-render processor, the
 * render-ahead Worker for the new one.
 *
 *  1. Purity: with no knob moving, frames rendered ahead are the frames the
 *     direct processor renders in place, sample for sample.
 *  2. Seeded 5–200 ms stalls: render-ahead plays no zero-filled quantum and
 *     takes no step beyond the patch's own; the direct processor underruns.
 *  3. A sustained overload past the lookahead: underrun concealment fades out
 *     and back in, never stepping, and resumes at the wall-clock τ.
 *  4. A knob splice is exactly an in-place write at the splice frame (the
 *     anchor discipline's continuity point), `marginMs` after the move; a
 *     splice that lands late crossfades; a drag through the stall schedule
 *     shows what `controlBudget` trades.
 *  5. A patch swap fades the old patch out and the new one in, gap-free.
 *  6. The per-chunk render cost of every shipped patch, against which the
 *     lookahead default is set.
 *  7. The spline patches' frequency knobs (`pitch`, the pulse `rate`, the
 *     `lfo` rate) are anchored: a move mid-playout, and a write ten hours in,
 *     steps the output by no more than the patch's own steady-state largest
 *     step. The same patch with its knobs raw (the source with the
 *     disciplines removed, compiled here) jumps, so the check discriminates.
 *
 * Needs web/dist/patches (`bun web/build_patches.ts`) and, for 7, diffcli.
 */
import { describe, test, expect, afterAll, setDefaultTimeout } from 'bun:test'
import { spawnSync } from 'bun'
import { readFileSync, writeFileSync, existsSync, mkdtempSync, rmSync } from 'fs'
import { join, resolve, dirname } from 'path'
import { tmpdir } from 'os'
import { fileURLToPath } from 'url'
import { WasmKernel, ParamWriter, kernelParams, type KernelManifest } from '../../web/runtime/index'
import { RENDER_AHEAD_DEFAULTS, RenderAhead } from '../../web/worker/render_ahead'
import { cycleCurve } from '../../web/worker/curve'
import {
  simulate, zeroQuanta, maxStep, firstDiff, stallSchedule, type SimConfig,
} from './playout_sim'

setDefaultTimeout(120_000)

const __dirname = dirname(fileURLToPath(import.meta.url))
const repoRoot = resolve(__dirname, '../..')
const distDir = resolve(repoRoot, 'web/dist/patches')
const diffcli = process.env.TROPICAL_DIFFCLI
  ? resolve(process.env.TROPICAL_DIFFCLI)
  : resolve(repoRoot, 'lean/.lake/build/bin/diffcli')
const scratch = mkdtempSync(join(tmpdir(), 'render-ahead-'))
afterAll(() => rmSync(scratch, { recursive: true, force: true }))
const DEVICE_FRAMES = 256
const STALL_MS = 20_000
const stalls = stallSchedule(1, STALL_MS)
const overload = [{ at: 5000, ms: 600 }]
/** Render cost as a share of real time, rounded up from the per-chunk timing
 *  below (fixed, so the simulation is deterministic). */
const COST: Record<string, number> = { 'tz-flanger': 0.006, 'spectral-filter-fm': 0.05 }

async function load(slug: string): Promise<{ k: WasmKernel; m: KernelManifest }> {
  const m = JSON.parse(readFileSync(join(distDir, `${slug}.manifest.json`), 'utf-8')) as KernelManifest
  const k = await WasmKernel.instantiate(new Uint8Array(readFileSync(join(distDir, `${slug}.wasm`))), m)
  return { k, m }
}

/** The kernel channels the player sends to the device for `slug`: its
 *  index entry's `audio` (the rest are taps). */
function audioOf(slug: string): number[] {
  const index = JSON.parse(readFileSync(join(distDir, 'index.json'), 'utf-8')) as { slug: string; audio: number[] }[]
  const e = index.find((x) => x.slug === slug)
  if (!e) throw new Error(`${slug} is not in index.json`)
  return e.audio
}

/** `slug`'s source patch with every `paramDecl`'s discipline removed (every
 *  knob raw: the spline patches as they were before their frequency knobs
 *  were anchored), compiled into the scratch directory as `<slug>-raw`. */
function compileRaw(slug: string): string {
  const name = `${slug}-raw`
  if (existsSync(join(scratch, `${name}.manifest.json`))) return name
  const patch = JSON.parse(readFileSync(join(repoRoot, 'web/patches', `${slug}.json`), 'utf-8'))
  for (const d of patch.body.decls) if (d.op === 'paramDecl') { delete d.discipline; delete d.glide_dur_sec }
  const src = join(scratch, `${name}.json`)
  writeFileSync(src, JSON.stringify(patch))
  const w = spawnSync([diffcli, 'compile-wasm', src, `--out=${join(scratch, `${name}.wasm`)}`, '--frames', '128'], { cwd: repoRoot })
  if (w.exitCode !== 0) throw new Error(`compile-wasm failed: ${w.stderr.toString()}`)
  const k = spawnSync([diffcli, 'compile-kernel', src, '--frames', '128'], { cwd: repoRoot })
  if (k.exitCode !== 0) throw new Error(`compile-kernel failed: ${k.stderr.toString()}`)
  writeFileSync(join(scratch, `${name}.manifest.json`), k.stdout.toString())
  return name
}

async function loadFrom(dir: string, name: string): Promise<{ k: WasmKernel; m: KernelManifest }> {
  const m = JSON.parse(readFileSync(join(dir, `${name}.manifest.json`), 'utf-8')) as KernelManifest
  const k = await WasmKernel.instantiate(new Uint8Array(readFileSync(join(dir, `${name}.wasm`))), m)
  return { k, m }
}

async function run(slug: string, cfg: Omit<SimConfig, 'kernel' | 'manifest'>) {
  const { k, m } = await load(slug)
  return simulate({
    deviceFrames: DEVICE_FRAMES, renderMsPerFrame: ((COST[slug] ?? 0) * 1000) / m.rate,
    audio: audioOf(slug),
    ...cfg, kernel: k, manifest: m,
  })
}

const rows: string[] = []
const row = (...cells: (string | number)[]) => rows.push(`| ${cells.join(' | ')} |`)

describe('render-ahead playout (virtual time, no audio device)', () => {
  if (!existsSync(join(distDir, 'index.json'))) {
    test.skip('(skipped: run `bun web/build_patches.ts` first)', () => {})
    return
  }

  for (const slug of ['tz-flanger', 'spectral-filter-fm']) {
    test(`${slug}: stalls, overload, purity`, async () => {
      const directClean = await run(slug, { variant: 'direct', durationMs: STALL_MS })
      const aheadClean = await run(slug, { variant: 'ahead', durationMs: STALL_MS })
      const normal = maxStep(directClean.out)

      // 1. purity
      const o = aheadClean.origin
      expect(o).toBeGreaterThan(0)
      const n = aheadClean.out.length - o
      expect(firstDiff(aheadClean.out.subarray(o), directClean.out.subarray(0, n))).toBe(-1)
      expect(zeroQuanta(aheadClean.out).quanta).toBe(0)

      // 2. seeded stalls
      const d = await run(slug, { variant: 'direct', durationMs: STALL_MS, stalls })
      const a = await run(slug, { variant: 'ahead', durationMs: STALL_MS, stalls })
      const dz = zeroQuanta(d.out), az = zeroQuanta(a.out)
      expect(dz.quanta).toBeGreaterThan(0) // the schedule does hurt the old path
      expect(az.quanta).toBe(0)
      expect(a.deviceUnderruns).toBe(0)
      expect(maxStep(a.out)).toBe(normal)

      // 3. sustained overload: one underrun, concealed, resumed on the wall clock
      const dov = await run(slug, { variant: 'direct', durationMs: STALL_MS, stalls: overload })
      const aov = await run(slug, { variant: 'ahead', durationMs: STALL_MS, stalls: overload })
      const dovz = zeroQuanta(dov.out), aovz = zeroQuanta(aov.out)
      expect(aovz.events).toBe(1)
      expect(aov.processor!.underruns).toBe(1)
      expect(maxStep(aov.out)).toBeLessThanOrEqual(normal * 1.25)
      const tail = aheadClean.rate // the last second
      expect(firstDiff(aov.out.subarray(-tail), aheadClean.out.subarray(-tail))).toBe(-1)

      const ratio = (x: Float32Array) => (maxStep(x) / normal).toFixed(2)
      row(slug, `seeded stalls (${stalls.length}, 5–200 ms)`, 'direct', dz.quanta, dz.events, ratio(d.out))
      row(slug, `seeded stalls (${stalls.length}, 5–200 ms)`, 'render-ahead', az.quanta, az.events, ratio(a.out))
      row(slug, 'overload (600 ms stall)', 'direct', dovz.quanta, dovz.events, ratio(dov.out))
      row(slug, 'overload (600 ms stall)', 'render-ahead', aovz.quanta, aovz.events, ratio(aov.out))
    })
  }

  test('spectral-filter-fm: a knob splice is an in-place write at the splice frame', async () => {
    const slug = 'spectral-filter-fm', dur = 3000, at = 1000
    for (const [name, value] of [['param:f0.value', 220], ['param:level.value', 0.1]] as const) {
      const controls = [{ at, msg: { type: 'param' as const, name, value } }]
      const latency: Record<string, number> = {}
      for (const variant of ['direct', 'ahead'] as const) {
        const base = await run(slug, { variant, durationMs: dur })
        const moved = await run(slug, { variant, durationMs: dur, controls })
        // the device frame playing when the knob moved
        const heard = (at * base.rate) / 1000 - DEVICE_FRAMES
        latency[variant] = firstDiff(base.out, moved.out) - heard
        if (variant !== 'ahead') continue
        // the same kernel written in place at the splice frame plays the same
        // samples: the splice is no different from today's write at a block
        const { k, m } = await load(slug)
        const S = moved.splices[1]! - moved.origin
        const N = moved.out.length - moved.origin
        const ref = [new Float32Array(N), new Float32Array(N)]
        k.beginFadeIn(0)
        k.process(ref.map((c) => c.subarray(0, S)), S)
        new ParamWriter(m).write(k, name, value, k.frame)
        k.process(ref.map((c) => c.subarray(S)), N - S)
        expect(firstDiff(ref[0]!, moved.out.subarray(moved.origin))).toBe(-1)
      }
      const margin = Math.round((RENDER_AHEAD_DEFAULTS.marginMs * 44100) / 1000)
      expect(latency.ahead!).toBeGreaterThanOrEqual(margin)
      expect(latency.ahead!).toBeLessThan(margin + 4 * 128 + DEVICE_FRAMES)
      const ms = (f: number) => `${f} (${((f / 44100) * 1000).toFixed(1)} ms)`
      row(slug, `knob ${name.replace('param:', '')} latency, frames`, 'direct', ms(latency.direct!), '', '')
      row(slug, `knob ${name.replace('param:', '')} latency, frames`, 'render-ahead', ms(latency.ahead!), '', '')
    }
  })

  // A spline control point and the envelope's pulse width are plain `param:`
  // slots: a write at the splice is the in-place write at that frame.
  test('spline-voice: a control-point write and a width write land at the splice', async () => {
    const slug = 'spline-voice', dur = 3000, at = 1000
    for (const [name, value] of [['param:c3', -0.7], ['param:width', 0.8]] as const) {
      const controls = [{ at, msg: { type: 'param' as const, name, value } }]
      const base = await run(slug, { variant: 'ahead', durationMs: dur })
      const moved = await run(slug, { variant: 'ahead', durationMs: dur, controls })
      const heard = (at * base.rate) / 1000 - DEVICE_FRAMES
      const margin = Math.round((RENDER_AHEAD_DEFAULTS.marginMs * base.rate) / 1000)
      expect(firstDiff(base.out, moved.out) - heard).toBeGreaterThanOrEqual(margin)
      const { k, m } = await load(slug)
      const S = moved.splices[1]! - moved.origin
      const N = moved.out.length - moved.origin
      const ref = new Float32Array(N)
      const audio = audioOf(slug)
      k.beginFadeIn(0)
      k.process([ref.subarray(0, S)], S, audio)
      new ParamWriter(m).write(k, name, value, k.frame)
      k.process([ref.subarray(S)], N - S, audio)
      expect(firstDiff(ref, moved.out.subarray(moved.origin))).toBe(-1)
      // and the write did change what plays after the splice
      expect(firstDiff(base.out, moved.out)).toBeGreaterThanOrEqual(moved.splices[1]!)
    }
  })

  // The frequency knobs of the spline patches drive a `ClockPhasor` on τ
  // bare, so they are anchored: a write moves the clock's `#phase` offset by
  // the phase jump `Δinc·τ` and the phase is continuous at the splice. The
  // step at the splice is then one the patch takes anyway, so the largest
  // step around it is at most the patch's own steady-state largest step (at
  // the old and the new value). Written raw, the phase jumps by `Δinc·τ` to
  // an effectively arbitrary point: how far the output steps depends on
  // where it lands (it can land near where it was), so each knob moves to
  // several values; every anchored write holds the bound, and some raw write
  // of each knob breaks it.
  const FREQ_KNOBS = [
    ['spline-voice', 'param:pitch', [233, 262, 311, 440]],
    ['spline-voice', 'param:rate', [2.5, 3.1, 4.7, 7]],
    ['spline-tremolo', 'param:pitch', [175, 196, 247, 330]],
    ['spline-tremolo', 'param:lfo', [4.3, 5.5, 8, 13]],
  ] as const
  /** Frames either side of the splice that count as "around" it. */
  const W = 256
  /** The largest step within `W` frames of the splice `S`, against the
   *  steady-state largest step `steady`: the largest step of the same patch
   *  outside that window (before it at the old value, after it at the new
   *  one). The window is excluded from `steady`, so the ratio measures the
   *  splice: above 1 when the window holds a step the patch does not take
   *  anywhere else. */
  const spliceRatio = (out: Float32Array, S: number, steady: number) => {
    const splice = maxStep(out.subarray(S - W, S + W))
    return { splice, steady, ratio: splice / steady }
  }
  const knobRows: string[] = []
  const knobRow = (slug: string, name: string, value: number, where: string,
      r: ReturnType<typeof spliceRatio>, a: ReturnType<typeof spliceRatio>) =>
    knobRows.push(`| ${slug} | ${name.replace('param:', '')} → ${value} | ${where} | ${a.steady.toFixed(4)} | ` +
      `${r.splice.toFixed(4)} (${r.ratio.toFixed(2)}×) | ${a.splice.toFixed(4)} (${a.ratio.toFixed(2)}×) |`)

  // spline-voice's envelope is silent for the second half of each 2 Hz pulse
  // (its hold value is 0), so each write lands about a quarter of a pulse in,
  // where the voice is loud: 10.1 s plus the knob latency, and, in place,
  // ten hours plus 50 100 frames (50 100 mod 22 050 = 6000, 0.27 of a pulse).
  test('spline patches: a frequency knob moved mid-playout is continuous (anchored); raw, it jumps', async () => {
    const dur = 12_000, at = 10_100
    for (const [slug, name, values] of FREQ_KNOBS) {
      const audio = audioOf(slug)
      const rawName = compileRaw(slug)
      const sim = async (raw: boolean, controls: SimConfig['controls']) => {
        const { k, m } = raw ? await loadFrom(scratch, rawName) : await load(slug)
        return simulate({ deviceFrames: DEVICE_FRAMES, audio, durationMs: dur, variant: 'ahead', controls, kernel: k, manifest: m })
      }
      const base = await sim(false, [])
      // with no knob moving, the raw and the anchored kernel play the same
      expect(firstDiff((await sim(true, [])).out, base.out)).toBe(-1)
      let worstRaw = 0
      for (const value of values) {
        const controls = [{ at, msg: { type: 'param' as const, name, value } }]
        const result: Record<string, ReturnType<typeof spliceRatio>> = {}
        let S = -1
        for (const raw of [true, false]) {
          const moved = await sim(raw, controls)
          S = moved.splices[1]!
          expect(S).toBeGreaterThan((at * moved.rate) / 1000) // τ ≈ 10 s
          // nothing changes before the splice; anchored, the phase is
          // continuous, so the sample at the splice is still the old one
          expect(firstDiff(base.out, moved.out)).toBeGreaterThanOrEqual(raw ? S : S + 1)
          // the patch before the window (past the fade-in) and after it, at
          // the new value
          const steady = Math.max(
            maxStep(base.out.subarray(base.origin + 2 * 2048, S - W)), maxStep(moved.out.subarray(S + W)))
          result[raw ? 'raw' : 'anchor'] = spliceRatio(moved.out, S, steady)
        }
        const r = result.raw!, a = result.anchor!
        knobRow(slug, name, value, `playout, splice at τ = ${((S - base.origin) / base.rate).toFixed(3)} s`, r, a)
        expect(a.ratio).toBeLessThanOrEqual(1)
        worstRaw = Math.max(worstRaw, r.ratio)
      }
      expect(worstRaw).toBeGreaterThan(1.5)
    }
  })

  test('spline patches: a frequency knob written ten hours in is continuous (anchored); raw, it jumps', async () => {
    for (const [slug, name, values] of FREQ_KNOBS) {
      const audio = audioOf(slug)
      let worstRaw = 0
      for (const value of values) {
        const result: Record<string, ReturnType<typeof spliceRatio>> = {}
        for (const raw of [true, false]) {
          const { k, m } = raw ? await loadFrom(scratch, compileRaw(slug)) : await load(slug)
          const N = m.rate // one second either side of the write
          const far = 10 * 3600 * m.rate + 6000 // the write is at far + N
          const out = new Float32Array(2 * N)
          k.seek(far)
          k.process([out.subarray(0, N)], N, audio)
          new ParamWriter(m).write(k, name, value, k.frame)
          k.process([out.subarray(N)], N, audio)
          if (!raw) {
            // the phase is continuous: the sample at the write is the one the
            // kernel plays there unwritten
            const fresh = (await load(slug)).k, ref = new Float32Array(1)
            fresh.seek(far + N)
            fresh.process([ref], 1, audio)
            expect(out[N]).toBe(ref[0]!)
          }
          // the patch before the window and after it, at the new value
          const steady = Math.max(maxStep(out.subarray(0, N - W)), maxStep(out.subarray(N + W)))
          result[raw ? 'raw' : 'anchor'] = spliceRatio(out, N, steady)
        }
        const r = result.raw!, a = result.anchor!
        knobRow(slug, name, value, 'in place, τ = 10 h + 50 100 frames', r, a)
        expect(a.ratio).toBeLessThanOrEqual(1)
        worstRaw = Math.max(worstRaw, r.ratio)
      }
      expect(worstRaw).toBeGreaterThan(1.5)
    }
  })

  afterAll(() => {
    if (knobRows.length === 0) return
    console.log(['', '| patch | write | where | steady-state max step | raw: max step around the splice | anchored: max step around the splice |',
      '|---|---|---|---|---|---|', ...knobRows, ''].join('\n'))
  })

  // A control point is glided (`"discipline": "glide"`, 30 ms): a slider's
  // ~60 writes a second land one per splice, each re-anchoring the ramp at
  // its splice frame, so the output never steps beyond the patch's own
  // largest step. The same burst on the patch compiled raw zippers.
  test('spline-voice: a 60-per-second burst on a glided control point does not step; raw does', async () => {
    const slug = 'spline-voice', dur = 4000
    const glided = await load(slug)
    expect(glided.m.inputs.find((p) => p.name === 'param:c3#v1')?.discipline?.discipline).toBe('glide')
    const raw = await loadFrom(scratch, compileRaw(slug))
    // a seeded flick: 60 writes a second for 2 s, each to anywhere in the
    // knob's range
    let seed = 7
    const rand = () => (seed = (seed * 1103515245 + 12345) % 2 ** 31) / 2 ** 31
    const burst = Array.from({ length: 120 }, (_, i) => ({
      at: 1000 + (i * 1000) / 60,
      msg: { type: 'param' as const, name: 'param:c3', value: 2 * rand() - 1 },
    }))
    const sim = (k: WasmKernel, m: KernelManifest, controls?: typeof burst) => simulate({
      variant: 'ahead', deviceFrames: DEVICE_FRAMES, audio: audioOf(slug),
      durationMs: dur, kernel: k, manifest: m, ...(controls ? { controls } : {}) })
    // The patch's own largest step with the control held anywhere in its
    // range: the output is affine in a control point, so its ends bound it.
    const c3 = kernelParams(raw.m).findIndex((p) => p.name === 'param:c3')
    let normal = 0
    for (const v of [raw.m.inputs.find((p) => p.name === 'param:c3')!.default!, -1, 1]) {
      const r = await loadFrom(scratch, compileRaw(slug))
      r.k.setParam(c3, v)
      normal = Math.max(normal, maxStep((await sim(r.k, r.m)).out))
    }
    const g = await sim(glided.k, glided.m, burst)
    const r = await sim(raw.k, raw.m, burst)
    expect(g.splices.length).toBeGreaterThan(60) // the writes did land, splice by splice
    console.log(`  spline-voice c3 burst, 60 writes/s: largest step glided ${maxStep(g.out).toExponential(3)}, raw ${maxStep(r.out).toExponential(3)}, steady ${normal.toExponential(3)}`)
    expect(maxStep(g.out)).toBeLessThanOrEqual(normal)
    expect(maxStep(r.out)).toBeGreaterThan(normal)
    // (the envelope's closed gate is silence, so zero-filled quanta say
    // nothing here: '—')
    row(slug, 'c3 burst, 60 writes/s for 2 s, raw', 'render-ahead', '—', '—', (maxStep(r.out) / normal).toFixed(2))
    row(slug, 'c3 burst, 60 writes/s for 2 s, glide 30 ms', 'render-ahead', '—', '—', (maxStep(g.out) / normal).toFixed(2))
  })

  // A tap is an observation channel: the cutoff tap of spectral-filter-fm
  // (hundreds of Hz as a number) must never reach a speaker. The patch is
  // mono audio, so both host channels play channel 0.
  test('spectral-filter-fm: no tap channel reaches a host channel', async () => {
    const slug = 'spectral-filter-fm'
    const { k } = await load(slug)
    expect(k.outputChannelCount).toBe(2)
    expect(audioOf(slug)).toEqual([0])
    const raw = k.render(4096)
    let tapPeak = 0
    for (let s = 0; s < 4096; s++) tapPeak = Math.max(tapPeak, Math.abs(raw[2 * s + 1]!))
    expect(tapPeak).toBeGreaterThan(100) // the tap is the cutoff in Hz
    for (const variant of ['direct', 'ahead'] as const) {
      const r = await run(slug, { variant, durationMs: 1500 })
      expect(r.outs.length).toBe(2)
      expect(firstDiff(r.outs[1]!, r.outs[0]!)).toBe(-1)
      let peak = 0
      for (const x of r.outs[1]!) peak = Math.max(peak, Math.abs(x))
      expect(peak).toBeGreaterThan(0)
      expect(peak).toBeLessThan(1)
    }
  })

  // The safe default: a multichannel kernel without its audio list (another
  // consumer, a stale index.json) is refused rather than playing its taps.
  test('a multichannel kernel without its audio channels is refused', async () => {
    const ra = new RenderAhead(44100, () => {}, () => 0)
    const tap = await load('spectral-filter-fm')
    const t1 = ra.beginLoad()
    expect(() => ra.adopt(t1, tap.k, tap.m)).toThrow(/audio channels/)
    expect(() => ra.adopt(t1, tap.k, tap.m, [2])).toThrow(RangeError)
    expect(() => ra.adopt(t1, tap.k, tap.m, [0])).not.toThrow()
    const mono = await load('pure-sine-440')
    expect(mono.k.outputChannelCount).toBe(1)
    const t2 = ra.beginLoad()
    expect(() => ra.adopt(t2, mono.k, mono.m)).not.toThrow()
  })

  test('spectral-filter-fm: a knob drag whose splices land late crossfades', async () => {
    const slug = 'spectral-filter-fm', dur = 3000
    const drag = Array.from({ length: 40 }, (_, i) => ({
      at: 1000 + i * 16,
      msg: { type: 'param' as const, name: 'param:f0.value', value: 110 * 2 ** (i / 40) },
    }))
    const clean = await run(slug, { variant: 'direct', durationMs: dur })
    const d = await run(slug, { variant: 'direct', durationMs: dur, controls: drag })
    // chunks take longer to arrive than the margin: every splice is late
    const a = await run(slug, { variant: 'ahead', durationMs: dur, controls: drag, chunkLatencyMs: 40 })
    expect(a.processor!.lateSplices).toBeGreaterThan(0)
    expect(zeroQuanta(a.out).quanta).toBe(0)
    const bound = 1.25 * Math.max(maxStep(clean.out), maxStep(d.out))
    expect(maxStep(a.out)).toBeLessThanOrEqual(bound)
  })

  test('spectral-filter-fm: a knob dragged through the whole stall schedule', async () => {
    // The trade-off `controlBudget` makes: a drag on a heavy patch renders
    // less far ahead, so a long stall during it can still underrun
    // (concealed). Older epochs' frames past the newest cover the rest.
    const slug = 'spectral-filter-fm'
    const drag = Array.from({ length: Math.floor((STALL_MS - 1000) / 16) }, (_, i) => ({
      at: 500 + i * 16,
      msg: { type: 'param' as const, name: 'param:center.value', value: 900 + 600 * Math.sin(i / 30) },
    }))
    const clean = await run(slug, { variant: 'direct', durationMs: STALL_MS, controls: drag })
    const normal = maxStep(clean.out)
    const d = await run(slug, { variant: 'direct', durationMs: STALL_MS, controls: drag, stalls })
    const a = await run(slug, { variant: 'ahead', durationMs: STALL_MS, controls: drag, stalls })
    const dz = zeroQuanta(d.out), az = zeroQuanta(a.out)
    expect(az.quanta).toBeLessThan(dz.quanta)
    expect(a.processor!.dips).toBeGreaterThan(0) // it did play older epochs
    expect(maxStep(a.out)).toBeLessThanOrEqual(normal * 1.25)
    const work = (a.rendered / (a.out.length - a.origin)).toFixed(1)
    row(slug, 'seeded stalls + a 60 Hz knob drag throughout', 'direct', dz.quanta, dz.events, (maxStep(d.out) / normal).toFixed(2))
    row(slug, `seeded stalls + a 60 Hz knob drag throughout (renders ${work}× real time)`, 'render-ahead', az.quanta, az.events, (maxStep(a.out) / normal).toFixed(2))
  })

  test('patch swap: the old patch fades out, the new one fades in, no gap', async () => {
    const dur = 3000
    const swap = async (variant: 'direct' | 'ahead') => {
      const next = await load('spectral-filter-fm')
      return run('tz-flanger', {
        variant, durationMs: dur,
        controls: [{ at: 1500, msg: { type: 'load', kernel: next.k, manifest: next.m, instantiateQuanta: 4, audio: audioOf('spectral-filter-fm') } }],
      })
    }
    const normal = Math.max(
      maxStep((await run('tz-flanger', { variant: 'direct', durationMs: dur })).out),
      maxStep((await run('spectral-filter-fm', { variant: 'direct', durationMs: dur })).out))
    const d = await swap('direct'), a = await swap('ahead')
    expect(zeroQuanta(a.out).quanta).toBe(0)
    expect(maxStep(a.out)).toBeLessThanOrEqual(normal)
    const dz = zeroQuanta(d.out), az = zeroQuanta(a.out)
    row('tz-flanger → spectral-filter-fm', 'patch swap', 'direct', dz.quanta, dz.events, (maxStep(d.out) / normal).toFixed(2))
    row('tz-flanger → spectral-filter-fm', 'patch swap', 'render-ahead', az.quanta, az.events, (maxStep(a.out) / normal).toFixed(2))
  })

  test('per-chunk render cost of every shipped patch', async () => {
    const entries = JSON.parse(readFileSync(join(distDir, 'index.json'), 'utf-8')) as { slug: string }[]
    const chunk = RENDER_AHEAD_DEFAULTS.chunkFrames
    // A display curve is 512 kernel frames at chosen τ (`worker/curve.ts`).
    const lines = [`| patch | µs / ${chunk}-frame chunk | % of real time | refill ${RENDER_AHEAD_DEFAULTS.lookaheadMs} ms | µs / 512-point curve |`, '|---|---|---|---|---|']
    for (const { slug } of entries) {
      const { k, m } = await load(slug)
      const out = Array.from({ length: k.outputChannelCount }, () => new Float32Array(chunk))
      for (let i = 0; i < 50; i++) k.process(out, chunk)
      const reps = 400
      const t0 = performance.now()
      for (let i = 0; i < reps; i++) k.process(out, chunk)
      const ms = (performance.now() - t0) / reps
      const share = ms / ((chunk / m.rate) * 1000)
      const c0 = performance.now()
      for (let i = 0; i < 20; i++) cycleCurve(k, m.rate, 1000, 0, 220, 512)
      const curveUs = ((performance.now() - c0) / 20) * 1000
      lines.push(`| ${slug} | ${(ms * 1000).toFixed(0)} | ${(share * 100).toFixed(2)} | ${(share * RENDER_AHEAD_DEFAULTS.lookaheadMs).toFixed(1)} ms | ${curveUs.toFixed(0)} |`)
    }
    console.log(`\n${lines.join('\n')}\n`)
  })

  afterAll(() => {
    if (rows.length === 0) return
    console.log([
      '',
      `| patch | case | player | zero-filled quanta | underrun events | max step / normal |`,
      '|---|---|---|---|---|---|',
      ...rows,
      '',
    ].join('\n'))
  })
})
