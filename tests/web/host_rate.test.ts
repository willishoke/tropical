/**
 * host_rate.test.ts — the player plays a kernel at its own pitch and tempo
 * on hardware of any rate.
 *
 * A kernel frame is an AudioContext frame (there is no resampling in the
 * player), so the context must run at the rate the kernel was compiled for.
 * The host opens it there (`startHost`'s `sampleRate`, from the patch index's
 * `rate`) and the browser resamples the context's output to the device.
 *
 *  1. `startHost` on simulated 48 kHz hardware (a stand-in `AudioContext`):
 *     asked for the kernels' 44.1 kHz it opens the context at 44.1 kHz and
 *     the renderer and worklet run at it; with no rate the context runs at
 *     48 kHz and a 44.1 kHz kernel is refused at `loadPatch`, never played
 *     sharp; a browser that ignores the rate is refused.
 *  2. Measured in virtual time (`playout_sim.ts`): spline-voice's wave tap
 *     plays 220 Hz and its envelope pulses at 2 Hz in context time when the
 *     context runs at the kernel's rate, and 8.8% sharp and fast when a
 *     44.1 kHz kernel plays at a 48 kHz context (the player before this
 *     change, which opened the context at the device's rate). Render-ahead
 *     refuses that pairing; a kernel compiled for 48 kHz (`--rate 48000`)
 *     plays 220 Hz at a 48 kHz context.
 *  3. Every patch in the shipped index carries its kernel's rate.
 *
 * Needs web/dist/patches (`bun web/build_patches.ts`) and diffcli.
 */
import { describe, test, expect, afterAll, beforeEach, setDefaultTimeout } from 'bun:test'
import { spawnSync } from 'bun'
import { readFileSync, existsSync, mkdtempSync, rmSync } from 'fs'
import { join, resolve, dirname } from 'path'
import { tmpdir } from 'os'
import { fileURLToPath } from 'url'
import { WasmKernel, type KernelManifest } from '../../web/runtime/index'
import { simulate } from './playout_sim'

setDefaultTimeout(120_000)

const __dirname = dirname(fileURLToPath(import.meta.url))
const repoRoot = resolve(__dirname, '../..')
const distDir = resolve(repoRoot, 'web/dist/patches')
const diffcli = process.env.TROPICAL_DIFFCLI
  ? resolve(process.env.TROPICAL_DIFFCLI)
  : resolve(repoRoot, 'lean/.lake/build/bin/diffcli')
const scratch = mkdtempSync(join(tmpdir(), 'host-rate-'))
afterAll(() => rmSync(scratch, { recursive: true, force: true }))

// ── a stand-in browser: AudioContext on hardware of a given rate ──────────

type Posted = { type: string; [k: string]: unknown }
class FakeAudioContext {
  static hardwareRate = 48000
  /** Whether the browser honours `sampleRate` (every current one does). */
  static honoursRate = true
  static last: FakeAudioContext | null = null
  readonly sampleRate: number
  readonly options: AudioContextOptions | undefined
  state = 'running'
  baseLatency = 0.005
  outputLatency = 0.01
  destination = {}
  closed = false
  audioWorklet = { addModule: async (_url: string) => {} }
  constructor(options?: AudioContextOptions) {
    this.options = options
    this.sampleRate = (FakeAudioContext.honoursRate ? options?.sampleRate : undefined) ?? FakeAudioContext.hardwareRate
    FakeAudioContext.last = this
  }
  async resume() {}
  async close() { this.closed = true }
}
class FakeWorkletNode {
  static last: FakeWorkletNode | null = null
  posted: Posted[] = []
  port = { postMessage: (m: Posted) => { this.posted.push(m) }, onmessage: null as unknown }
  constructor() { FakeWorkletNode.last = this }
  connect() {}
  disconnect() {}
}
class FakeWorker {
  static last: FakeWorker | null = null
  posted: Posted[] = []
  onmessage: unknown = null
  onerror: unknown = null
  constructor() { FakeWorker.last = this }
  postMessage(m: Posted) { this.posted.push(m) }
  terminate() {}
}
const g = globalThis as Record<string, unknown>
const saved = { AudioContext: g.AudioContext, AudioWorkletNode: g.AudioWorkletNode, Worker: g.Worker }
g.AudioContext = FakeAudioContext
g.AudioWorkletNode = FakeWorkletNode
g.Worker = FakeWorker
afterAll(() => Object.assign(g, saved))
const { startHost } = await import('../../web/host/context')

const urls = { workletUrl: 'worklet.js', rendererUrl: 'renderer.js' }
const shipped = existsSync(join(distDir, 'index.json'))

function manifestOf(slug: string): KernelManifest {
  return JSON.parse(readFileSync(join(distDir, `${slug}.manifest.json`), 'utf-8')) as KernelManifest
}

describe('startHost on 48 kHz hardware', () => {
  beforeEach(() => { FakeAudioContext.hardwareRate = 48000; FakeAudioContext.honoursRate = true })

  ;(shipped ? test : test.skip)('opens the context at the kernels\' rate; the renderer and worklet run at it', async () => {
    const m = manifestOf('spline-voice')
    expect(m.rate).toBe(44100)
    const host = await startHost({ ...urls, sampleRate: m.rate })
    const ctx = FakeAudioContext.last!
    expect(ctx.options?.sampleRate).toBe(44100)
    expect(host.rate).toBe(44100)
    expect(host.context.sampleRate).toBe(44100)
    const init = FakeWorker.last!.posted.find((p) => p.type === 'init')!
    expect(init.rate).toBe(44100) // the renderer's frames are the kernel's
    host.loadPatch(new ArrayBuffer(8), m, [0])
    expect(FakeWorker.last!.posted.some((p) => p.type === 'load')).toBe(true)
  })

  ;(shipped ? test : test.skip)('with no rate the context runs at the device\'s, and a 44.1 kHz kernel is refused, never played sharp', async () => {
    const host = await startHost({ ...urls })
    expect(FakeAudioContext.last!.options?.sampleRate).toBeUndefined()
    expect(host.rate).toBe(48000)
    expect(() => host.loadPatch(new ArrayBuffer(8), manifestOf('spline-voice'), [0]))
      .toThrow(/compiled for 44100 Hz and the AudioContext runs at 48000 Hz/)
    expect(FakeWorker.last!.posted.some((p) => p.type === 'load')).toBe(false)
  })

  test('a browser that does not honour the rate is refused (and its context closed)', async () => {
    FakeAudioContext.honoursRate = false
    await expect(startHost({ ...urls, sampleRate: 44100 })).rejects.toThrow(/asked for an AudioContext at 44100 Hz and got 48000 Hz/)
    expect(FakeAudioContext.last!.closed).toBe(true)
    await expect(startHost({ ...urls, sampleRate: -1 })).rejects.toThrow(RangeError)
  })
})

// ── the pitch and tempo heard ──────────────────────────────────────────────

/** Upward crossings of `level` per second of context time, from the first
 *  crossing to the last (interpolated between samples). */
function crossingHz(x: Float32Array, rate: number, level = 0): number {
  const ups: number[] = []
  for (let i = 1; i < x.length; i++) {
    const a = x[i - 1]! - level, b = x[i]! - level
    if (a < 0 && b >= 0) ups.push(i - 1 + a / (a - b))
  }
  return ((ups.length - 1) * rate) / (ups[ups.length - 1]! - ups[0]!)
}

function compileAt(slug: string, rate: number): { wasm: Uint8Array; m: KernelManifest } {
  const src = join(repoRoot, 'web/patches', `${slug}.json`), out = join(scratch, `${slug}-${rate}.wasm`)
  const w = spawnSync([diffcli, 'compile-wasm', src, `--out=${out}`, '--frames', '128', '--rate', String(rate)], { cwd: repoRoot })
  if (w.exitCode !== 0) throw new Error(`compile-wasm failed: ${w.stderr.toString()}`)
  const k = spawnSync([diffcli, 'compile-kernel', src, '--frames', '128', '--rate', String(rate)], { cwd: repoRoot })
  if (k.exitCode !== 0) throw new Error(`compile-kernel failed: ${k.stderr.toString()}`)
  return { wasm: new Uint8Array(readFileSync(out)), m: JSON.parse(k.stdout.toString()) as KernelManifest }
}

;(shipped ? describe : describe.skip)('pitch and tempo at the context rate (virtual time)', () => {
  const PITCH = 220, PULSE = 2
  /** spline-voice's wave tap (channel 1) and envelope tap (channel 2), as
   *  the device plays them at context rate `contextRate`: Hz in context
   *  time, which the browser's resampler keeps as time on the device. The
   *  taps are played as if they were sound so the measure sees one clock
   *  each; the wave has one upward zero crossing per cycle, and the envelope
   *  rises through 0.5 once per pulse. */
  async function heard(wasm: Uint8Array, m: KernelManifest, contextRate: number, variant: 'direct' | 'ahead') {
    const hz: number[] = []
    for (const [channel, level] of [[1, 0], [2, 0.5]] as const) {
      const k = await WasmKernel.instantiate(wasm, m)
      const r = simulate({ kernel: k, manifest: m, contextRate, variant, audio: [channel], durationMs: 4000 })
      expect(r.rate).toBe(contextRate)
      hz.push(crossingHz(r.out.subarray(r.origin + contextRate), contextRate, level))
    }
    return { pitch: hz[0]!, pulse: hz[1]! }
  }
  const shippedVoice = () => ({
    wasm: new Uint8Array(readFileSync(join(distDir, 'spline-voice.wasm'))), m: manifestOf('spline-voice'),
  })

  test('a 44.1 kHz kernel at the 44.1 kHz context the host opens plays 220 Hz and 2 Hz; at a 48 kHz context it played 8.8% sharp', async () => {
    const { wasm, m } = shippedVoice()
    const before = await heard(wasm, m, 48000, 'direct') // the context at the device's rate
    const after = await heard(wasm, m, m.rate, 'ahead')  // the context at the kernel's rate
    console.log(`  spline-voice on 48 kHz hardware: before ${before.pitch.toFixed(3)} Hz pitch, ${before.pulse.toFixed(4)} Hz pulse; ` +
      `after ${after.pitch.toFixed(3)} Hz, ${after.pulse.toFixed(4)} Hz`)
    expect(Math.abs(before.pitch / PITCH - 48000 / 44100)).toBeLessThan(1e-4)
    expect(Math.abs(before.pulse / PULSE - 48000 / 44100)).toBeLessThan(1e-3)
    expect(Math.abs(after.pitch - PITCH)).toBeLessThan(0.01)
    expect(Math.abs(after.pulse - PULSE)).toBeLessThan(0.001)
    // render-ahead refuses to play a kernel at another rate
    const k = await WasmKernel.instantiate(wasm, m)
    expect(() => simulate({ kernel: k, manifest: m, contextRate: 48000, variant: 'ahead', audio: [0], durationMs: 100 }))
      .toThrow(/compiled for 44100 Hz and the player runs at 48000 Hz/)
  })

  test('a kernel compiled for 48 kHz plays 220 Hz and 2 Hz at a 48 kHz context', async () => {
    const { wasm, m } = compileAt('spline-voice', 48000)
    expect(m.rate).toBe(48000)
    const r = await heard(wasm, m, 48000, 'ahead')
    expect(Math.abs(r.pitch - PITCH)).toBeLessThan(0.01)
    expect(Math.abs(r.pulse - PULSE)).toBeLessThan(0.001)
  })
})

;(shipped ? test : test.skip)('every shipped patch\'s index entry carries its kernel\'s rate', () => {
  const index = JSON.parse(readFileSync(join(distDir, 'index.json'), 'utf-8')) as { slug: string; rate: number }[]
  expect(index.length).toBeGreaterThan(0)
  for (const e of index) expect(e.rate).toBe(manifestOf(e.slug).rate)
})
