/**
 * context.ts — AudioContext + render-ahead bootstrap for the browser player.
 *
 *   - Create/resume AudioContext (must be triggered by a user gesture), with a
 *     `playback` latency hint: a player trades a little output latency for a
 *     device buffer that rides out scheduling jitter, and at the kernels'
 *     rate (`sampleRate`): a kernel frame is a context frame, so the context
 *     must run at the rate the kernel was compiled for, and the browser
 *     resamples the context's output to the device's rate. Pitch and tempo
 *     are then exact on any hardware. A browser that ignores the rate gives
 *     a context at the device's rate; the host still plays (`rate` says what
 *     it got), at `rate / kernel rate` of the kernel's pitch and tempo.
 *   - Load the worklet bundle and register 'tropical-processor'
 *   - Start the render-ahead Worker and hand it and the worklet the two ends
 *     of a MessageChannel, so chunks and playhead reports bypass this thread
 *   - Provide a high-level API to load a precompiled patch (.wasm + manifest)
 *     and trigger fade in/out.
 *
 * No SharedArrayBuffer: the demo is a player of precompiled patches, so it
 * needs no COOP/COEP and deploys as plain static files. Knob writes and chunks
 * are messages; the renderer applies each write under its discipline.
 */
import {
  kernelOutputChannelCount, FADE_FRAMES, type KernelManifest,
} from '../runtime/index.js'
import { RENDER_AHEAD_DEFAULTS, type RenderAheadOptions } from '../worker/render_ahead.js'
import type { CycleDisplay, Curve } from '../worker/curve.js'

export type TropicalHost = {
  context: AudioContext
  node: AudioWorkletNode
  worker: Worker
  /** Load a precompiled patch; it is spliced in after the current one fades
   *  out. `audio` names the kernel channels that are sound, in host order;
   *  the others are observation channels (taps) and never reach the device.
   *  A kernel with more than one channel must name them (refused otherwise);
   *  a one-channel kernel needs no list. */
  loadPatch(wasm: ArrayBuffer, manifest: KernelManifest, audio?: number[]): void
  /** The rate the context runs at. A kernel compiled for another rate
   *  plays at `rate / manifest.rate` of its pitch and tempo (nothing in the
   *  player resamples); `pitchRatio` gives that factor. */
  readonly rate: number
  /** The rate the host asked the browser for (`sampleRate`), if any. It
   *  differs from `rate` when the browser ignored it. */
  readonly requestedRate: number | undefined
  /** How far off its own pitch and tempo a kernel compiled for
   *  `kernelRate` plays here: `rate / kernelRate`, 1 when they match. */
  pitchRatio(kernelRate: number): number
  fadeIn(): void
  /** Resolves once the fade-out has reached the speakers. */
  fadeOut(): Promise<void>
  /** Write a live param (a `param:` slot name) under its discipline. */
  setParam(name: string, value: number): void
  /** Ask the renderer for one cycle of each listed channel at `points`
   *  points (`worker/curve.ts`), or stop with `[]`; curves arrive at
   *  `onCurve`, only those of the newest list (each list is a generation, and
   *  a curve still in flight from an older one is dropped). */
  setDisplay(displays: CycleDisplay[], points?: number): void
  onCurve: ((curve: Curve) => void) | null
  dispose(): Promise<void>
}

export type BootstrapOptions = {
  /** URL to the compiled worklet bundle (ESM). */
  workletUrl: string
  /** URL to the compiled render-ahead Worker bundle (ESM). */
  rendererUrl: string
  /** Host output width. Mono kernels upmix; wider kernels map independently. */
  outputChannels?: number
  /** The rate to open the AudioContext at: the rate the patches' kernels
   *  are compiled for (their manifest's `rate`). The browser resamples the
   *  context's output to the device, so a kernel plays at its own pitch on
   *  any hardware. Omitted, or ignored by the browser, the context runs at
   *  the device's rate and a kernel of another rate plays off pitch by the
   *  ratio. (Named `sampleRate` after the `AudioContextOptions` field it is
   *  passed to; the kernel manifest's field is `rate`.) */
  sampleRate?: number
  /** The AudioContext latency hint; `playback` unless overridden. */
  latencyHint?: AudioContextLatencyCategory | number
  /** Render-ahead tuning (`worker/render_ahead.ts`). */
  renderAhead?: Partial<RenderAheadOptions>
  /** Underrun concealment tuning (`worklet/processor.ts`). */
  concealment?: { reserveFrames?: number; resumeFrames?: number; reportQuanta?: number; capacityFrames?: number }
}

export async function startHost(opts: BootstrapOptions): Promise<TropicalHost> {
  const outputChannels = opts.outputChannels ?? 2
  if (!Number.isSafeInteger(outputChannels) || outputChannels < 1)
    throw new RangeError('outputChannels must be a positive integer')
  if (opts.sampleRate !== undefined && !(Number.isFinite(opts.sampleRate) && opts.sampleRate > 0))
    throw new RangeError('sampleRate must be a positive rate')
  const ctx = new AudioContext({
    latencyHint: opts.latencyHint ?? 'playback',
    ...(opts.sampleRate !== undefined ? { sampleRate: opts.sampleRate } : {}),
  })
  // A browser that ignores the rate gives the device's; the host plays on
  // (off pitch by the ratio, which `pitchRatio` reports) rather than not at
  // all.
  if (ctx.state === 'suspended') await ctx.resume()

  await ctx.audioWorklet.addModule(opts.workletUrl)

  const node = new AudioWorkletNode(ctx, 'tropical-processor', {
    numberOfInputs: 0,
    numberOfOutputs: 1,
    outputChannelCount: [outputChannels],
  })

  const log = (e: MessageEvent, from: string) => {
    const d = e.data
    if (d?.type === 'error') console.error(`[tropical-${from}]`, d.error)
    else if (d?.type === 'diag') console.log(`[tropical-${from}]`, d.text, d.data ?? '')
  }
  node.port.onmessage = (e) => log(e, 'worklet')

  const worker = new Worker(opts.rendererUrl, { type: 'module' })
  worker.onmessage = (e) => {
    if (e.data?.type === 'curve') {
      if ((e.data as Curve).generation === displayGeneration) host.onCurve?.(e.data as Curve)
    }
    else log(e, 'renderer')
  }
  worker.onerror = (e) => console.error('[tropical-renderer]', e.message)
  // The audio thread runs a device buffer of quanta back to back, so the
  // margin must cover one buffer or every splice lands late (and crossfades).
  const ahead = {
    ...RENDER_AHEAD_DEFAULTS,
    marginMs: Math.max(RENDER_AHEAD_DEFAULTS.marginMs, Math.ceil((ctx.baseLatency ?? 0) * 1000) + 5),
    ...opts.renderAhead,
  }
  const channel = new MessageChannel()
  worker.postMessage(
    { type: 'init', rate: ctx.sampleRate, port: channel.port1, options: ahead },
    [channel.port1])
  // The ring must hold the lookahead and the margin; twice that, to spare.
  const capacityFrames = Math.max(1 << 15,
    2 * Math.ceil(((ahead.lookaheadMs + ahead.marginMs) * ctx.sampleRate) / 1000) + ahead.chunkFrames)
  node.port.postMessage({
    type: 'init', port: channel.port2, channels: outputChannels,
    options: { capacityFrames, ...opts.concealment },
  }, [channel.port2])

  node.connect(ctx.destination)

  // A fade-out lands at the next splice, takes the fade, then crosses the
  // device's own latency.
  const fadeOutMs = () =>
    ahead.marginMs + (FADE_FRAMES / ctx.sampleRate) * 1000
    + ((ctx.baseLatency ?? 0) + (ctx.outputLatency ?? 0)) * 1000 + 20

  let displayGeneration = 0
  const host: TropicalHost = {
    onCurve: null,
    context: ctx,
    node,
    worker,
    rate: ctx.sampleRate,
    requestedRate: opts.sampleRate,
    pitchRatio: (kernelRate) => ctx.sampleRate / kernelRate,
    loadPatch(wasm, manifest, audio) {
      // A kernel of another rate plays at `pitchRatio` of its pitch; the
      // page says so.
      const channels = kernelOutputChannelCount(manifest)
      if (audio === undefined && channels > 1)
        throw new RangeError(
          `a ${channels}-channel patch needs its audio channels named; its other channels are taps`)
      const required = audio?.length ?? 1
      if (required > 1 && required > outputChannels)
        throw new RangeError(
          `patch requires ${required} output channels; host has ${outputChannels}`)
      worker.postMessage({ type: 'load', wasm, manifest, audio })
    },
    fadeIn() { worker.postMessage({ type: 'fadeIn' }) },
    fadeOut() {
      worker.postMessage({ type: 'fadeOut' })
      return new Promise((resolve) => setTimeout(resolve, fadeOutMs()))
    },
    setParam(name, value) { worker.postMessage({ type: 'param', name, value }) },
    setDisplay(displays, points = 512) {
      worker.postMessage({ type: 'display', displays, points, generation: ++displayGeneration })
    },
    async dispose() {
      // Whatever is still queued, fade it locally rather than cut it.
      node.port.postMessage({ type: 'mute' })
      await new Promise((resolve) => setTimeout(resolve, 20))
      worker.terminate()
      node.disconnect()
      await ctx.close()
    },
  }
  return host
}
