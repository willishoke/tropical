/**
 * app.ts — the demo page: the patch list, play/stop, the curves with their
 * drag handles, and the knobs.
 *
 * Every knob value has one write path, `KnobBank.set` (`controls.ts`): a
 * slider and a dragged handle both call it, and it posts the write to the
 * renderer, which applies it at the next splice under the param's
 * discipline. The curves are the kernel's own output, evaluated in the
 * renderer (`worker/curve.ts`); the page only draws them, and draws each
 * handle at its knob's value.
 */

import { startHost, type TropicalHost } from '../host/context.js'
import type { CycleDisplay, Curve } from '../worker/curve.js'
import {
  kernelFrames, kernelOutputChannelCount, kernelParams, controlPort, type KernelManifest,
} from '../runtime/index.js'
import {
  KnobBank, HandleDrag, controlHandles, pickHandle, plotX, plotY, type Knob, type Handle, type Plot,
} from './controls.js'

type ManifestEntry = {
  slug: string
  title: string
  /** A sentence or two in plain language. */
  description: string
  /** How it is built, shown collapsed. */
  details?: string
  /** Featured patches lead the page; the rest are under "More". */
  featured?: boolean
  knobs?: Knob[]
  /** The kernel channels that are sound, in host order; the rest are taps. */
  audio: number[]
  /** Curves to draw: one cycle of an output channel each (`worker/curve.ts`). */
  displays?: CycleDisplay[]
  /** The rate the kernel is compiled for; the AudioContext runs at it. */
  rate: number
  /** The wasm module's size in bytes. */
  wasmBytes?: number
  wasmPath: string
  manifestPath: string
}

const $ = <T extends HTMLElement>(id: string): T => {
  const el = document.getElementById(id)
  if (!el) throw new Error(`#${id} not found`)
  return el as T
}

const patchList = $('patch-list')
const patchOther = $<HTMLSelectElement>('patch-other')
const patchTitle = $('patch-title')
const patchDesc = $('patch-desc')
const patchNumbers = $('patch-numbers')
const playBtn = $<HTMLButtonElement>('play-btn')
const curvesEl = $('curves')
const knobsEl = $('knobs')
const allParams = $<HTMLDetailsElement>('all-params')
const allParamsSummary = $('all-params-summary')
const pointKnobsEl = $('point-knobs')
const how = $<HTMLDetailsElement>('how')
const patchDetails = $('patch-details')
const statusEl = $('status')
const infoEl = $('info')
const errorEl = $('error')

let host: TropicalHost | null = null
let patches: ManifestEntry[] = []
let current: ManifestEntry | undefined
/** The patch the running host plays, once its load is posted. */
let playingSlug: string | null = null

function setStatus(s: string): void { statusEl.textContent = s }
function setInfo(s: string): void { infoEl.textContent = s }
function setError(s: string): void { errorEl.textContent = s }

// ── knob values ──────────────────────────────────────────────────────────
// One bank per patch, seeded from the kernel's param defaults and kept
// across stop/start and patch switches.
type PatchState = { bank: KnobBank; kernel: KernelManifest }
const states = new Map<string, Promise<PatchState>>()
function patchState(p: ManifestEntry): Promise<PatchState> {
  let s = states.get(p.slug)
  if (!s) {
    s = fetch(`./${p.manifestPath}`)
      .then((r) => {
        if (!r.ok) throw new Error(`${p.manifestPath}: HTTP ${r.status}`)
        return r.json() as Promise<KernelManifest>
      })
      .then((kernel) => ({
        kernel,
        // A glided param has no input of its own: its default is its target
        // companion's (`controlPort`).
        bank: new KnobBank(p.knobs ?? [], (param) => controlPort(kernel, `param:${param}`)?.default, null),
      }))
    s.catch(() => states.delete(p.slug))
    states.set(p.slug, s)
  }
  return s
}
/** The bank of the patch on screen, once fetched, and how its rows stop
 *  following it. */
let bank: KnobBank | null = null
let unlisten: (() => void) | null = null

// A slider runs 0..SLIDER_STEPS; a log knob maps it geometrically.
const SLIDER_STEPS = 1000
const toSlider = (k: Knob, v: number): number => {
  const t = k.log ? Math.log(v / k.min) / Math.log(k.max / k.min) : (v - k.min) / (k.max - k.min)
  return Math.round(Math.min(1, Math.max(0, t)) * SLIDER_STEPS)
}
const fromSlider = (k: Knob, s: number): number => {
  const t = s / SLIDER_STEPS
  return k.log ? k.min * Math.pow(k.max / k.min, t) : k.min + t * (k.max - k.min)
}
const fmtValue = (v: number, unit?: string): string => {
  const a = Math.abs(v)
  const s = a >= 100 ? v.toFixed(0) : a >= 10 ? v.toFixed(1) : a >= 1 ? v.toFixed(2) : v.toFixed(3)
  return unit ? `${s} ${unit}` : s
}

/** The params a display drags (its control points), which get their
 *  sliders under "Control points as sliders" rather than up front. */
const pointParams = (p: ManifestEntry): Set<string> =>
  new Set((p.displays ?? []).flatMap((d) => d.controls?.params ?? []))

/** Build the slider rows for `p` from `b`: the control points collapsed,
 *  every other knob up front. Each row follows the bank, so a drag moves
 *  its slider too. */
function renderKnobs(p: ManifestEntry, b: KnobBank): void {
  knobsEl.innerHTML = ''
  pointKnobsEl.innerHTML = ''
  const points = pointParams(p)
  const rows = new Map<string, { slider: HTMLInputElement; readout: HTMLOutputElement; knob: Knob }>()
  for (const k of p.knobs ?? []) {
    const row = document.createElement('label')
    row.className = 'knob'
    const label = document.createElement('span')
    label.textContent = k.label
    const slider = document.createElement('input')
    slider.type = 'range'
    slider.min = '0'
    slider.max = String(SLIDER_STEPS)
    slider.value = String(toSlider(k, b.get(k.param)))
    const readout = document.createElement('output')
    readout.textContent = fmtValue(b.get(k.param), k.unit)
    slider.addEventListener('input', () => { b.set(k.param, fromSlider(k, Number(slider.value)), slider) })
    row.append(label, slider, readout)
    ;(points.has(k.param) ? pointKnobsEl : knobsEl).appendChild(row)
    rows.set(k.param, { slider, readout, knob: k })
  }
  allParams.hidden = points.size === 0
  allParamsSummary.textContent = `Control points as sliders (${points.size})`
  unlisten?.()
  unlisten = b.onChange((param, v, source) => {
    const r = rows.get(param)
    if (r) {
      if (source !== r.slider) r.slider.value = String(toSlider(r.knob, v))
      r.readout.textContent = fmtValue(v, r.knob.unit)
    }
    requestDraw()
  })
}

// ── the curves and their handles ────────────────────────────────────────
// Every curve point is the kernel's own output at a chosen τ, evaluated in
// the renderer (`WasmKernel.renderAt`); the page only draws it. A handle is
// drawn at its knob's value (`controls.ts` says where on the cycle it sits).
const CURVE_POINTS = 512
type View = {
  display: CycleDisplay
  canvas: HTMLCanvasElement
  hint: HTMLElement
  caption: HTMLElement
  data: Float64Array | null
  base: Float64Array | null
  freq: number
  /** The plot's half-height in output units: at least the display's
   *  `range`, grown to the curve's peak, falling back slowly; held while a
   *  handle is dragged, so the pointer maps to values on one scale. */
  scale: number
  /** The plot as last drawn, which a drag reads. */
  plot: Plot | null
  /** The handle being dragged, by which pointer, and whether a write is
   *  queued for the next animation frame. */
  drag: { d: HandleDrag; pointerId: number; queued: boolean } | null
  hover: Handle | null
}
let views: View[] = []

const css = (name: string): string => getComputedStyle(document.documentElement).getPropertyValue(name).trim()

function hintFor(d: CycleDisplay): string {
  const c = d.controls
  if (!c) return ''
  if (c.modulated) return 'drag a dot to move a control point'
  if (c.basis === 'b-spline') return 'drag a dot: the curve is pulled toward each control point'
  return 'drag a dot: the curve passes through each control point'
}

function buildViews(p: ManifestEntry | undefined): void {
  // A drag in progress on the old patch writes nothing more.
  for (const v of views) v.drag?.d.cancel()
  curvesEl.innerHTML = ''
  views = (p?.displays ?? []).map((display) => {
    const fig = document.createElement('figure')
    fig.className = 'curve'
    const head = document.createElement('div')
    head.className = 'curve-head'
    const title = document.createElement('strong')
    title.textContent = display.label ?? `channel ${display.channel}`
    const hint = document.createElement('span')
    hint.textContent = hintFor(display)
    head.append(title, hint)
    const canvas = document.createElement('canvas')
    canvas.setAttribute('role', 'img')
    canvas.setAttribute('aria-label', `${title.textContent}: one cycle, drawn from the kernel` +
      (display.controls ? '. Its control points are also sliders, under "Control points as sliders".' : ''))
    const caption = document.createElement('figcaption')
    fig.append(head, canvas, caption)
    curvesEl.appendChild(fig)
    const v: View = {
      display, canvas, hint, caption, data: null, base: null, freq: 0,
      scale: display.controls?.range ?? 1, plot: null, drag: null, hover: null,
    }
    attachPointer(v)
    return v
  })
  captionAll()
  requestDraw()
}

function captionAll(): void {
  for (const v of views) {
    if (!v.data) { v.caption.textContent = playingSlug ? 'Waiting for the kernel…' : 'Press Play to draw this curve from the kernel.'; continue }
    v.caption.innerHTML = ''
    const parts: Array<string | HTMLElement> = [
      `${v.freq.toFixed(v.freq < 10 ? 2 : 1)} Hz, one cycle: ${v.data.length} points, each f(τ) from the kernel.`,
    ]
    const c = v.display.controls
    if (c?.modulated) {
      const solid = document.createElement('span'); solid.className = 'legend-curve'; solid.textContent = 'Solid'
      const dashed = document.createElement('span'); dashed.className = 'legend-base'; dashed.textContent = 'dashed'
      parts.push(' ', solid, ': the wave as heard now, its LFO and envelope held at this instant; ',
        dashed, ': the same kernel with every modulation depth at 0, the shape of the control points alone.')
    } else if (c?.clip) {
      parts.push(' The envelope spans the pulse width, then holds.')
    }
    v.caption.append(...parts)
  }
}

let drawQueued = false
function requestDraw(): void {
  if (drawQueued) return
  drawQueued = true
  requestAnimationFrame(() => { drawQueued = false; for (const v of views) drawView(v) })
}

function peakOf(a: Float64Array | null): number {
  let peak = 0
  if (a) for (const x of a) if (Number.isFinite(x)) peak = Math.max(peak, Math.abs(x))
  return peak
}

function drawView(v: View): void {
  const { canvas } = v
  const dpr = window.devicePixelRatio || 1
  const w = Math.round(canvas.clientWidth * dpr), h = Math.round(canvas.clientHeight * dpr)
  if (w === 0 || h === 0) return
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h }
  const g = canvas.getContext('2d')
  if (!g) return
  const plot: Plot = { width: w, height: h, padX: 12 * dpr, padY: 10 * dpr, scale: v.scale }
  v.plot = plot
  g.clearRect(0, 0, w, h)
  // the zero line
  g.strokeStyle = css('--border')
  g.lineWidth = dpr
  g.beginPath(); g.moveTo(0, plotY(plot, 0)); g.lineTo(w, plotY(plot, 0)); g.stroke()

  const c = v.display.controls
  const handles = c && bank ? controlHandles(c, (param) => bank!.get(param)) : []
  // A clipped spline spans the clip width, then holds: mark where.
  if (c?.clip && bank) {
    const x = plotX(plot, Math.min(Math.max(bank.get(c.clip), 0), 1))
    g.strokeStyle = css('--border')
    g.setLineDash([3 * dpr, 3 * dpr])
    g.beginPath(); g.moveTo(x, 0); g.lineTo(x, h); g.stroke()
    g.setLineDash([])
  }

  // Point j sits at phase j/n of the cycle, so the n points span (n−1)/n of
  // the plot; the cycle's end (phase 1, the next cycle's phase 0) is the
  // right margin, not drawn.
  const line = (data: Float64Array, color: string, width: number, dash: number[]) => {
    const n = data.length
    g.strokeStyle = color
    g.lineWidth = width * dpr
    g.setLineDash(dash.map((d) => d * dpr))
    g.beginPath()
    for (let j = 0; j < n; j++) {
      const x = plotX(plot, j / n), y = plotY(plot, data[j]!)
      if (j === 0) g.moveTo(x, y); else g.lineTo(x, y)
    }
    g.stroke()
    g.setLineDash([])
  }
  if (v.base) line(v.base, css('--base'), 1.25, [5, 4])
  if (v.data) line(v.data, css('--accent'), 1.75, [])
  if (!v.data) {
    g.fillStyle = css('--faint')
    g.font = `${12 * dpr}px ${css('--sans') || 'sans-serif'}`
    g.textAlign = 'center'
    g.fillText(playingSlug ? 'waiting for the kernel…' : 'press Play to draw the curve', w / 2, 18 * dpr)
  }

  if (!c || handles.length === 0) return
  // A B-spline's points are a control polygon off the curve: join them.
  if (c.basis === 'b-spline') {
    g.strokeStyle = css('--muted')
    g.lineWidth = dpr
    g.setLineDash([2 * dpr, 3 * dpr])
    g.beginPath()
    handles.forEach((hd, i) => {
      const x = plotX(plot, hd.phase), y = plotY(plot, hd.value)
      if (i === 0) g.moveTo(x, y); else g.lineTo(x, y)
    })
    g.stroke()
    g.setLineDash([])
  }
  for (const hd of handles) {
    const active = (v.drag?.d.param === hd.param) || (v.hover?.param === hd.param)
    const r = (active ? 6.5 : 4.5) * dpr
    const x = plotX(plot, hd.phase), y = plotY(plot, hd.value)
    g.beginPath()
    g.arc(x, y, r, 0, 2 * Math.PI)
    const onCurve = c.basis === 'catmull-rom' && !c.modulated
    g.fillStyle = onCurve ? css('--accent') : css('--panel')
    g.fill()
    g.lineWidth = 1.5 * dpr
    g.strokeStyle = onCurve ? css('--panel') : c.modulated ? css('--base') : css('--fg')
    g.globalAlpha = hd.wrap ? 0.55 : 1
    g.stroke()
    g.globalAlpha = 1
  }
}

/** Dragging a handle: Pointer Events, so a mouse, a pen and a finger all
 *  work; the canvas takes no touch gestures of its own (`touch-action:
 *  none`). A drag (`HandleDrag`) writes through the knob's one path,
 *  `KnobBank.set`, only when the pointer moves, at most once per animation
 *  frame, and once more on release; a cancelled pointer drops what is
 *  pending. */
function attachPointer(v: View): void {
  const c = v.display.controls
  if (!c) return
  const { canvas } = v
  const at = (e: PointerEvent) => {
    const dpr = window.devicePixelRatio || 1
    const r = canvas.getBoundingClientRect()
    return { x: (e.clientX - r.left) * dpr, y: (e.clientY - r.top) * dpr, dpr }
  }
  const pick = (e: PointerEvent): Handle | null => {
    if (!bank || !v.plot) return null
    const { x, y, dpr } = at(e)
    const radius = (e.pointerType === 'mouse' ? 10 : 22) * dpr
    return pickHandle(v.plot, controlHandles(c, (param) => bank!.get(param)), x, y, radius)
  }
  canvas.addEventListener('pointerdown', (e) => {
    const h = pick(e)
    if (!h || !bank || !v.plot) return
    e.preventDefault()
    canvas.setPointerCapture(e.pointerId)
    v.drag?.d.cancel()
    // Grabbing writes nothing: the value follows the pointer's travel.
    v.drag = { d: new HandleDrag(bank, h.param, v.plot, at(e).y, v), pointerId: e.pointerId, queued: false }
    requestDraw()
  })
  canvas.addEventListener('pointermove', (e) => {
    const g = v.drag
    if (g) {
      if (e.pointerId !== g.pointerId) return
      g.d.move(at(e).y)
      if (!g.queued) {
        g.queued = true
        requestAnimationFrame(() => { g.queued = false; g.d.flush() })
      }
      return
    }
    if (e.pointerType !== 'mouse') return
    const h = pick(e)
    if (h?.param !== v.hover?.param || h?.phase !== v.hover?.phase) { v.hover = h; requestDraw() }
    canvas.style.cursor = h ? 'ns-resize' : ''
  })
  const finish = (e: PointerEvent, how: 'end' | 'cancel') => {
    const g = v.drag
    if (!g || e.pointerId !== g.pointerId) return
    if (how === 'end') g.d.end(); else g.d.cancel()
    v.drag = null
    requestDraw()
  }
  canvas.addEventListener('pointerup', (e) => finish(e, 'end'))
  canvas.addEventListener('pointercancel', (e) => finish(e, 'cancel'))
  // Capture lost without a pointerup (pointerup already cleared the drag).
  canvas.addEventListener('lostpointercapture', (e) => finish(e, 'cancel'))
  canvas.addEventListener('pointerleave', () => { if (v.hover) { v.hover = null; canvas.style.cursor = ''; requestDraw() } })
}

function onCurve(c: Curve): void {
  const v = views[c.index]
  if (!v) return
  if (c.layer === 'base') v.base = c.data
  else { v.data = c.data; v.freq = c.freq }
  if (!v.drag) {
    const floor = v.display.controls?.range ?? 0
    v.scale = Math.max(floor, peakOf(v.data), peakOf(v.base), v.scale * 0.97, 1e-6)
  }
  if (c.layer !== 'base') captionAll()
  requestDraw()
}

function clearCurves(): void {
  for (const v of views) { v.data = null; v.base = null; v.scale = v.display.controls?.range ?? 1 }
  captionAll()
  requestDraw()
}

// ── patches ──────────────────────────────────────────────────────────────

function numbersOf(p: ManifestEntry, kernel?: KernelManifest): string {
  const parts: string[] = []
  if (p.wasmBytes) parts.push(`compiles to ${(p.wasmBytes / 1024).toFixed(1)} KB of wasm`)
  if (kernel) {
    const channels = kernelOutputChannelCount(kernel), taps = channels - p.audio.length
    parts.push(taps > 0 ? `${p.audio.length} audio + ${taps} tap channel${taps > 1 ? 's' : ''}` : `${channels} channel${channels > 1 ? 's' : ''}`)
  }
  parts.push(`${p.rate / 1000} kHz`)
  return parts.join(' · ')
}

async function select(p: ManifestEntry): Promise<void> {
  // The patch on screen already (playing it, or starting it): a second
  // click must not reload it from τ = 0.
  if (p === current) return
  current = p
  for (const b of patchList.querySelectorAll('button')) b.setAttribute('aria-pressed', String(b.dataset.slug === p.slug))
  patchOther.value = p.featured ? '' : p.slug
  try { history.replaceState(null, '', `#${p.slug}`) } catch { /* a sandboxed frame */ }
  patchTitle.textContent = p.title
  patchDesc.textContent = p.description
  patchDetails.textContent = p.details ?? ''
  how.hidden = !p.details
  patchNumbers.textContent = numbersOf(p)
  knobsEl.innerHTML = ''
  pointKnobsEl.innerHTML = ''
  allParams.hidden = true
  // The old patch's curves must not land in the new patch's views.
  host?.setDisplay([], CURVE_POINTS)
  bank = null
  buildViews(p)
  unlisten?.()
  unlisten = null
  // Playing (or starting): switch the sound to the new patch too.
  if (playBtn.classList.contains('playing')) void start(p)
  try {
    const s = await patchState(p)
    if (current !== p) return
    bank = s.bank
    renderKnobs(p, s.bank)
    patchNumbers.textContent = numbersOf(p, s.kernel)
    requestDraw()
  } catch (err) {
    setError(`Failed to load ${p.title}'s knobs: ${(err as Error).message}`)
  }
}

async function loadPatches(): Promise<void> {
  try {
    const res = await fetch('./patches/index.json')
    patches = await res.json() as ManifestEntry[]
    patchList.innerHTML = ''
    patchOther.innerHTML = ''
    const none = document.createElement('option')
    none.value = ''
    none.textContent = '—'
    patchOther.appendChild(none)
    for (const p of patches) {
      if (p.featured) {
        const b = document.createElement('button')
        b.textContent = p.title
        b.dataset.slug = p.slug
        b.addEventListener('click', () => { void select(p) })
        patchList.appendChild(b)
      } else {
        const opt = document.createElement('option')
        opt.value = p.slug
        opt.textContent = p.title
        patchOther.appendChild(opt)
      }
    }
    const fromHash = patches.find((p) => `#${p.slug}` === location.hash)
    const first = fromHash ?? patches.find((p) => p.featured) ?? patches[0]
    if (first) void select(first)
    setStatus('ready')
    playBtn.disabled = false
  } catch (err) {
    setStatus('error')
    setError(`Failed to load the patch list: ${(err as Error).message}`)
  }
}

patchOther.addEventListener('change', () => {
  const p = patches.find((q) => q.slug === patchOther.value)
  if (p) void select(p)
})

// ── play / stop ──────────────────────────────────────────────────────────

/** Bumped by Stop and by each start: a start still awaiting (a context
 *  reopen, startHost, the fetch) sees its token go stale and gives up
 *  instead of starting a patch after Stop or after a newer start. */
let playToken = 0

/** The status line's note when the context does not run at the kernel's
 *  rate (a browser that ignores `sampleRate`): the patch plays, off pitch. */
function offPitchNote(h: TropicalHost, kernelRate: number): string {
  const ratio = h.pitchRatio(kernelRate)
  if (ratio === 1) return ''
  const cents = 1200 * Math.log2(ratio)
  return ` — this browser runs audio at ${h.rate} Hz, not the patch's ${kernelRate} Hz, ` +
    `so pitch and tempo are ×${ratio.toFixed(4)} (${cents >= 0 ? '+' : ''}${cents.toFixed(0)} cents)`
}

function setPlaying(on: boolean): void {
  playBtn.textContent = on ? 'Stop' : 'Play'
  playBtn.classList.toggle('playing', on)
}

async function start(patch: ManifestEntry): Promise<void> {
  const token = ++playToken
  const stale = () => token !== playToken
  try {
    setError('')
    setPlaying(true)
    // The context runs at the kernel's rate and the browser resamples to the
    // device, so the pitch is the kernel's on any hardware. A patch compiled
    // for another rate needs a context of its own. (A browser that ignored
    // the rate asked for is not asked again: `requestedRate` is what it was
    // asked, `rate` what it gave.)
    if (host && host.requestedRate !== patch.rate) {
      const old = host
      host = null
      playingSlug = null
      await old.fadeOut()
      await old.dispose()
      if (stale()) return // Stop was pressed meanwhile
    }
    if (!host) {
      setStatus('initializing audio…')
      const h = await startHost({
        workletUrl: './worklet.js', rendererUrl: './renderer.js', outputChannels: 2, sampleRate: patch.rate,
      })
      if (stale()) { await h.dispose(); return }
      host = h
    }

    setStatus(`loading ${patch.title}…`)
    const [wasm, s] = await Promise.all([
      fetch(`./${patch.wasmPath}`).then((r) => {
        if (!r.ok) throw new Error(`${patch.wasmPath}: HTTP ${r.status}`)
        return r.arrayBuffer()
      }),
      patchState(patch),
    ])
    if (stale() || !host) return
    const h = host
    const kernel = s.kernel
    setInfo(
      `· wasm ${(wasm.byteLength / 1024).toFixed(1)} KB · frames ${kernelFrames(kernel)} · ` +
      `params ${kernelParams(kernel).length} · channels ${kernelOutputChannelCount(kernel)} · ` +
      `rate ${kernel.rate} Hz · context ${h.context.sampleRate} Hz ${h.context.state}`,
    )
    h.loadPatch(wasm, kernel, patch.audio)
    playingSlug = patch.slug
    // Only the bank on screen writes to the host.
    for (const [, other] of states) void other.then((o) => { if (o.bank !== s.bank) o.bank.connect(null) }, () => {})
    s.bank.connect((name, value) => h.setParam(name, value))
    s.bank.sendAll()
    h.onCurve = onCurve
    if (current === patch) {
      clearCurves()
      h.setDisplay(patch.displays ?? [], CURVE_POINTS)
    }
    h.fadeIn()
    setStatus(`playing ${patch.title}${offPitchNote(h, kernel.rate)}`)
  } catch (err) {
    if (stale()) return
    // Stop whatever plays (a patch switched away from would otherwise play
    // on, still taking its knobs, under a page showing another patch), so
    // the page says what is heard: nothing.
    const message = `Could not play ${patch.title}: ${(err as Error).message}`
    await stop()
    setStatus('error')
    setError(message)
  }
}

async function stop(): Promise<void> {
  playToken++
  setPlaying(false)
  playBtn.disabled = true
  setStatus('stopping…')
  const h = host
  host = null
  playingSlug = null
  for (const [, s] of states) void s.then((o) => o.bank.connect(null), () => {})
  clearCurves()
  if (h) {
    h.setDisplay([], CURVE_POINTS)
    // Let the fade reach the speakers before tearing down.
    await h.fadeOut()
    await h.dispose()
  }
  playBtn.disabled = false
  setStatus('stopped')
}

playBtn.addEventListener('click', () => {
  if (playBtn.classList.contains('playing')) void stop()
  else if (current) void start(current)
})

window.addEventListener('resize', requestDraw)

void loadPatches()
