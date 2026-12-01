/**
 * params.ts — live param writes under the manifest's disciplines
 * (design/host-param-dispatch.md, the normative contract).
 *
 * A host never picks a write verb: each param input of `tropical_kernel_1`
 * carries its discipline, and a write dispatches on it. This writer
 * implements three:
 *
 *   - `raw` (or no discipline): write the value.
 *   - `anchor` / `anchor_clock`: a frequency whose phase is `inc·C + φ`, `C`
 *     the clock the phasor reads (`anchor`: the frame clock; `anchor_clock`:
 *     the master clock its `clock` names, refused at construction unless
 *     that names a velocity param with an origin companion). Changing `inc`
 *     alone jumps the phase by `Δinc·C`; the write bumps the `#phase`
 *     companion by exactly that jump, in the kernel's own integer
 *     arithmetic, so the waveform stays continuous.
 *   - `glide`: the kernel reads the param as a closed-form ramp of τ,
 *     `v0 + (v1 − v0)·s²(3 − 2s)`, `s = clamp((n − t0)/(dur·rate), 0, 1)`.
 *     A write re-anchors it at frame `now`: `v0` takes the ramp's value at
 *     `now` (evaluated as the kernel evaluates it, bit for bit), `v1` the
 *     target, `t0` `now`. The kernel at `now` plays what it played before
 *     the write, and a glide interrupted mid-ramp departs from where it
 *     was. A glided param has no input of its own; its discipline rides on
 *     its target companion `param:<base>#v1` and names the param as `base`,
 *     and a write names the param (`param:<base>`).
 *
 * `velocity` is known but not written here: a write to one is refused by
 * name. A discipline outside the five is refused when the writer is built.
 * An integer param (an `i32`/`i64` word with `frac_bits`) is written raw
 * only: an anchor's `#phase` and a glide's companions are f64 slots, and the
 * compiler never attaches a discipline to an integer port; a manifest that
 * did is refused here rather than written wrong, and so is a value outside
 * an integer param's format (its word would saturate). An `f32` param (a
 * binary32 artifact) is likewise written raw only, and a value past the
 * binary32 range is refused rather than written as an infinity.
 */
import type { KernelManifest, KernelPort } from './manifest.js'
import { isWordPort, kernelParams, paramRangeError } from './manifest.js'
import type { WasmKernel } from './kernel.js'

type PortDiscipline = { discipline: string; glide_dur_sec?: number; companions?: string[]; clock?: string; base?: string }

/** A glided param's companion inputs (port indices) and its ramp length in
 *  seconds. `limbs` are the start sample's four exact 16-bit limbs, or
 *  `null` in a kernel that reads the scalar `t0` instead. */
type Glide = { v0: number; v1: number; t0: number; limbs: number[] | null; durSec: number }

const KNOWN_DISCIPLINES = ['raw', 'glide', 'anchor', 'anchor_clock', 'velocity']

const TWO_POW_32 = 4294967296
const MASK32 = 0xffffffffn

/** The kernel's f64 → i64 conversion (`fptosi.sat`): truncate, saturate. */
function truncI64(x: number): bigint {
  if (Number.isNaN(x)) return 0n
  if (x >= 9223372036854775808) return (1n << 63n) - 1n
  if (x < -9223372036854775808) return -(1n << 63n)
  return BigInt(Math.trunc(x))
}

/** The signed i64 representative of `x` mod 2⁶⁴. */
function wrapI64(x: bigint): bigint {
  return BigInt.asIntN(64, x)
}

/** The phasor increment the kernel computes: `trunc(f·2³²/rate)`. */
function phaseIncrement(freq: number, rate: number): bigint {
  return truncI64((freq * TWO_POW_32) / rate)
}

/** `⌊scale·clk/2³²⌋` mod 2⁶⁴, the kernel's `scaleClockQ`. The kernel wraps
 *  each product to 64 bits before it shifts; these BigInt products are
 *  unbounded and only the sum is wrapped. `clk` here is a frame clock: its
 *  low 16 bits are zero, so `pLoLo` is zero, and the two forms differ by at
 *  most a multiple of 2⁴⁸ (a 2⁶⁴ wrap of `scale·(lo >> 16)`, shifted by 16).
 *  The phase reads the clock mod 2⁴⁸ (`phaseQ32`), so the bump is the same. */
function scaleClockQ(scale: bigint, clk: bigint): bigint {
  const hi = clk >> 32n
  const lo = clk & MASK32
  const pLoLo = (scale * (lo & 0xffffn)) >> 16n
  const pLo = (scale * (lo >> 16n) + pLoLo) >> 16n
  return wrapI64(scale * hi + pLo)
}

/** The phasor's phase on ℤ/2³² before its offset: `⌊inc·clk/2¹⁶⌋ mod 2³²`. */
function phaseQ32(inc: bigint, clk: bigint): bigint {
  return (inc * (clk >> 16n) + ((inc * (clk & 0xffffn)) >> 16n)) & MASK32
}

export class ParamWriter {
  private readonly index = new Map<string, number>()
  private readonly disciplines = new Map<string, PortDiscipline>()
  private readonly words = new Set<string>()
  private readonly binary32 = new Set<string>()
  private readonly glides = new Map<string, Glide>()
  private readonly ports: KernelPort[]

  constructor(private readonly manifest: KernelManifest) {
    this.ports = kernelParams(manifest)
    this.ports.forEach((port, j) => {
      this.index.set(port.name, j)
      if (isWordPort(port)) this.words.add(port.name)
      if (port.elem === 'f32') this.binary32.add(port.name)
      const d = (port as { discipline?: PortDiscipline }).discipline
      if (d) this.disciplines.set(port.name, d)
    })
    for (const [name, d] of this.disciplines) {
      if (!KNOWN_DISCIPLINES.includes(d.discipline))
        throw new RangeError(`param '${name}' has the unknown discipline '${d.discipline}'`)
      if ((d.discipline === 'anchor_clock') !== (d.clock !== undefined))
        throw new RangeError(`param '${name}': a clock is declared exactly on an anchor_clock discipline`)
      if (d.discipline !== 'anchor_clock') continue
      const v = typeof d.clock === 'string' ? this.disciplines.get(`param:${d.clock}`) : undefined
      const origin = v?.companions?.[0]
      if (v?.discipline !== 'velocity' || !this.index.has(`param:${d.clock}`)
          || origin === undefined || !this.index.has(`param:${origin}`))
        throw new RangeError(`param '${name}': anchor clock '${d.clock}' is not a velocity param with an origin companion in this kernel`)
    }
    for (const [name, d] of this.disciplines) {
      if ((d.discipline === 'glide') !== (d.base !== undefined))
        throw new RangeError(`param '${name}': a base is declared exactly on a glide discipline`)
      if (d.discipline !== 'glide') continue
      const base = d.base!
      const control = `param:${base}`
      if (typeof base !== 'string' || name !== `${control}#v1`)
        throw new RangeError(`param '${name}': a glide of '${String(base)}' is carried on its target companion '${control}#v1'`)
      if (this.index.has(control) || this.glides.has(control))
        throw new RangeError(`param '${control}' is glided and also has an input of its own`)
      const durSec = d.glide_dur_sec
      if (typeof durSec !== 'number' || !Number.isFinite(durSec) || durSec <= 0)
        throw new RangeError(`param '${control}': a glide needs a positive glide_dur_sec, got ${String(durSec)}`)
      const at = (suffix: string) => this.index.get(`${control}${suffix}`)
      const v0 = at('#v0'), t0 = at('#t0')
      if (v0 === undefined || t0 === undefined)
        throw new RangeError(`param '${control}': a glide needs its #v0, #v1 and #t0 companions in this kernel`)
      const limbs = [0, 1, 2, 3].map((i) => at(`#t0#u${i}`))
      const exact = limbs.every((l) => l !== undefined)
      if (!exact && limbs.some((l) => l !== undefined))
        throw new RangeError(`param '${control}': a glide has all four exact start limbs (#t0#u0…#t0#u3) or none`)
      this.glides.set(control, { v0, v1: this.index.get(name)!, t0, limbs: exact ? (limbs as number[]) : null, durSec })
    }
  }

  /** The disciplines this writer can apply to `name` (a `param:` slot name),
   *  or the reason it cannot. */
  check(name: string): string | null {
    const g = this.glides.get(name)
    if (g) {
      const touched = [g.v0, g.v1, g.t0, ...(g.limbs ?? [])].map((j) => this.ports[j]!)
      const typed = touched.find((p) => this.words.has(p.name) || this.binary32.has(p.name))
      return typed ? `param '${name}': its glide companion '${typed.name}' is ${typed.elem}; glide is defined on f64 slots only (a typed param is written raw)` : null
    }
    if (!this.index.has(name)) return `no param input '${name}' in this kernel`
    if (name.includes('#'))
      return `param '${name}' is a discipline companion; it is written through its base param, not directly`
    const d = this.disciplines.get(name)?.discipline ?? 'raw'
    if (d !== 'raw' && this.words.has(name))
      return `param '${name}' is an integer word; discipline '${d}' is not defined on it (integer params are written raw)`
    if (d !== 'raw' && this.binary32.has(name))
      return `param '${name}' is f32; discipline '${d}' is not defined on it (a binary32 artifact's params are written raw)`
    const companion = this.disciplines.get(name)?.companions?.[0]
    const anchored = d === 'anchor' || d === 'anchor_clock'
    if (anchored && companion !== undefined && this.words.has(`param:${companion}`))
      return `param '${name}': its anchor companion is an integer word; anchor is not defined on it`
    if (d !== 'raw' && !anchored)
      return `param '${name}' has discipline '${d}'; the player writes raw, anchor and glide params only`
    return null
  }

  /** Write `value` to `name` as of frame `now` (the first frame the write is
   *  audible at: the kernel's next block). */
  write(kernel: WasmKernel, name: string, value: number, now: number): void {
    const problem = this.check(name)
    if (problem) throw new RangeError(problem)
    const g = this.glides.get(name)
    if (g) return this.glide(kernel, g, value, now)
    const j = this.index.get(name)!
    const range = paramRangeError(this.ports[j]!, value)
    if (range) throw new RangeError(`param '${name}': ${range}`)
    const d = this.disciplines.get(name)
    if (d?.discipline === 'anchor' || d?.discipline === 'anchor_clock') {
      const companion = d.companions?.[0]
      const k = companion === undefined ? undefined : this.index.get(`param:${companion}`)
      if (k !== undefined) {
        // off₁ = off₀ + Φ(inc₀, C) − Φ(inc₁, C) on ℤ/2³², exactly; φ stays a
        // multiple of 2⁻³² in [0, 1).
        const rate = this.manifest.rate
        const clk = this.clockAt(kernel, d.discipline === 'anchor_clock' ? d.clock : undefined, now)
        const inc0 = phaseIncrement(kernel.getParam(j), rate)
        const inc1 = phaseIncrement(value, rate)
        const phase = truncI64(kernel.getParam(k) * TWO_POW_32)
        const bumped = (phase + phaseQ32(inc0, clk) - phaseQ32(inc1, clk)) & MASK32
        kernel.setParam(k, Number(bumped) / TWO_POW_32)
      }
      // A missing companion degrades to raw (host-param-dispatch.md, `anchor`).
    }
    kernel.setParam(j, value)
  }

  /** Re-anchor a glide at frame `now` (host-param-dispatch.md, `glide`):
   *  `v0` takes the ramp's current value, `v1` the target, and the start
   *  sample `now` (as the scalar `#t0` and its four exact limbs). The current
   *  value is the kernel's own arithmetic, op for op: the start reassembled
   *  as an i64 from its limbs, `n − t0` on the integer rail and then a float,
   *  `s = clamp(elapsed / (dur·rate), 0, 1)`, `v0 + (v1 − v0)·(s·s·(3 − 2s))`
   *  (no fused multiply-add in either), so at `now` the kernel plays exactly
   *  what it played before the write. */
  private glide(kernel: WasmKernel, g: Glide, value: number, now: number): void {
    if (!Number.isFinite(value)) throw new RangeError(`glide target ${value} is not a finite number`)
    const v0 = kernel.getParam(g.v0), v1 = kernel.getParam(g.v1)
    let elapsed: number
    if (g.limbs) {
      const l = g.limbs.map((j) => truncI64(kernel.getParam(j)))
      const t0 = wrapI64(l[0]! | wrapI64(l[1]! << 16n) | wrapI64(l[2]! << 32n) | wrapI64(l[3]! << 48n))
      elapsed = Number(wrapI64(BigInt(now) - t0))
    } else {
      elapsed = now - kernel.getParam(g.t0)
    }
    const s = Math.min(Math.max(elapsed / (g.durSec * this.manifest.rate), 0), 1)
    kernel.setParam(g.v0, v0 + (v1 - v0) * (s * s * (3 - 2 * s)))
    kernel.setParam(g.v1, value)
    kernel.setParam(g.t0, now)
    if (g.limbs) {
      const w = BigInt.asUintN(64, BigInt(now))
      g.limbs.forEach((j, i) => kernel.setParam(j, Number((w >> BigInt(16 * i)) & 0xffffn)))
    }
  }

  /** The Q48.16 clock an anchored phasor reads at frame `now`: the frame
   *  clock, or the master clock `trunc(tau_base·rate·2¹⁶) +
   *  scaleClockQ(trunc(velocity·2³²), now·2¹⁶)` when `clock` names the
   *  velocity param (its velocity discipline names the origin). */
  private clockAt(kernel: WasmKernel, clock: string | undefined, now: number): bigint {
    const frame = wrapI64(BigInt(now) << 16n)
    if (clock === undefined) return frame
    // Resolved at construction: a velocity param with an origin companion.
    const velocityName = `param:${clock}`
    const vi = this.index.get(velocityName)!
    const ti = this.index.get(`param:${this.disciplines.get(velocityName)!.companions![0]}`)!
    const originQ = truncI64(kernel.getParam(ti) * this.manifest.rate * 65536)
    const velocityQ = truncI64(kernel.getParam(vi) * TWO_POW_32)
    return wrapI64(originQ + scaleClockQ(velocityQ, frame))
  }
}
