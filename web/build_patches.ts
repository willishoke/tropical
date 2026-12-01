/**
 * build_patches.ts — precompile the curated demo patches via the Lean engine.
 *
 * Reads web/patches/<slug>.json (tropical_program_2) + web/patches/manifest.json
 * (slug/title/description). For each patch it lowers the Lean IR to a complete
 * wasm32 module in-process via `diffcli compile-wasm` (libtropical_wasm's
 * LLVM + lld, no external toolchain), and writes web/dist/patches/<slug>.wasm
 * plus <slug>.manifest.json, the kernel's `tropical_kernel_1` type (the
 * runtime's consumption contract). The browser fetches the .wasm + manifest
 * and instantiates — no emitter, no compiler.
 *
 * Requires libtropical_wasm built with TROPICAL_WASM_EMIT (cmake -DTROPICAL_WASM_EMIT=ON).
 *
 *   bun web/build_patches.ts
 */

import { writeFileSync, mkdirSync, readdirSync, unlinkSync, existsSync, readFileSync, statSync } from 'fs'
import { dirname, resolve, join } from 'path'
import { fileURLToPath } from 'url'
import { spawnSync } from 'bun'
import { ParamWriter, controlPort, type KernelManifest } from './runtime/index'
import type { CycleDisplay } from './worker/curve'

const __dirname = dirname(fileURLToPath(import.meta.url))
const root = resolve(__dirname, '..')
const patchesDir = resolve(__dirname, 'patches')
const distDir = resolve(__dirname, 'dist/patches')
// TROPICAL_DIFFCLI points at a prebuilt diffcli (e.g. a worktree with no Lean
// build of its own). Run the binary directly — never `lake exe` (CLAUDE.md).
const diffcli = process.env.TROPICAL_DIFFCLI
  ? resolve(process.env.TROPICAL_DIFFCLI)
  : resolve(root, 'lean/.lake/build/bin/diffcli')

/** A knob the player shows for a patch: a `param:` slot (named without the
 *  prefix) and its slider range. The player writes it under the discipline
 *  the kernel manifest declares; raw, anchor and glide params are playable. */
type Knob = { param: string; label: string; min: number; max: number; log?: boolean; unit?: string }
/** A curve the player draws for a patch: one cycle of output `channel` (an
 *  audio channel or a tap), evaluated by the kernel itself
 *  (`WasmKernel.renderAt`, `worker/curve.ts`), over a clock of frequency
 *  `freq` or the current value of the param `freqParam`. `controls` are the
 *  spline's control points the page draws as drag handles; `base` the raw
 *  params a second, reference curve sets (`CycleDisplay`). */
type Display = CycleDisplay
/** `audio`: the kernel channels that are sound, in host order. The kernel
 *  type names its channels but does not say which are sound and which are
 *  observation channels (taps), so a kernel with more than one channel must
 *  declare them here; the player never sends the others to the device.
 *  `description` is a plain sentence or two for the page; `details` the
 *  implementation, shown collapsed. `featured` patches lead the page; the
 *  rest are listed after them. */
type Entry = {
  slug: string; title: string; description: string; details?: string; featured?: boolean; knobs?: Knob[]
  audio?: number[]; displays?: Display[]
}

// Ensure the Lean compiler CLI exists (incremental; fast if already built).
if (!process.env.TROPICAL_DIFFCLI && !existsSync(diffcli)) {
  const b = spawnSync(['sh', '-c', `cd "${root}/lean" && PATH="$HOME/.elan/bin:$PATH" lake build diffcli`], {
    stdout: 'inherit', stderr: 'inherit',
  })
  if (b.exitCode !== 0 || !existsSync(diffcli)) throw new Error('failed to build lean diffcli')
}

const manifest = JSON.parse(readFileSync(resolve(patchesDir, 'manifest.json'), 'utf-8')) as Entry[]

mkdirSync(distDir, { recursive: true })
for (const f of readdirSync(distDir)) {
  if (f.endsWith('.plan.json') || f.endsWith('.wasm') || f.endsWith('.manifest.json')) {
    unlinkSync(join(distDir, f))
  }
}

const index: Array<Entry & { rate: number; wasmBytes: number; wasmPath: string; manifestPath: string }> = []
for (const { slug, title, description, details, featured, knobs, audio: declaredAudio, displays } of manifest) {
  const src = resolve(patchesDir, `${slug}.json`)

  // 1. Lower the source to a wasm32 module in-process (Lean IR → engine
  //    LLVM + lld), the port kernel for 128 frames per call. The wasm is the
  //    *only* codegen artifact the browser runs.
  const wasmPath = join(distDir, `${slug}.wasm`)
  const w = spawnSync([diffcli, 'compile-wasm', src, `--out=${wasmPath}`, '--frames', '128'], { cwd: root })
  if (w.exitCode !== 0) {
    console.warn(`SKIP  ${slug}: diffcli compile-wasm failed\n${w.stderr.toString()}`)
    continue
  }

  // 3. The runtime's manifest: the kernel's type (`tropical_kernel_1`) for
  //    the worklet's 128-frame quantum — the same frames `compile-wasm`
  //    compiled the module for.
  const k = spawnSync([diffcli, 'compile-kernel', src, '--frames', '128'], { cwd: root })
  if (k.exitCode !== 0) {
    console.warn(`SKIP  ${slug}: diffcli compile-kernel failed\n${k.stderr.toString()}`)
    continue
  }
  writeFileSync(join(distDir, `${slug}.manifest.json`), k.stdout.toString(), 'utf-8')

  // Every declared knob must name a param the player can write: a knob that
  // names nothing, or a discipline the player does not implement, fails the
  // build rather than becoming a dead slider. A glided param has no input of
  // its own; its target companion carries it (`controlPort`).
  const kernelType = JSON.parse(k.stdout.toString()) as KernelManifest
  const writer = new ParamWriter(kernelType)
  for (const knob of knobs ?? []) {
    const name = `param:${knob.param}`
    if (!controlPort(kernelType, name)) throw new Error(`${slug}: knob '${knob.label}' names param '${knob.param}', which the kernel does not have`)
    // A companion slot is the host's, moved by its owner's discipline.
    const owner = kernelType.inputs.find((p) => p.discipline?.companions?.includes(knob.param))
    if (owner)
      throw new Error(`${slug}: knob '${knob.label}' names '${knob.param}', a companion of ${owner.name}'s ${owner.discipline!.discipline} discipline; a knob writes the param itself`)
    const problem = writer.check(name)
    if (problem) throw new Error(`${slug}: knob '${knob.label}': ${problem}`)
    if (!(knob.min < knob.max) || (knob.log && knob.min <= 0))
      throw new Error(`${slug}: knob '${knob.label}' has a bad range [${knob.min}, ${knob.max}]`)
  }

  // Every channel is declared sound or not: a kernel with more than one
  // channel must say which are audio, or its taps would reach the speakers.
  const channels = kernelType.outputs[0]?.shape[1] ?? 1
  if (channels > 1 && declaredAudio === undefined)
    throw new Error(`${slug}: the kernel has ${channels} output channels; declare its audio channels ("audio": [...]) so its taps never reach the device`)
  const audio = declaredAudio ?? [0]
  if (audio.length === 0 || new Set(audio).size !== audio.length
      || audio.some((c) => !Number.isInteger(c) || c < 0 || c >= channels))
    throw new Error(`${slug}: audio channels [${audio}] are not distinct channels of the kernel's ${channels}`)

  // A display names a channel the kernel has and exactly one cycle source.
  for (const display of displays ?? []) {
    if (!Number.isInteger(display.channel) || display.channel < 0 || display.channel >= channels)
      throw new Error(`${slug}: display channel ${display.channel} is not one of the kernel's ${channels} channels`)
    if ((display.freq === undefined) === (display.freqParam === undefined))
      throw new Error(`${slug}: display needs exactly one of freq and freqParam`)
    if (display.freq !== undefined && !(display.freq > 0))
      throw new Error(`${slug}: display freq must be positive`)
    if (display.freqParam !== undefined) {
      const port = kernelType.inputs.find((p) => p.name === `param:${display.freqParam}`)
      if (!port) throw new Error(`${slug}: display freqParam '${display.freqParam}' names no param of the kernel`)
      // The display reads the clock by the stdlib phasor law on τ: a raw
      // param with offset 0, or an anchored one whose offset is its
      // `#phase` companion (worker/curve.ts, `displayClock`). An
      // `anchor_clock` param runs on the master clock, which the display
      // does not model, so its curve would be drawn rotated or stretched.
      const d = port.discipline?.discipline ?? 'raw'
      if (d !== 'raw' && d !== 'anchor')
        throw new Error(`${slug}: display freqParam '${display.freqParam}' has discipline '${d}'; a display reads a raw or anchor frequency only`)
    }
    // A hold param carries a clock word (Q48.16 as an integer-valued f64,
    // exact below 2⁵³), written only by the display: a raw f64, not a knob.
    if (display.hold !== undefined) {
      const port = kernelType.inputs.find((p) => p.name === `param:${display.hold}`)
      if (!port) throw new Error(`${slug}: display hold '${display.hold}' names no param of the kernel`)
      if (port.elem !== 'f64' || (port.discipline?.discipline ?? 'raw') !== 'raw')
        throw new Error(`${slug}: display hold '${display.hold}' must be a raw f64 param`)
      if (knobs?.some((k) => k.param === display.hold))
        throw new Error(`${slug}: display hold '${display.hold}' is a knob; only the display writes it`)
    }
    // A reference curve sets raw f64 params for its evaluation only
    // (`displayCurve`'s overrides): a glided param has no input of its own,
    // and the hold is the display's.
    for (const [name, value] of Object.entries(display.base ?? {})) {
      // A companion (an anchor's `#phase`, a glide's `#v0`…) is moved by its
      // owner's discipline; the reference curve sets params, not companions.
      if (name.includes('#'))
        throw new Error(`${slug}: display base '${name}' is a discipline companion; a base sets params only`)
      const port = kernelType.inputs.find((p) => p.name === `param:${name}`)
      if (!port || port.elem !== 'f64' || (port.discipline?.discipline ?? 'raw') !== 'raw' || name === display.hold)
        throw new Error(`${slug}: display base '${name}' must name a raw f64 param of the kernel other than the hold`)
      if (!Number.isFinite(value)) throw new Error(`${slug}: display base '${name}' must be a finite number`)
    }
    // Drag handles: each control point (and a clip width) is a knob, so a
    // drag has a range and writes through the knob's one path. The build
    // cannot check that the params are the displayed spline's points, in
    // order, or that `basis` and `clip` describe how the channel reads them.
    const cp = display.controls
    if (cp !== undefined) {
      if (cp.basis !== 'catmull-rom' && cp.basis !== 'b-spline')
        throw new Error(`${slug}: display controls basis '${String(cp.basis)}' is neither catmull-rom nor b-spline`)
      if (!Array.isArray(cp.params) || cp.params.length === 0)
        throw new Error(`${slug}: display controls need at least one control point`)
      for (const p of [...cp.params, ...(cp.clip !== undefined ? [cp.clip] : [])])
        if (!knobs?.some((k) => k.param === p))
          throw new Error(`${slug}: display control '${p}' is not a knob of the patch`)
      if (cp.range !== undefined && !(cp.range > 0))
        throw new Error(`${slug}: display controls range must be positive`)
    }
  }

  // The player opens its AudioContext at the kernel's rate (a kernel frame
  // is a context frame; the browser resamples to the device).
  if (!(Number.isFinite(kernelType.rate) && kernelType.rate > 0))
    throw new Error(`${slug}: the kernel declares no positive rate`)
  // `wasmBytes`: the module's size, for the page.
  index.push({
    slug, title, description, ...(details ? { details } : {}), featured: featured === true, rate: kernelType.rate,
    wasmBytes: statSync(wasmPath).size, ...(knobs ? { knobs } : {}), audio, ...(displays ? { displays } : {}),
    wasmPath: `patches/${slug}.wasm`, manifestPath: `patches/${slug}.manifest.json`,
  })
  console.log(`built ${slug.padEnd(22)} ${statSync(wasmPath).size.toString().padStart(7)} B wasm`)
}

writeFileSync(join(distDir, 'index.json'), JSON.stringify(index, null, 2), 'utf-8')
console.log(`\nmanifest: ${index.length} patches -> ${join(distDir, 'index.json')}`)
