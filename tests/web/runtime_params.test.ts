/**
 * runtime_params.test.ts — the player's live knob writes (`ParamWriter`,
 * web/runtime/params.ts) against design/host-param-dispatch.md.
 *
 *  1. An anchored frequency (a knob wired straight into a `harmonic`'s freq)
 *     re-pitched ten hours in stays continuous: the `#phase` companion takes
 *     the jump `Δinc·now` exactly, and the new pitch is the knob's. The same
 *     write done raw jumps, so the check discriminates.
 *  2. A raw write is the value.
 *  3. Companions and disciplines the player does not implement are refused by
 *     name, never written raw.
 */
import { describe, test, expect, setDefaultTimeout } from 'bun:test'
import { spawnSync } from 'bun'
import { writeFileSync, readFileSync, mkdtempSync } from 'fs'
import { tmpdir } from 'os'
import { join, resolve, dirname } from 'path'
import { fileURLToPath } from 'url'
import { WasmKernel, ParamWriter, kernelParams, controlPort, type KernelManifest } from '../../web/runtime/index'

setDefaultTimeout(120_000)

const __dirname = dirname(fileURLToPath(import.meta.url))
const repoRoot = resolve(__dirname, '../..')
const diffcli = process.env.TROPICAL_DIFFCLI
  ? resolve(process.env.TROPICAL_DIFFCLI)
  : resolve(repoRoot, 'lean/.lake/build/bin/diffcli')
const dir = mkdtempSync(join(tmpdir(), 'runtime-params-'))

function run(args: string[]): Buffer {
  const r = spawnSync([diffcli, ...args], { cwd: repoRoot })
  if (r.exitCode !== 0) throw new Error(`diffcli ${args[0]} failed: ${r.stderr.toString()}`)
  return r.stdout as Buffer
}

async function load(graph: unknown): Promise<{ k: WasmKernel; manifest: KernelManifest }> {
  const path = join(dir, `${Math.random().toString(36).slice(2)}.json`)
  writeFileSync(path, JSON.stringify(graph))
  const wasmPath = path.replace(/\.json$/, '.wasm')
  run(['compile-wasm', path, `--out=${wasmPath}`])
  const manifest = JSON.parse(run(['compile-kernel', path]).toString()) as KernelManifest
  return { k: await WasmKernel.instantiate(new Uint8Array(readFileSync(wasmPath)), manifest), manifest }
}

function zeroCrossingHz(x: Float64Array, rate: number): number {
  const ups: number[] = []
  for (let i = 1; i < x.length; i++) {
    const a = x[i - 1]!, b = x[i]!
    if (a < 0 && b >= 0) ups.push(i - 1 + a / (a - b))
  }
  return ((ups.length - 1) * rate) / (ups[ups.length - 1]! - ups[0]!)
}

// one partial: a pure sine at f0, so continuity is a bound on the step
const sineFamily = {
  nodes: [
    { id: 'f0', kind: 'knob', params: { value: 220 } },
    { id: 'h', kind: 'harmonic', params: { partials_max: 1, partials: 1 }, in: { freq: ['f0'] } },
  ],
  out: 'h',
}

describe('ParamWriter', () => {
  test('anchor: a re-pitch ten hours in is continuous and plays the new pitch; raw jumps', async () => {
    const far = 10 * 3600 * 44100 + 12345
    const n = 4096
    const run1 = async (anchored: boolean) => {
      const { k, manifest } = await load(sineFamily)
      const writer = new ParamWriter(manifest)
      expect(writer.check('param:f0.value')).toBeNull()
      k.seek(far)
      const before = k.render(n).slice()
      if (anchored) writer.write(k, 'param:f0.value', 330, k.frame)
      else k.setParam(kernelParams(manifest).findIndex((p) => p.name === 'param:f0.value'), 330)
      const after = k.render(n).slice()
      return { before, after, rate: manifest.rate }
    }
    const a = await run1(true)
    const peak = a.before.reduce((m, v) => Math.max(m, Math.abs(v)), 0)
    // the largest step a sine of this peak takes at 330 Hz, with margin
    const bound = 1.05 * peak * 2 * Math.PI * 330 / a.rate
    const step = Math.abs(a.after[0]! - a.before[n - 1]!)
    const hz = zeroCrossingHz(a.after, a.rate)
    const r = await run1(false)
    const rawStep = Math.abs(r.after[0]! - r.before[n - 1]!)
    console.log(`  anchored step ${step.toExponential(3)} (bound ${bound.toExponential(3)}), raw step ${rawStep.toExponential(3)}, pitch after ${hz.toFixed(4)} Hz`)
    expect(step).toBeLessThan(bound)
    expect(rawStep).toBeGreaterThan(bound)
    expect(Math.abs(hz - 330)).toBeLessThan(0.01)
  })

  test('anchor on the master clock: bit-exact at the write under tau_base, velocity and a negative frequency', async () => {
    // The playground anchor declares `clock: master.velocity`: the phasor
    // reads trunc(tau_base·rate·2¹⁶) + scaleClockQ(trunc(velocity·2³²), τ),
    // not τ. A seamless write leaves the sample AT the write frame unchanged
    // (the output there is a function of the phase alone) and changes the
    // next one (the pitch moved). The clock slots are set raw: the player
    // does not dispatch velocity writes, and the setup is not the subject.
    const { k, manifest } = await load({ nodes: [{ id: 'osc', kind: 'sine', params: { freq: 440 } }], out: 'osc' })
    const writer = new ParamWriter(manifest)
    const names = kernelParams(manifest).map((p) => p.name)
    const set = (name: string, v: number) => k.setParam(names.indexOf(name), v)
    const at = (frame: number) => { k.seek(frame); return k.render(2) }
    const now = 9_876_543
    for (const [velocity, tauBase, f1] of [[1.5, 0.37, 660], [-1, 12.5, 523.25], [0.75, 3.1, -317.3]] as const) {
      set('param:master.velocity', velocity)
      set('param:master.tau_base', tauBase)
      set('param:osc.freq', 440)
      set('param:osc.freq#phase', 0)
      const before = at(now)
      writer.write(k, 'param:osc.freq', f1, now)
      const after = at(now)
      expect(Object.is(after[0], before[0])).toBe(true)
      expect(after[1]).not.toBe(before[1])
    }
    // A clock that is missing or names no velocity param is refused when the
    // writer is built, never resolved at write time.
    const withClock = (clock: string | undefined) => {
      const m = structuredClone(manifest) as KernelManifest
      const port = m.inputs.find((p) => p.name === 'param:osc.freq') as { discipline?: { clock?: string } }
      if (clock === undefined) delete port.discipline!.clock
      else port.discipline!.clock = clock
      return m
    }
    expect(() => new ParamWriter(withClock(undefined))).toThrow(/exactly on an anchor_clock/)
    expect(() => new ParamWriter(withClock('master.gain'))).toThrow(/not a velocity param/)
    expect(() => new ParamWriter(withClock(''))).toThrow(/not a velocity param/)
    // So is a discipline the contract does not name, and a clock (the empty
    // string included) on anything but an anchor_clock.
    const withDiscipline = (discipline: string, clock: string | undefined) => {
      const m = withClock(clock)
      const port = m.inputs.find((p) => p.name === 'param:osc.freq') as { discipline?: { discipline: string } }
      port.discipline!.discipline = discipline
      return m
    }
    expect(() => new ParamWriter(withDiscipline('anchor_v2', undefined))).toThrow(/unknown discipline 'anchor_v2'/)
    expect(() => new ParamWriter(withDiscipline('anchor', ''))).toThrow(/exactly on an anchor_clock/)
    expect(() => new ParamWriter(withDiscipline('anchor', undefined))).not.toThrow()
  })

  test('a patch-bay program: an anchored re-pitch of a spline voice is continuous, a raw one jumps', async () => {
    // design/host-param-dispatch.md, "Patch-bay params": `pitch` declares
    // `anchor` on its paramDecl and is wired into ClockPhasor.freq, whose
    // `clk` is τ. The compile adds `pitch#phase` on the phasor's `offset`.
    // The sample at the write frame is a function of the phase alone: an
    // anchored write leaves it unchanged, a raw one moves it.
    const patch = (discipline?: string) => ({
      schema: 'tropical_program_2', name: 'spline_voice',
      body: { op: 'block', decls: [
        { op: 'paramDecl', name: 'pitch', value: 220, ...(discipline ? { discipline } : {}) },
        { op: 'instanceDecl', name: 'ph', program: 'ClockPhasor',
          inputs: { clk: { op: 'clock' }, freq: { op: 'param', name: 'pitch' } } },
        { op: 'instanceDecl', name: 'wave', program: 'PeriodicCatmullRom8', inputs: {
          phase: { op: 'toInt', args: [{ op: 'mul', args: [{ op: 'ref', instance: 'ph', output: 'phase' }, 4294967296] }] },
          c0: 0, c1: 0.5, c2: 0.6, c3: 0.2, c4: -0.1, c5: -0.5, c6: -0.4, c7: -0.2 } },
      ], assigns: [{ op: 'outputAssign', name: 'dac.out', expr: { op: 'ref', instance: 'wave', output: 'out' } }] },
    })
    const { k, manifest } = await load(patch('anchor'))
    const port = manifest.inputs.find((p) => p.name === 'param:pitch') as { discipline?: { discipline: string; companions?: string[] } }
    expect(port.discipline?.discipline).toBe('anchor')
    expect(port.discipline?.companions).toEqual(['pitch#phase'])
    const writer = new ParamWriter(manifest)
    expect(writer.check('param:pitch')).toBeNull()
    const names = kernelParams(manifest).map((p) => p.name)
    const at = (frame: number) => { k.seek(frame); return k.render(2) }
    // ~265 days in, then a negative frequency
    for (const [now, f1] of [[2 ** 40 + 7, 523.25], [2 ** 40 + 99_991, -110]] as const) {
      const before = at(now)
      writer.write(k, 'param:pitch', f1, now)
      const after = at(now)
      expect(Object.is(after[0], before[0])).toBe(true)
      expect(after[1]).not.toBe(before[1])
    }
    // The same write raw (the companion untouched) jumps.
    const before = at(2 ** 40 + 7)
    k.setParam(names.indexOf('param:pitch'), 330)
    const after = at(2 ** 40 + 7)
    expect(after[0]).not.toBe(before[0])
    // Undeclared, the param is raw and has no companion.
    const plain = await load(patch())
    expect(kernelParams(plain.manifest).map((p) => p.name)).not.toContain('param:pitch#phase')
  })

  test('raw: the write is the value; companions and unimplemented disciplines are refused', async () => {
    const { k, manifest } = await load({ ...sineFamily, nodes: [...sineFamily.nodes,
      { id: 'g', kind: 'knob', params: { value: 0.5 } },
      { id: 'v', kind: 'ring', in: { in: ['h', 'g'] } }], out: 'v' })
    const writer = new ParamWriter(manifest)
    const names = kernelParams(manifest).map((p) => p.name)
    writer.write(k, 'param:g.value', 0.25, k.frame)
    expect(k.getParam(names.indexOf('param:g.value'))).toBe(0.25)
    expect(writer.check('param:f0.value#phase')).toContain('discipline companion')
    expect(writer.check('param:master.velocity')).toContain("discipline 'velocity'")
    expect(writer.check('param:nope.value')).toContain('no param input')
    expect(() => writer.write(k, 'param:master.velocity', 2, 0)).toThrow(/velocity/)
  })
})

// ── glide (design/host-param-dispatch.md, `glide` and "Patch-bay params") ────
//
// A patch-bay param declared `"discipline": "glide"` is read by the kernel as
// a closed-form ramp of τ over its companions; the writer re-anchors it at
// the write frame. A slow voice (55 Hz) keeps the wave's own per-sample steps
// small, so a raw control-point jump stands far above them.

const GLIDE_SEC = 0.03
const glidePatch = (opts: { discipline?: string; extra?: Record<string, unknown> } = {}) => {
  const glide = opts.discipline === undefined
    ? { discipline: 'glide', glide_dur_sec: GLIDE_SEC }
    : opts.discipline === 'raw' ? {} : { discipline: opts.discipline }
  return {
    schema: 'tropical_program_2', name: 'glide_voice',
    body: { op: 'block', decls: [
      { op: 'paramDecl', name: 'pitch', value: 55 },
      { op: 'paramDecl', name: 'c3', value: 0.2, ...glide, ...(opts.extra ?? {}) },
      { op: 'paramDecl', name: 'level', value: 0.5, ...glide },
      { op: 'instanceDecl', name: 'ph', program: 'ClockPhasor',
        inputs: { clk: { op: 'clock' }, freq: { op: 'param', name: 'pitch' } } },
      { op: 'instanceDecl', name: 'wave', program: 'PeriodicCatmullRom8', inputs: {
        phase: { op: 'toInt', args: [{ op: 'mul', args: [{ op: 'ref', instance: 'ph', output: 'phase' }, 4294967296] }] },
        c0: 0, c1: 0.5, c2: 0.6, c3: { op: 'param', name: 'c3' }, c4: -0.1, c5: -0.5, c6: -0.4, c7: -0.2 } },
      // `level` is read through an expression: the glide is the param's, so
      // every read of it ramps.
      { op: 'instanceDecl', name: 'vca', program: 'VCA', inputs: {
        audio: { op: 'ref', instance: 'wave', output: 'out' },
        cv: { op: 'mul', args: [{ op: 'param', name: 'level' }, 2] } } },
    ], assigns: [{ op: 'outputAssign', name: 'dac.out', expr: { op: 'ref', instance: 'vca', output: 'out' } }] },
  }
}

function maxAbsStep(x: Float64Array): number {
  let m = 0
  for (let i = 1; i < x.length; i++) m = Math.max(m, Math.abs(x[i]! - x[i - 1]!))
  return m
}

function firstDiffF64(a: Float64Array, b: Float64Array): number {
  const n = Math.min(a.length, b.length)
  for (let i = 0; i < n; i++) if (!Object.is(a[i], b[i])) return i
  return a.length === b.length ? -1 : n
}

describe('ParamWriter: glide', () => {
  const dur = Math.round(GLIDE_SEC * 44100) // 1323 frames
  const window = (k: WasmKernel, frame: number, n: number) => { k.seek(frame); return k.render(n).slice() }

  test('a glided write is continuous at its frame and reaches its target; a raw write steps', async () => {
    const { k, manifest } = await load(glidePatch())
    const names = kernelParams(manifest).map((p) => p.name)
    // The glided param has no input of its own; its target companion carries
    // the discipline and names it as `base`.
    expect(names).not.toContain('param:c3')
    const carrier = manifest.inputs.find((p) => p.name === 'param:c3#v1')!
    expect(carrier.discipline).toEqual({
      discipline: 'glide', glide_dur_sec: GLIDE_SEC, base: 'c3',
      companions: ['c3#v0', 'c3#v1', 'c3#t0', 'c3#t0#u0', 'c3#t0#u1', 'c3#t0#u2', 'c3#t0#u3'] })
    expect(controlPort(manifest, 'param:c3')).toBe(carrier)
    expect(controlPort(manifest, 'param:c3')!.default).toBe(0.2)
    const writer = new ParamWriter(manifest)
    expect(writer.check('param:c3')).toBeNull()
    expect(writer.check('param:level')).toBeNull()
    expect(writer.check('param:c3#v1')).toContain('discipline companion')

    // At rest the ramp is its value: the glided kernel plays the raw one bit
    // for bit.
    const raw = await load(glidePatch({ discipline: 'raw' }))
    const c3 = kernelParams(raw.manifest).findIndex((p) => p.name === 'param:c3')
    // ~265 days in (the start is exact on the integer rail), at the frame of
    // one cycle where the control point weighs most, so a raw write shows
    const start = 2 ** 40 + 12_345, cycle = Math.ceil(44100 / 55)
    const r0 = window(raw.k, start, cycle)
    raw.k.setParam(c3, -0.9)
    const r1 = window(raw.k, start, cycle)
    raw.k.setParam(c3, 0.2)
    let best = 1
    for (let i = 1; i < cycle; i++) if (Math.abs(r1[i]! - r0[i]!) > Math.abs(r1[best]! - r0[best]!)) best = i
    const now = start + best
    const pre = 64, n = pre + dur + 2048
    const restG = window(k, now - pre, n), restR = window(raw.k, now - pre, n)
    expect(firstDiffF64(restG, restR)).toBe(-1)
    const normal = maxAbsStep(restR)

    writer.write(k, 'param:c3', -0.9, now)
    const glided = window(k, now - pre, n)
    // the frame the write lands on plays what it played before; the next moves
    expect(Object.is(glided[pre], restG[pre])).toBe(true)
    expect(glided[pre + 1]).not.toBe(restG[pre + 1])
    // the ramp ends at its target: from now + dur the kernel is the raw one
    // with the control at the ramp's end `v0 + (v1 − v0)` (the closed form
    // at s = 1, within an ulp of -0.9), bit for bit, and not before
    const names2 = kernelParams(manifest).map((p) => p.name)
    const v0 = k.getParam(names2.indexOf('param:c3#v0')), v1 = k.getParam(names2.indexOf('param:c3#v1'))
    expect(v1).toBe(-0.9)
    const end = v0 + (v1 - v0)
    expect(Math.abs(end - -0.9)).toBeLessThanOrEqual(2 ** -52)
    raw.k.setParam(c3, end)
    const settled = window(raw.k, now - pre, n)
    expect(firstDiffF64(glided.subarray(pre + dur), settled.subarray(pre + dur))).toBe(-1)
    expect(firstDiffF64(glided.subarray(pre, pre + dur), settled.subarray(pre, pre + dur))).not.toBe(-1)
    raw.k.setParam(c3, -0.9)
    const target = window(raw.k, now - pre, n)
    // no step on the way beyond the wave's own at either end value; the same
    // write done raw adds a step at its frame far above it
    const glideStep = maxAbsStep(glided)
    const bound = Math.max(normal, maxAbsStep(target))
    const rawStep = Math.abs((target[pre]! - restR[pre - 1]!) - (restR[pre]! - restR[pre - 1]!))
    console.log(`  glide: largest step ${glideStep.toExponential(3)} (steady ${bound.toExponential(3)}); raw write adds ${rawStep.toExponential(3)} at its frame`)
    expect(glideStep).toBeLessThanOrEqual(bound)
    expect(rawStep).toBeGreaterThan(10 * bound)
  })

  test('a write that interrupts a glide departs from where the ramp is', async () => {
    const { k, manifest } = await load(glidePatch())
    const writer = new ParamWriter(manifest)
    const names = kernelParams(manifest).map((p) => p.name)
    const get = (name: string) => k.getParam(names.indexOf(name))
    // n2, the interrupting write's frame, is where c3 weighs most in its
    // cycle (a Catmull-Rom point is read by four of the eight segments; at a
    // frame where it has no weight the output could not show a wrong v0)
    const raw = await load(glidePatch({ discipline: 'raw' }))
    const c3 = kernelParams(raw.manifest).findIndex((p) => p.name === 'param:c3')
    const base = 7_777_777, cycle = Math.ceil(44100 / 55)
    const r0 = window(raw.k, base, cycle)
    raw.k.setParam(c3, 1.2)
    const r1 = window(raw.k, base, cycle)
    let best = 0
    for (let i = 0; i < cycle; i++) if (Math.abs(r1[i]! - r0[i]!) > Math.abs(r1[best]! - r0[best]!)) best = i
    // the output moves by at least 0.3 per unit of c3 at n2
    expect(Math.abs(r1[best]! - r0[best]!)).toBeGreaterThan(0.3)
    const gap = 400, n2 = base + best, n1 = n2 - gap
    const span = gap + dur + 1024
    const rest = window(k, n1, span)
    writer.write(k, 'param:c3', -0.9, n1)
    const v0 = get('param:c3#v0')
    const a = window(k, n1, span) // A alone
    writer.write(k, 'param:c3', 0.95, n2) // B, mid-ramp
    // v0 is A's ramp at n2, in the kernel's arithmetic
    const s = gap / (GLIDE_SEC * 44100)
    expect(get('param:c3#v0')).toBe(v0 + (-0.9 - v0) * (s * s * (3 - 2 * s)))
    expect(get('param:c3#v1')).toBe(0.95)
    expect(get('param:c3#t0')).toBe(n2)
    // the start sample's exact 16-bit limbs, little-endian
    expect([0, 1, 2, 3].map((i) => get(`param:c3#t0#u${i}`)))
      .toEqual([n2 & 0xffff, Math.floor(n2 / 65536) & 0xffff, 0, 0])
    // What plays: A's frames up to the write (final once played, as under
    // render-ahead), then B's from n2. At n2 the two agree bit for bit.
    const ab = window(k, n1, span)
    expect(Object.is(ab[gap], a[gap])).toBe(true)
    expect(firstDiffF64(ab.subarray(gap), a.subarray(gap))).toBeGreaterThan(0)
    const played = new Float64Array(span)
    played.set(a.subarray(0, gap))
    played.set(ab.subarray(gap), gap)
    const bound = Math.max(maxAbsStep(rest), maxAbsStep(a))
    console.log(`  interrupted glide: largest step ${maxAbsStep(played).toExponential(3)} (uninterrupted ${bound.toExponential(3)})`)
    expect(maxAbsStep(played)).toBeLessThanOrEqual(bound)
  })

  // The output here is the glided value itself (`VCA{audio: 1, cv: c3}`), so
  // the sample at a write's frame is the kernel's ramp there, with no
  // waveform to hide a wrong `v0` behind a zero weight. Writes land mid-ramp
  // or on the same frame as the last, ~265 days in, at three ramp lengths;
  // the sample at `now` must be the same before and after each.
  test('the sample at each write\'s frame is unchanged by the write: mid-ramp, same-frame, τ ≈ 2⁴⁰, three lengths', async () => {
    const valuePatch = (sec: number) => ({
      schema: 'tropical_program_2', name: 'glide_value',
      body: { op: 'block', decls: [
        { op: 'paramDecl', name: 'c3', value: 0.2, discipline: 'glide', glide_dur_sec: sec },
        { op: 'instanceDecl', name: 'vca', program: 'VCA', inputs: { audio: 1, cv: { op: 'param', name: 'c3' } } },
      ], assigns: [{ op: 'outputAssign', name: 'dac.out', expr: { op: 'ref', instance: 'vca', output: 'out' } }] },
    })
    let seed = 12345
    const rand = () => (seed = (seed * 1103515245 + 12345) % 2 ** 31) / 2 ** 31
    let checked = 0, midRamp = 0, sameFrame = 0
    for (const sec of [0.005, 0.03, 0.25]) {
      const { k, manifest } = await load(valuePatch(sec))
      const writer = new ParamWriter(manifest)
      const names = kernelParams(manifest).map((p) => p.name)
      const len = sec * 44100
      const at = (frame: number) => { k.seek(frame); return k.render(1)[0]! }
      expect(at(2 ** 40)).toBe(0.2) // at rest the output is the value
      let now = 2 ** 40 + Math.floor(rand() * 65536), last = -Infinity
      for (let i = 0; i < 200; i++) {
        // a quarter of the writes share the previous write's frame; the rest
        // land anywhere up to 1.2 ramp lengths after it
        if (i > 0 && rand() < 0.25) sameFrame++
        else now += 1 + Math.floor(rand() * 1.2 * len)
        if (now - last < len) midRamp++
        const before = at(now)
        const value = 4 * rand() - 2
        writer.write(k, 'param:c3', value, now)
        const after = at(now)
        if (!Object.is(after, before))
          throw new Error(`glide ${sec} s, write ${i} at ${now}: the sample at its frame moved from ${before} to ${after}`)
        // and the ramp the kernel now plays ends at the value
        expect(k.getParam(names.indexOf('param:c3#v1'))).toBe(value)
        expect(Math.abs(at(now + Math.ceil(len)) - value)).toBeLessThanOrEqual(4 * 2 ** -52)
        checked++
        last = now
      }
    }
    console.log(`  ${checked} writes, ${midRamp} mid-ramp, ${sameFrame} on the previous write's frame: every sample at a write's frame unchanged`)
    expect(midRamp).toBeGreaterThan(300)
    expect(sameFrame).toBeGreaterThan(100)
  })

  test('a glided param read where an integer is expected is refused, naming the param', () => {
    const intPatch = (glide: boolean) => ({
      schema: 'tropical_program_2', name: 'glide_int',
      body: { op: 'block', decls: [
        { op: 'paramDecl', name: 'ph', value: 3, ...(glide ? { discipline: 'glide' } : {}) },
        { op: 'instanceDecl', name: 'w', program: 'PeriodicCatmullRom8', inputs: {
          phase: { op: 'add', args: [{ op: 'param', name: 'ph' }, 1] },
          c0: 0, c1: 0.5, c2: 0.6, c3: 0.2, c4: -0.1, c5: -0.5, c6: -0.4, c7: -0.2 } },
      ], assigns: [{ op: 'outputAssign', name: 'dac.out', expr: { op: 'ref', instance: 'w', output: 'out' } }] },
    })
    const err = (patch: unknown) => {
      const path = join(dir, `${Math.random().toString(36).slice(2)}.json`)
      writeFileSync(path, JSON.stringify(patch))
      const r = spawnSync([diffcli, 'compile-kernel', path], { cwd: repoRoot })
      expect(r.exitCode).not.toBe(0)
      return r.stderr.toString() + r.stdout.toString().slice(0, 2000)
    }
    const glided = err(intPatch(true))
    expect(glided).toContain("param 'ph' is declared glide but input 'w.phase' reads it where an integer is expected")
    expect(glided).not.toContain('literal')
    // the raw read is refused too, by the emitter's port check
    expect(err(intPatch(false))).toContain("input 'phase' of instance 'w' is int but its value is float")
  })

  test('the writer refuses a glide it cannot apply, when it is built', async () => {
    const { k, manifest } = await load(glidePatch())
    const edit = (f: (d: Record<string, unknown>, m: KernelManifest) => void) => {
      const m = structuredClone(manifest) as KernelManifest
      f(m.inputs.find((p) => p.name === 'param:c3#v1')!.discipline as Record<string, unknown>, m)
      return m
    }
    expect(() => new ParamWriter(edit((d) => { delete d.base }))).toThrow(/base is declared exactly on a glide/)
    expect(() => new ParamWriter(edit((d) => { d.base = 'level' }))).toThrow(/carried on its target companion 'param:level#v1'/)
    expect(() => new ParamWriter(edit((d) => { delete d.glide_dur_sec }))).toThrow(/positive glide_dur_sec/)
    expect(() => new ParamWriter(edit((d) => { d.glide_dur_sec = 0 }))).toThrow(/positive glide_dur_sec/)
    expect(() => new ParamWriter(edit((_, m) => { m.inputs = m.inputs.filter((p) => p.name !== 'param:c3#t0#u2') })))
      .toThrow(/all four exact start limbs/)
    expect(() => new ParamWriter(edit((_, m) => { m.inputs = m.inputs.filter((p) => p.name !== 'param:c3#v0') })))
      .toThrow(/#v0, #v1 and #t0 companions/)
    expect(() => new ParamWriter(edit((_, m) => {
      m.inputs.find((p) => p.name === 'param:pitch')!.discipline = { discipline: 'anchor', base: 'pitch' }
    }))).toThrow(/base is declared exactly on a glide/)
    // a non-finite target is refused, not written
    expect(() => new ParamWriter(manifest).write(k, 'param:c3', NaN, 0)).toThrow(/not a finite number/)
  })

  test('a patch-bay glide is refused where it cannot be the param ramping', () => {
    const compile = (patch: unknown, spell: (text: string) => string = (t) => t) => {
      const path = join(dir, `${Math.random().toString(36).slice(2)}.json`)
      writeFileSync(path, spell(JSON.stringify(patch)))
      const r = spawnSync([diffcli, 'compile-kernel', path], { cwd: repoRoot })
      return { ok: r.exitCode === 0, err: r.stderr.toString() + r.stdout.toString().slice(0, 2000) }
    }
    const withDecls = (f: (decls: any[]) => void) => {
      const p = glidePatch() as any
      f(p.body.decls)
      return p
    }
    expect(compile(glidePatch()).ok).toBe(true)
    // a frequency: the phase is inc·τ, so a ramped increment sweeps it
    expect(compile(withDecls((d) => { Object.assign(d[0], { discipline: 'glide' }) })).err)
      .toContain("param 'pitch' is declared glide but input 'ph.freq' (ClockPhasor) is a phasor frequency")
    // even through an expression into the frequency input
    expect(compile(withDecls((d) => {
      Object.assign(d[0], { discipline: 'glide' })
      d[3].inputs.freq = { op: 'mul', args: [{ op: 'param', name: 'pitch' }, 2] }
    })).err).toContain('is a phasor frequency')
    // an integer param is written raw
    expect(compile(withDecls((d) => { Object.assign(d[1], { type: 'int32', frac_bits: 16 }) })).err)
      .toContain("param 'c3' is declared glide but is int32")
    // the ramp length is a positive number of seconds, and only a glide's
    expect(compile(glidePatch({ extra: { glide_dur_sec: 0 } })).err).toContain('glide_dur_sec must be a positive number')
    expect(compile(glidePatch({ extra: { glide_dur_sec: -0.01 } })).err).toContain('glide_dur_sec must be a positive number')
    expect(compile(glidePatch({ extra: { glide_dur_sec: '30ms' } })).err).toContain('glide_dur_sec must be a positive number')
    expect(compile(withDecls((d) => { Object.assign(d[0], { glide_dur_sec: 0.01 }) })).err)
      .toContain("glide_dur_sec is the ramp length of a glide; it declares discipline 'raw'")
    // the companions are the host's
    expect(compile(withDecls((d) => { d[4].inputs.c7 = { op: 'param', name: 'c3#v1' } })).err)
      .toContain("reads its glide companion 'c3#v1'")
    expect(compile(withDecls((d) => { d.unshift({ op: 'paramDecl', name: 'c3#t0', value: 0 }) })).err)
      .toContain("its glide companion 'c3#t0' is also declared as a param")
    // an array literal lifts the wire into its own program, out of reach
    expect(compile(withDecls((d) => {
      d[4].inputs.c7 = { op: 'index', args: [[{ op: 'param', name: 'c3' }, 0.5], 0] }
    })).err).toContain('reads it through a wire with an array literal')
    // two spellings of one ramp length are one discipline (JSON.stringify
    // writes 0.03; the second declaration is respelled in the text)
    expect(compile(withDecls((d) => {
      d.splice(3, 0, { op: 'paramDecl', name: 'c3', value: 0.2, discipline: 'glide', glide_dur_sec: 'DUR' })
    }), (t) => t.replace('"DUR"', '0.030')).ok).toBe(true)
    expect(compile(withDecls((d) => {
      d.splice(3, 0, { op: 'paramDecl', name: 'c3', value: 0.2, discipline: 'glide', glide_dur_sec: 'DUR' })
    }), (t) => t.replace('"DUR"', '3e-2')).ok).toBe(true)
    // two declarations that disagree on the ramp
    expect(compile(withDecls((d) => {
      d.splice(3, 0, { op: 'paramDecl', name: 'c3', value: 0.2, discipline: 'glide', glide_dur_sec: 0.05 })
    })).err).toContain('declared twice with different disciplines (glide over 0.03 s, then glide over 0.05 s)')
    // a glided param nothing reads is raw until wired: no companions
    const unread = withDecls((d) => { d[4].inputs.c3 = 0.2 })
    expect(compile(unread).ok).toBe(true)
  })
})
