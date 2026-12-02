# web/

Browser backend — a **precompiled-patch player**. The browser fetches a
`.wasm` kernel + a small manifest and instantiates it; it runs no compiler
and no codegen. There is one codegen in the whole project (Lean's
`EmitLlvm`); the browser consumes the *same* LLVM IR the native JIT runs,
lowered to wasm32 in-process by the same LLVM (`diffcli compile-wasm`).

The web backend is held to sample-for-sample equivalence with the JIT. See
the `tests/web/` suites.

## The boundary: `.wasm` + manifest

Per patch, the build emits two artifacts the browser fetches:

- `<slug>.wasm` — a complete wasm32 module exporting `tropical_kernel` (the
  port: one pointer per input — `tau`, then the params — and one for the
  output, over a static 128-frame block), `__heap_base` and
  `tropical_kernel_float_bits` (the module's float format), importing
  `env.memory` and `env.round`. Produced by `diffcli compile-wasm --frames
  128` (engine LLVM + lld, in-process — no `wasm-ld` on PATH, no toolchain).
- `<slug>.manifest.json` — the kernel's type, `tropical_kernel_1`
  (`design/typed-kernel.md`): `tau:i64q16[128]`, one scalar param per
  `param:` slot with its default and write discipline (`f64` unless it
  declares an integer word, `f32` in a `--float f32` artifact), and
  `out:f64[128, C]` (`i32` for an `int32` program output, `f32` at
  `--float f32`). Produced by `diffcli
  compile-kernel --frames 128` (`--rate R` or `--rate=R`, on both verbs,
  compiles for another rate; the default is 44.1 kHz; an unknown flag or a
  bad value is an error). The compiler's plan is nested inside for its own
  gates; the runtime reads only its `param_disciplines`, to refuse a
  binary32 artifact that pairs `f32` with a non-raw discipline.

## Layout

```
web/
  runtime/             The extractable runtime package (→ @tropical/runtime-wasm)
    manifest.ts          KernelManifest — the consumption contract
    layout.ts            computeLayout: KernelManifest → linear-memory regions
    kernel.ts            WasmKernel: instantiate + render/renderInto(f64) + renderAt(τ words) + seek + process(f32+fade) + setParam/getParam
    params.ts            ParamWriter: live param writes under raw/anchor/glide disciplines
    index.ts             public surface
  patches/             Source demo patches (tropical_program_2 JSON or PatchGraph) + manifest.json
  build_patches.ts     Per patch: diffcli compile-wasm → <slug>.wasm, diffcli compile-kernel
                       → <slug>.manifest.json, into web/dist/patches/ + index.json
  build.ts             Full demo bundle: build patches, bundle worklet + worker + app, copy html
  dev.ts               Plain static server (no COOP/COEP — there's no SharedArrayBuffer)
  host/                Main thread
    context.ts           startHost: AudioContext at the kernels' rate + worklet node + renderer Worker; loadPatch / fade
  worker/              Render-ahead thread
    render_ahead.ts      RenderAhead: the kernel, the splice, the lookahead (no Worker API; tested in virtual time)
    renderer.ts          the Worker shell around it
    curve.ts             one cycle of an output channel via renderAt, from its clock's phase 0 (raw or anchored), glides at their targets, for the page's curve display
  worklet/             Audio thread
    processor.ts         AudioWorkletProcessor: copies queued chunks out; underrun concealment
  site/                Browser UI
    app.ts               the page: intro, patch list (featured first), play/stop, knobs, the curves with drag handles
    controls.ts          KnobBank (the one knob write path), handle placement on a spline, plot ↔ value (no DOM; tested)
    index.html
```

`build_patches.ts` takes `TROPICAL_DIFFCLI=<path>` to use a prebuilt `diffcli`
(e.g. from a worktree with no Lean build). A source patch is either a
`tropical_program_2` patch or a playground graph — a flat PatchGraph
(`{"nodes":[…],"out":…,"taps":[…]}`) or a v3 hierarchy document
(`{"version":3,"definitions":[…],"scene":…}`): `diffcli compile-wasm` /
`compile-kernel` detect the shape (`Playground.isGraphDocument`, or
`--graph`) and compile a graph
through `Playground.compilePlan` and the typed stage-0 split, as
`render-graph` does. Channel 0 is the graph's `out`; each named tap is a
further channel. A `tropical_program_2` patch makes a tap the same way: a
further `dac.out` assign with a `channel`.

**Audio channels and taps.** A tap is an observation channel, never sound.
The kernel type names its channels (`out.channels`, e.g.
`__root__.tap:cutoff`) but does not mark which are sound, so the patch's
`manifest.json` entry declares `audio`, the kernel channels that are sound
in host order, and `build_patches.ts` fails on a kernel with more than one
channel that does not declare them (a one-channel kernel is `[0]`). The
player sends only those to the worklet (`WasmKernel.process(outputs, n,
channels)`); one audio channel plays on every speaker. The safe default
holds below the build too: `RenderAhead.adopt` and `startHost`'s
`loadPatch` refuse a multichannel kernel without its list (a stale
`index.json`, another consumer of the runtime). Low-level `process` with no
list still plays every channel. A display may still
draw a tap: that is what taps are for. Carrying the distinction in the
kernel type (a role per output channel, set by the compiler, which knows
which assigns are taps) would remove the declaration; it is a core gap, not
built.

`web/runtime/` depends **only** on `KernelManifest` (`tropical_kernel_1`) —
nothing from the compiler. It is a self-contained consumer of tropical's
artifact contract, ready to extract to its own package once a second consumer
(an Electron app, a hosted player) appears. The forcing function is the
dependency edge, not the repo boundary.

## Where this fits in the bigger pipeline

```
build host (Lean + LLVM + lld)              browser
  diffcli compile-wasm <patch>   →           fetch /patches/<slug>.wasm
  diffcli compile-kernel <patch>              fetch /patches/<slug>.manifest.json
    (Lean EmitLlvm → wasm32 TargetMachine     → WasmKernel.instantiate(wasm, manifest)
     → lld::wasm::link, in-process)             in the renderer Worker
  → <slug>.wasm + <slug>.manifest.json        → kernel.process, ~250 ms ahead
  written to web/dist/patches/                → chunks → AudioWorkletNode → speakers
```

`web/build_patches.ts` shells `diffcli` over the source patches; the browser
runs only the runtime package. Requires libtropical_wasm (the toolchain
library only `diffcli` links) built with `TROPICAL_WASM_EMIT` (`make build`
enables it; needs `brew install lld`).

## Player, not instrument

The demo plays precompiled patches: **no live recompile, no SharedArrayBuffer
params.** Recompiling on a topology edit is a native authoring operation
(MCP tools, Reversible, the Electron playground); even there the swap
carries only the sample index and every slot reseeds from the new plan, so
continuity across a structural edit is currently unsupported. A smoothstep
fade (`beginFadeIn`/`beginFadeOut`) is the only envelope, to avoid
start/stop clicks.

**Knobs.** A patch's `manifest.json` entry may list `knobs` — each a
`param:` slot (named without the prefix) with a slider range. The page shows
a slider per knob; a move posts `{type:'param'}` to the renderer, which applies
it at the next splice (see below) through `ParamWriter`
(`runtime/params.ts`) under the discipline the kernel manifest declares
(`design/host-param-dispatch.md`): `raw` writes the value; `anchor` and
`anchor_clock` bump the `#phase` companion by the phase jump `Δinc·C` so a
re-pitch is continuous at any τ (`C` is the frame clock for `anchor`, the
master clock for `anchor_clock`, which playground knobs declare); `glide`
re-anchors a closed-form smoothstep ramp of τ at the write frame, so the
value moves from wherever it is (mid-ramp included) to the target over
`glide_dur_sec`. A glided param has no input of its own; its discipline
rides on its target companion `param:<name>#v1` and names the param as
`base` (`controlPort` finds it, and its `default` seeds the slider).
Companions and `velocity` are refused by name at the write; an unknown
discipline, a bad `clock` or a malformed glide is refused when the writer
is built. A playable knob is a `knob` node (raw, or anchor when it feeds a
freq inlet), a playground knob a vocabulary glides, or in a
`tropical_program_2` patch a `paramDecl`: raw, `"discipline": "anchor"`
when it is wired bare into a `ClockPhasor.freq` whose `clk` is τ, or
`"discipline": "glide"` (with `glide_dur_sec`) on anything but a frequency
(host-param-dispatch.md, "Patch-bay params"). A raw write
to a frequency is discontinuous: a clock's phase is `inc·τ`, so the write
re-evaluates the whole past under the new frequency and moves the phase by
`Δinc·τ`. At τ a minute in, one slider step of `spline-voice`'s 2 Hz pulse
rate moves the envelope by about 0.64 of a cycle, to an effectively
arbitrary point. An anchored write moves the phasor's `#phase` offset by
that jump instead, so the phase is continuous. The shipped spline patches
anchor their frequency knobs (`pitch`, the pulse `rate`, the `lfo` rate):
each is wired bare into a `ClockPhasor.freq` on τ with its `offset`
unwired, which is the precondition the compiler checks. A move of one is
continuous at any τ: the sample at the splice is bit for bit the one the
patch would have played there unmoved (the phase is continuous; the new
frequency starts at the next sample). `render_ahead.test.ts` gates that,
mid-playout and ten hours in, and also measures the largest step within 256
frames of the splice against the largest step the patch takes outside that
window (before it at the old value, after it at the new one): anchored it
is at most 1× (0.72–0.99× over sixteen writes); the same patches with the
knobs raw reach 2.5–28× at some value of each knob. Their control points,
`width`, `depth` and `level` glide over 30 ms: a slider sends about 60
writes a second, one every ~17 ms, so a ramp of two event intervals is
still moving when the next write re-anchors it and a drag becomes one
continuous sweep, where a ramp shorter than the interval (the playground's
5 ms) leaves a softened 60 Hz staircase. 30 ms keeps the knob immediate
(half the move lands within 15 ms, on top of the splice margin), and a
1323-sample smoothstep keeps a move's transient down in the tens of Hz,
far under the pitch. A raw write steps the output by the change at the
current phase: a 60-per-second burst of random control-point writes on
`spline-voice` steps 5.3× the patch's own largest step raw, and 0.64×
glided (`render_ahead.test.ts`). A glide costs the kernel its τ-invariance
for that param (the spline's control points are re-read per sample), about
2× the raw kernel's render cost: still about 0.2% of real time.
`spline-mod` glides its control points `c0…c7` and `level` the same way
(30 ms; its LFO's morph route reads the glided value through an `add`,
which a glide allows). Its other knobs are raw: the compiler refuses an
anchor on its frequency knobs (`pitch`, `ratio`, `lfo`, `rate`: the LFO
and pulse clocks read the hold `select`, not τ, and `pitch` also feeds
`pitch · ratio`), so moving one clicks by `Δinc·τ`; `morph`, `pd` and `pm`
stay raw f64 because the display's `base` sets them; `width` steps by its
own change. Their
displays follow the anchored clocks by reading the `#phase` companion
("The curve display", below). `build_patches.ts` fails the build on a knob that names no
param or a discipline the player cannot write. Writes are messages, so the
demo still needs no COOP/COEP and deploys as plain static files.

**The page.** A `manifest.json` entry's `description` is a sentence or two
in plain language; `details`, the implementation, is shown collapsed under
"How it works". `featured: true` puts a patch in the row of buttons at the
top; the rest are under "More" (they still build and are still gated:
tests read the manifest by slug). `build_patches.ts` copies both into
`index.json`, with `wasmBytes`, the module's size, which the page shows.
The page's intro text is a draft for the owner to rewrite. Switching
patches while playing loads the new one into the running host; the URL
hash names the patch. An inline icon in `index.html` keeps the browser
from asking for `/favicon.ico`.

## Linear-memory layout

The kernel takes one pointer per input and one for the output; everything
else lives inside the function. The host owns one imported
`WebAssembly.Memory` and places each region above the module's
`__heap_base` (`runtime/layout.ts`):

```
__heap_base
  tau       i64[frames]              — the Q48.16 clock of each frame
  params    one 8-byte cell per param input, port order (an f64, or an f32,
            i32 or i64 word at its low address)
  output    f64, f32 or i32 [frames * channels]   — frame-major
```

`WasmKernel.render(n)` fills tau and calls the kernel once per static block,
chunking a longer window over the same closed form, and returns a copy of
the output as f64, an `f32` or `i32` output widened exactly (what the
WASM≡JIT gate compares); `process(out, n)`
applies the fade and downcasts to the f32 worklet buffer.

`renderAt(taus)` evaluates the kernel at caller-chosen clock values: each
entry of the `BigInt64Array` is the port's own Q48.16 word, passed through
unchanged, one output frame per τ, in any order or spacing. A fractional
frame is exact to 2⁻¹⁶ of a frame and the value is `f(τ)` itself, not an
interpolation. At whole frames (`n << 16`) it is `render` bit for bit. It
does not move the frame counter or apply the fade. `tauOfFrame(x)` gives the
word for a frame `x` and refuses one that is not a multiple of 2⁻¹⁶ below
2³⁷ (build a larger word as a BigInt).

## Render-ahead and underrun concealment

The kernel is a pure function of τ under its current params (companions
included), so nothing forces it to run just in time
on the audio thread. A dedicated Worker (`worker/renderer.ts`) owns it and
keeps `lookaheadMs` (250) of output queued ahead of the worklet's playhead;
the worklet only copies chunks out, one render quantum at a time. The host
hands the two a MessageChannel, so chunks (transferred, never shared — still
no SharedArrayBuffer, no COOP/COEP) and playhead reports skip the main
thread. The AudioContext asks for `latencyHint: 'playback'`.

**The rate.** A kernel frame is a context frame: nothing in the player
resamples, so a kernel must play at the rate it was compiled for. The host
opens its AudioContext at that rate (`startHost`'s `sampleRate`; the page
passes the patch index's `rate`, which `build_patches.ts` copies from the
kernel manifest), and the browser resamples the context's output to the
device. Pitch and tempo are then the kernel's on any hardware: 220 Hz is
220 Hz on a 48 kHz device. A browser that ignores the rate asked for gives a
context at the device's rate; the host plays anyway, at `rate / kernel
rate` of the kernel's pitch and tempo (`pitchRatio`), and the page says so
in its status line (the factor and the cents), rather than not play at
all. Nothing else depends on the two rates matching: knob writes and the
display work in kernel frames, which are context frames either way. The
page reopens the context when the next patch's rate differs from the one it
asked for (a Stop meanwhile wins: a stale Play gives up). The other
way, compiling each patch at the context's rate (`--rate`), would need an
artifact per device rate (44.1, 48, 88.2, 96 kHz and more) and a refusal for
any rate not built; a resampler in the player would cost the kernel's
sample-exactness at the splice.

A control never edits the queued past. It lands at a *splice* frame
`marginMs` past the playhead (25 ms, or the context's `baseLatency` plus 5
if that is longer: the audio thread runs a device buffer of quanta back to
back); the epoch bumps and the renderer
re-renders the future from there. The worklet keeps its frames in a ring
indexed by frame; a chunk of a newer epoch overwrites the frames it covers,
and an older epoch's frames past it stay as a fallback — valid audio under
the previous knob values — until the renderer gets there. Knob latency is
the margin plus the device latency; stall tolerance is the lookahead. A knob
write at the splice is exactly an in-place write at that frame, so the
anchor discipline is continuous there. Anywhere else epochs meet they are
not continuous: a chunk that lands on frames already playing (a late
splice) crossfades from what was queued, and any other seam (the newest
epoch running into an older one, or the renderer resuming past older frames
after a stall) dips, fading out to the seam and back in.

Each knob move throws away what was rendered past its splice, so while
knobs move the renderer stays only as far ahead as keeps that re-rendering
within `controlBudget` (half a core) at a slider's ~60 events/s, from the
kernel's measured cost. Patches cheaper than ~3% of real time keep the full
lookahead; `spectral-filter-fm` (~4.5%) drops to about 180 ms. A patch swap
is a splice: the old patch fades out from the splice frame, and the new one
starts after it at τ = 0, fading in. Fades are functions of the frame
(`beginFadeIn(at)`), so a re-render repeats them exactly.

Underrun concealment: if the ring still runs dry, the worklet fades out
over a reserve of real frames (one quantum) instead of stepping to zero. It
resumes at the playhead, the wall-clock τ, not where playback stalled, and
fades back in. Native Metal does the same thing with tiles: its callback
copies prepared, epoch-tagged tiles (`design/trust-boundary.md`,
`METAL_CALLBACK_CONSUMES_PREPARED_EPOCHS`). Not built yet: when the
renderer cannot keep up at all, the measured cost is the hook for degrading
gracefully, by lowering a live cost knob such as a spectral family's
`partials`.

A visual that wants to sync to the audio must use the worklet's playhead
(the played frame), not the renderer's frame, which runs ahead by up to the
lookahead. The curve display (below) starts at the renderer's estimate of
the playhead: the last report advanced by the time since.

| Message | Path | Effect |
|---------|------|--------|
| `{type:'load', wasm, manifest, audio}` | host → renderer | instantiate; splice in after the current patch fades out; play only the `audio` channels (a multichannel kernel without them is refused; a kernel compiled for another rate than the context's plays off pitch by the ratio) |
| `{type:'param', name, value}` | host → renderer | write at the next splice |
| `{type:'fadeIn'}` / `{type:'fadeOut'}` | host → renderer | envelope from the next splice |
| `{type:'display', displays, points, generation}` | host → renderer | draw one cycle of each listed channel; `[]` stops |
| `{type:'curve', generation, index, layer, cycle, tau0, freq, data}` | renderer → host | display `index`'s points over clock cycle `cycle`, from clock word `tau0`; `layer` is `base` for the display's reference curve, else `curve`; the host drops a curve of an older generation |
| `{type:'chunk', epoch, start, data}` | renderer → worklet | planar f32 frames from `start`; a newer epoch overwrites the frames it covers, an older one is dropped |
| `{type:'playhead', frame}` | worklet → renderer | the next frame the worklet will play, every 4 quanta |
| `{type:'mute'}` | host → worklet | a short local fade before the host closes the context |

We post raw wasm *bytes* and the renderer compiles them. (When the worklet
rendered, bytes were forced: Chrome silently drops worklet messages
containing a `WebAssembly.Module`.)

## The curve display

A patch's `manifest.json` entry may declare `displays`, each `{channel,
freq | freqParam, label}`: draw one cycle of output `channel` (usually a
tap) over a clock of frequency `freq`, fixed or the current value of a
param. The page sends the list to the renderer (`{type:'display'}`), which
evaluates each curve with `renderAt` at 512 τ values (`worker/curve.ts`)
under the newest spliced param inputs, and posts the points back
(`{type:'curve'}`). For a raw or anchored knob that is its newest value.

**Targets, not ramps.** A glided knob is a ramp of τ that starts at its
newest splice, and the curve's cycle (the one containing the playhead) lies
before that splice, where the ramp clamps to its start: evaluated as is,
the curve would draw the value at the splice and trail a drag by the
margin. So `displayCurve` evaluates every glide at its end: for the
evaluation each glide's start companion `#v0` takes its target `#v1`
(`glideTargets`), which makes the ramp `v1` exactly at every τ, and
`withParams` puts every value back afterwards in reverse order, also when
the evaluation throws (the same write-and-restore as the hold, below). The
renderer is one thread and the evaluation is one synchronous call, so no
chunk is ever rendered under the temporary values. The curve is then the
kernel at rest at the knobs' newest values, bit for bit
(`spline_handles.test.ts`); the sound reaches those values one ramp
(`glide_dur_sec`) after the splice, to within an ulp (the ramp ends at
`v0 + (v1 − v0)`, host-param-dispatch.md, `glide`).

**Reference curve.** A display may declare `base`, raw f64 params and
values (`{"morph": 0, "pd": 0, "pm": 0}`): the renderer also evaluates the
cycle with those set, by the same write-and-restore, and posts it as layer
`base`. The display's clock is read under the same values, so an override
of its own `freqParam` moves the clock with it; `build_patches.ts` refuses
a companion name (`#…`), a glided or non-f64 param, and the hold. `spline-mod` uses it for the shape its control points make with
every route off, drawn dashed under the modulated wave.

**Drag handles** (`site/controls.ts`, drawn by `app.ts`). A display may
declare `controls: {basis, params, clip?, modulated?, range?}`: the
spline's control points, each a knob. The page draws a handle per point
and a drag sets that knob through `KnobBank.set`, the one path the sliders
also use (it posts `{type:'param'}`), so a drag is a spliced write under
the param's discipline like any slider move; every shipped control point
glides (30 ms), `spline-mod`'s included. A drag (`HandleDrag`) writes
nothing when grabbed: the value moves by the pointer's travel from the
grab, so a tap a few pixels off a dot changes nothing. It writes at most
once per animation frame while the pointer moves, writes the last move on
release (a flick lands), drops it on a cancel, and keeps the bank, param
and plot of the grab. The handles come from the knob values, never from
the curve; the kernel stays the source of the curve. Placement follows
`design/spline.md`: segment `i` reads `c[i−1] … c[i+2]`, so at knot `i`
(phase `i/K`) Catmull-Rom is `c[i]` and the B-spline
`(c[i−1] + 4c[i] + c[i+1]) / 6`; point `i` sits at phase `i/K`, on the
curve for `catmull-rom` and as a vertex of a control polygon for
`b-spline`. Read through a `PhaseClip` of width `clip`, it sits at
`clip·i/K`. Point 0 is drawn again at the end of the spline's cycle. For a
`modulated` spline the handles are the knobs' base values (`spline-mod`'s
morph route moves `c1 c3 c5 c7` around them), on the `base` curve, not on
the drawn one. `range` is the plot's least half-height; the vertical scale
holds still while a handle is dragged. The build checks that each point and
the clip are knobs, but not that they are the displayed spline's inputs or
that `basis` and `clip` match how the channel reads them. Sliders for the
control points sit in a collapsed section; the other knobs stay up front.

The page only draws curves. `build_patches.ts` fails the build on a display
whose channel or param the kernel does not have.

- **Which cycle.** The clock is read by the stdlib phasor law, the one the
  anchor discipline also uses: `inc = trunc(f·2³²/rate)`, phase
  `⌊inc·τ/2¹⁶⌋ + off mod 2³²` (a `ClockPhasor` on τ). For a fixed `freq`
  or a raw `freqParam` the offset `off` is 0. For an `anchor` `freqParam`
  it is the param's `#phase` companion, `trunc(φ·2³²)`, read from the
  kernel's own cell (`displayClock`): every anchored write moves it, and the
  compiler guarantees that the param is read only bare, by inputs that
  declare an `anchor` (the stdlib's `ClockPhasor.freq`) whose clock is τ and
  whose phase input is that companion (host-param-dispatch.md, "Patch-bay
  params"). An exported type can declare an `anchor` too, when its inner
  phasor's phase and clock are exposed; the display assumes the declared
  phase law, which is `ClockPhasor`'s. So after an anchored re-pitch the curve still starts at the
  clock's phase 0 and draws the same shape. This is the host's copy of the
  law, so a clock on another law is drawn rotated or stretched:
  `build_patches.ts` refuses a `freqParam` whose discipline is neither raw
  nor `anchor` (an `anchor_clock` one runs on the master clock, which the
  display does not model). A raw `freqParam` must drive a `ClockPhasor` on
  τ with offset 0; the build cannot check that, as it cannot check that the
  displayed channel depends on that clock alone. In a binary32 artifact the
  kernel's increment can differ from the host's by one and the picture
  slowly drifts. The kernel-sourced alternative is to tap the clock's phase
  as a channel and pick phase 0 from kernel output; not built. The curve is the cycle
  that contains the renderer's estimate of the playhead, from its phase 0:
  point `j` is the first clock word at or after phase `cycle + j/512`, so
  its phase is exact to within one word's advance (`inc/2¹⁶` phase units,
  about 2⁻²³ of a cycle at 220 Hz). With an offset, the first cycle's
  phase 0 can fall before τ = 0; its words are then negative, which the
  kernel evaluates like any other. Two redraws within one cycle are the
  same curve bit for bit, and a later cycle differs only by that grid
  offset, so the picture holds still under fixed knobs.
- **When.** The playhead estimate is the worklet's next frame, from its last
  report advanced by the time since. Raw and anchored knob values are the
  newest spliced, so the picture leads what is heard by the knob margin plus
  the device latency; a glided knob is drawn at its target, which the sound
  reaches one ramp (`glide_dur_sec`) after that, to within an ulp (above).
- **What a tap shows.** `spline-voice` taps the wave and the envelope, and
  `spline-tremolo` the wave at audio rate and the same wave at LFO rate;
  each curve depends only on its own clock, so one cycle of it is the shape
  itself. Drawing the audible `vca.out` instead would not be: a patch has
  one τ, so sweeping τ across a cycle also advances every other clock by
  the same span of time. Across one 220 Hz cycle of `spline-voice`'s output
  the envelope changes its peak by up to 29% at the defaults (85% at pitch
  55), and a short pulse can be shorter than the cycle.
- **Held modulators.** A patch can draw "the output's shape at τ₀,
  modulators frozen" with no port change. Its modulator clocks read
  `clk: select(hold > −2⁶¹, toInt(hold), clock)` from a float param `hold`
  whose default is −2⁶² (`HOLD_ABOVE` and `HOLD_OFF` in `curve.ts`), and
  the display names it: `{…, "hold": "hold_tau"}`. The curve
  (`displayCurve`, the renderer's path) writes the clock word of its first
  point there, evaluates its cycle, and restores the param, also when the
  evaluation throws. The word is an integer-valued f64, exact below 2⁵³
  (frame 2³⁷); `holdWord` refuses any other, so a held word always lies
  above −2⁶¹ and is never read as "not held", including a negative one
  (an anchored clock's offset can put the first point before τ = 0). Both
  bounds are powers of two, exact in binary64 and binary32. The audio-rate
  clocks still read τ, so the sweep covers the audible cycle while the
  held clocks stay at τ₀; the first point is the sound at τ₀ bit for bit.
  The kernel is pure and the write is undone before the next chunk, so the
  audio does not see it. `spline-mod` holds its LFO and its envelope: at
  30 ms in, its unheld wave sweep differs from the held one by up to 0.12
  (`spline_mod.test.ts`). Its PM modulator reads τ and is not held, which
  is right at an integer `ratio` (it repeats every wave cycle); at any other
  ratio its phase against the wave differs from cycle to cycle, so the held
  curve changes from one round to the next. The `select` costs nothing
  measurable. The patch has to wire every modulator clock to the param and
  nothing checks that it did; a clock it missed is drawn swept.
  `build_patches.ts` requires the param to be a raw f64 that is not a knob.
  Limits: the param is a float because Metal binds params as f32 slots and
  refuses an `int` one, and because the core typed-kernel gate
  (`Tropicaltest/KernelType.lean`) still expects every corpus param to be
  f64. In a `--float f32` artifact the held word is exact only below 2²⁴,
  under 256 frames. A clock whose `clk` is a `select` cannot take the
  `anchor` discipline, which holds on the sample clock only, so a held
  modulator's rate is raw. A clock spelling the compiler knows (say
  `{op:'clock', held:true}`), lowered to the same `select` on a hidden
  port word, would lift these: nothing to wire by hand, an anchor check
  that can treat it as the sample clock, and a word bound as an integer.
- **Cost.** A curve is 512 kernel frames. At most one round of curves runs
  per 33 ms; a knob write marks the curves stale and is coalesced into the
  next round; no round runs while the renderer is behind its lookahead, and
  none while a load is pending (so an old kernel is never drawn under a new
  patch); a failed load drops the new patch's displays, and each display
  list is a generation, so a curve still in flight from the previous list
  is dropped by the host. Two curves at 30 rounds a second evaluate about
  0.7× real time of kernel frames; the per-chunk cost table in
  `render_ahead.test.ts` also times one curve, and a spline patch's curve
  costs two to four times its 512-frame render chunk (`spline-voice`:
  about 120 µs against 30): still negligible. It is not counted in
  `controlBudget`. Measured 2026-12-02 at b191004, after the spline
  patches' glides (#275, #276), on Apple Silicon: `spline-tremolo`'s
  curves cost about 45 µs each and `spline-voice`'s 110–130 µs (0.3% and
  0.7% of a core for two at 30 rounds a second); `spline-mod`'s three cost 70–80 µs each, plus its
  wave's reference curve (`base`), a fourth, so about 0.9% of a core at 30
  rounds a second; a patch as heavy as `spectral-filter-fm` (about 555 µs
  a curve) declares no display.

## Known issues

- The browser resamples. The context runs at the kernel's rate (44.1 kHz
  for every shipped patch) and the browser converts its output to the
  device's rate, so on 48 kHz hardware the sound passes through the
  browser's resampler: its quality, latency and CPU are the browser's, and
  not measured here. Before, the context ran at the device's rate and a
  44.1 kHz kernel played 8.8% sharp and fast on 48 kHz hardware
  (`host_rate.test.ts` measures both). A browser that ignores
  `AudioContextOptions.sampleRate` still plays it that way, with a notice.
- Taps outside the player. The spline patches are 3-channel programs (audio
  plus two taps) and `spectral-filter-fm` is 2-channel (audio plus a tap).
  Only the player knows which channels are sound, from `audio`. The native
  DAC (`engine/dac/TropicalDAC.hpp`, read, not run) maps plan channel `c` to
  device channel `c` (a mono plan upmixes): MCP `start_audio` opens 2
  channels by default, so `spectral-filter-fm` loaded there would play its
  cutoff tap on the right channel, and a 3-channel spline patch is refused
  when the stream opens ("requires 3 device output channels") or plays
  silence if swapped into a running stereo stream; with 3 or more device
  channels the taps go to channels 1 and 2. Same core gap as above: the
  kernel type does not carry audio-vs-tap.

## Equivalence gates

The `tests/web/` suites for the wasm path and the player. The first three
compare the kernel's output against the JIT (`WasmKernel.render` vs
`diffcli render-bytes` or `render-graph`):

- `wasm_vs_jit.test.ts` — current closed-form oscillator, nonlinear, and
  operation-coverage patches, with `int32`, typed-param and `--float f32`
  cases, compiled by `diffcli compile-wasm` vs the JIT.
  The former array/writeback-shaped program is now a refusal case proving
  `programDecl` cannot reintroduce retired state. The executable cases are the
  *same IR* through two LLVM targets, so agreement mainly guards target-specific
  FP divergence.
- `web_plans_vs_jit.test.ts` — every shipped `web/dist/patches/<slug>.wasm` +
  manifest vs the JIT. If this passes, any browser bug is in the host/worklet
  glue, not codegen. The oracle renders every channel (patches by
  `render-bytes --all-channels`, graphs by `render-graph --all-channels`) and
  must carry exactly the artifact's channel count.
- `graph_wasm_vs_jit.test.ts` — small PatchGraphs (a swept flanger with taps; a
  modal bank whose coefficients hoist to the stage-0 prologue; signal-driven
  controls on every inlet) through `compile-wasm` vs `render-graph`, plus the
  unsplit (`TROPICAL_STAGE0=0`) bank kernel against the split one, the
  spectral kinds (`harmonic`, `envelope`: wasm ≡ JIT at τ = 0 and ten hours
  in, split ≡ unsplit bitwise, and harmonic → envelope ≡ the
  `SpectralLowpassSaw` fixture bitwise), a v3
  hierarchy document against its flat expansion, the τ-invariant-cone cost
  gate per inlet, and `--rate` (a 48 kHz kernel plays its pitch at 48 kHz).
- `render_ahead.test.ts` — the player's audio clock in virtual time
  (`playout_sim.ts`: a polyfilled `AudioWorkletProcessor`, a device FIFO, a
  stallable renderer; no device, no browser) on shipped kernels, old
  direct-render processor against render-ahead under one seeded stall
  schedule: zero-filled quanta, the largest step against the patch's own, a
  sustained overload resuming at the wall-clock τ, ahead ≡ in place sample for
  sample, a knob splice ≡ an in-place write at its frame (also a spline
  control point and a `PhaseClip` width on `spline-voice`), no tap channel
  reaching a host channel (`spectral-filter-fm`'s cutoff tap; both
  speakers play its one audio channel), late splices, patch swaps, and each
  shipped patch's per-chunk render and per-curve cost. The spline patches'
  frequency knobs (`pitch`, `rate`, `lfo`), each moved to four values
  mid-playout (τ ≈ 10 s) and written in place ten hours in: anchored, the
  sample at the splice is bit for bit the unmoved one (the primary gate),
  and the largest step within 256 frames of the splice is at most the
  largest step outside that window; the same patches with the knobs raw
  (compiled from the source with the disciplines removed) exceed 1.5× at
  some value of each knob (a raw jump's size depends on where the phase
  lands); and a 60-per-second
  burst of control-point writes on `spline-voice`, glided against the same
  patch compiled raw, against the patch's own largest step.
- `spline_mod.test.ts` — the shipped `spline-mod`: wasm ≡ JIT on all four
  channels at τ = 0 and ten hours in; every route (LFO → four control
  points, envelope → `PhaseClip` width, B-spline → integer phase) equals an
  f64 model of the patch built from τ alone; the wave at knot 1 is
  `c1 + morph · lfo(τ)` against the kernel's own LFO tap and swings over an
  LFO cycle; the held curve, drawn from the shipped display entry through
  `displayCurve`, is the model with the LFO and the envelope frozen at τ₀;
  `hold_tau` is restored after it (also when `renderAt` throws), leaving
  `render` a fresh kernel's; a negative word (an anchored offset before
  τ = 0) is held, not swept; `holdWord` refuses a word it cannot hold. The
  control points and `level` are glided; the model reads each at its
  target `#v1`, which the ramp equals at rest.
- `render_at.test.ts` — `renderAt` on a two-channel kernel: one period of
  two spline oscillators (Catmull-Rom, K = 12; B-spline, K = 5) at 1000
  fractional-frame τ values equals the f64 reference spline at each τ's
  exact integer phase within 1e-12, at τ = 0 and ten hours in; at whole
  frames it is `render` bit for bit (also on the shipped `spline-voice`).
  The display path: `cycleCurve` is `renderAt` on its τ grid bit for bit,
  starts at phase 0 of the cycle containing the frame, closes, redraws the
  same curve within a cycle, and follows a param write. On the shipped
  spline patches, after anchored writes ten hours in (directly, and spliced
  through `RenderAhead`), each display starts at its clock's offset phase 0
  (the wave equals the reference spline at each point's exact phase) and
  draws the shape it drew before, which the offset-0 reading does not;
  redraws within a cycle are identical and a later cycle the same shape.
- `host_rate.test.ts` — the rate: `startHost` on a stand-in 48 kHz
  `AudioContext` opens the context at the kernels' 44.1 kHz; a browser that
  ignores the rate still plays, at 48 kHz, and `pitchRatio` reports
  48000/44100. Through render-ahead in virtual time `spline-voice` plays
  220 Hz and a 2 Hz pulse at its own rate, and 8.8% sharp and fast at a
  48 kHz context (before this change, and the fallback now); a `--rate
  48000` kernel plays 220 Hz at 48 kHz; every index entry carries its
  kernel's rate.
- `runtime_params.test.ts` — `ParamWriter`: an anchored re-pitch ten hours in
  is continuous and plays the new pitch (a raw one jumps); companions and
  unimplemented disciplines are refused. Glide: a patch whose output is the
  glided value itself (`VCA{audio: 1, cv: c3}`) takes 600 writes at 5, 30
  and 250 ms ramps from about 2⁴⁰ in, most of them mid-ramp and a quarter
  on the previous write's frame; the sample at each write's frame is the
  same before and after the write, bit for bit, and each ramp ends at its
  target within 4 ulps. That is the exactness evidence: it checks the
  writer against the kernel's own ramp, not against the writer's formula.
  Also: a glided control point at rest equals the raw kernel, and from
  `dur` after a write it is the raw kernel at the ramp's end (not before);
  a write that interrupts a ramp departs from the ramp's value at its frame
  (the companions pinned to the closed form); a glided param read where an
  integer is expected is refused by the compile, naming the param and the
  input (not the ramp's own literal); malformed glides are refused by the
  writer, and invalid patch-bay placements by the compile.
- `spline_handles.test.ts` — the page's drag handles and the display's glide
  targets, on the shipped spline patches. Placement: on `spline-voice`,
  after moving every point and the width ten hours in, the Catmull-Rom wave
  at each knot `i/K` (drawn through `displayCurve` at K points) is its
  handle's value, and the B-spline envelope at knot `w·i/K` is
  `(c[i−1] + 4c[i] + c[i+1]) / 6`, not the handle (a control polygon), and
  holds past the width; on `spline-mod` the reference curve (`base`, its
  routes at 0) passes through the handles and the heard wave does not. A
  drag, on `spline-voice` and on `spline-mod`: a handle picked on a plot,
  grabbed and moved (`HandleDrag`) is `KnobBank.set`, posted to
  `RenderAhead.setParam` and spliced as a glide (every control point and
  `level` declares one), and the curve then passes through the handle at
  its new value. `HandleDrag` on its own: a grab and a motionless release
  write nothing (a grab 20 px off the dot included); a move writes on
  flush by the travel from the grab; a flick's last move lands on release;
  nothing writes after release; cancel drops what is pending; the value is
  clamped to the knob and written to the bank of the grab. An override
  that names the display's clock param moves the clock and is put back.
  Targets: right after a write of
  `c3` and `width`, with the drawn cycle before the ramp's start or
  mid-ramp, both curves are the kernel at rest at the targets bit for bit
  (without the target logic the knot reads the old value); every param is
  restored bit for bit after a display and the audio after it is the
  audio without it; on a throw from `renderAt` everything is restored
  (inside, `#v0` held the target). Removing the target logic fails five of
  these, removing the restore five.
- `param_dispatch_conformance.test.ts` (also) — a glide on `spline-voice`
  and a write interrupting it, through the engine's C++ dispatch and through
  `ParamWriter` on the wasm kernel: identical companions bit for bit, and
  the JIT's observation render equals the wasm render mid-ramp.
- `runtime_typed_ports.test.ts` — the manifest reader and `ParamWriter` on
  `i32`/`i64` params and an `i32` output, and the refusals of what the
  reader cannot bind.
- `graph_clock.test.ts` — closed-form clock properties of the playground
  generators and the signal-time `delay` at arbitrary τ (`seek`): exact
  phasor periodicity, a negative freq playing the saw and pulse backward bit
  for bit, a zero delay time is the source bitwise, 1/65536-frame tap
  resolution at frame ≈ 2^40, and anchored re-tunes.
- `graph_defaults.test.ts` — a knob a graph node omits from `params` seeds its
  vocabulary default.
- `cli_flags.test.ts` — `tropicalc` and `diffcli` share one flag reader and one
  graph detector: a v3 document compiles through both to the plan
  `render-graph` runs, `--graph` forces the graph door, `--rate N` ≡
  `--rate=N`, and an unknown flag or a bad value is an error.
