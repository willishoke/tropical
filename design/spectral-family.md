# Spectral family and complex envelope (S2, S3)

Date: 2026-11-07. Status: §1–§7 landed in #249 and §8 in #250
(2026-11-07); §9 landed in #266 (2026-11-25). §4–§7 and §8's findings
record the state at landing.

This note covers the first two slices of the spectral plan: S2, the
partial family term, and S3, the complex spectral envelope. It records
what landed, the owner's decisions behind it, the limits, the measured
cost, and what S4 to S6 need. The plan itself is the spectral handoff
(untracked, 2026-11-04).

## 1. What landed

**The family is a term the algebra can see.** `ArrowTerm.family`
(`lean/Tropical/EmitArrow/Term.lean`) carries a `PartialFamily`
(`lean/Tropical/EmitArrow/Spectral.lean`):

- partials `k = 1..K` at `k·f0`, `f0` uniform (or at `r_k·f0` from a
  ratio column, §9);
- one phasor on the exact integer phase rail, with partial `k`'s phase
  `k·φ` taken from it;
- weights `a_k` as a coefficient table (one `Sig` per partial, constant
  or live), or as a closed form in `k`, or complex (`a_k + i·b_k`, read
  from tables of any length, so a partial carries its own phase; added
  2026-11-25 for the band-limited spline, `design/spline-spectrum.md`);
- an optional 0 Hz term `a_0`, added as `a_0·Re G(0)` (cosine families
  with the DC edge off);
- an optional phase offset (partial `k` is offset by `k·phase`, so one
  anchor keeps every partial locked);
- an optional live partial count, clamped to `K`;
- the real projection it emits: `sine` (`Im`) or `cosine` (`Re`,
  zero-phase cosines);
- soft edges at DC and Nyquist.

It lowers to one `bankSum` region. The phase is exact: with the clock's
fraction bits kept, `P ≡ (inc·⌊τ⌋ + off)·2^F + inc·frac(τ) (mod 2^(32+F))`,
and partial `k`'s Q32 phase is `⌊k·P / 2^F⌋ mod 2^32`. That is
`k·inc·τ + k·off`, floored once, at any τ, fractional τ included. The
sine and cosine come from the same fixed-point polynomial every exact
oscillator uses (`fixedSinCycSig`).

**The envelope is a term too.** `ArrowTerm.envelope law controls t`
multiplies each partial of `t` by a complex gain `G(f_k, τ)` at its own
frequency: amplitude × `|G|`, phase + `arg G`. The real projection is
taken after the gain, so the phase term is part of the sound (the
listening set measured it roughly doubling the sideband spread at fast
modulation). An `EnvelopeLaw` is a closed form. `prepare` turns the
control signals and `f0` into per-sample scalars, computed once before
the partial loop. `gain` returns `(Re G, Im G)` per partial.

The controls are signal terms evaluated in the envelope's clock context,
as `genC`'s are. Cutoff and Q can therefore be any signal: an LFO at
audio rate, another kernel's output, a knob.

`svfEnvelope` gives the named shapes, the SVF responses with
`x = f/fc` and `D = 1 − x² + j·x/Q`:

| shape | `G` |
|---|---|
| lowpass | `1/D` |
| bandpass | `(j·x/Q)/D` (unity gain at `fc`) |
| highpass | `−x²/D` |

Per partial a shape costs one multiply for `x = k·(f0/fc)` and one
division (`1/|D|²`).

**The algebra.** `normalize` distributes an envelope over `sum` (`G` is
linear) and commutes it with `scale` (`G` multiplies amplitudes, as
`scale` does). It stops above a family, which is the normal form. Two
envelopes on one family multiply. Emission refuses an envelope over
anything else: an opaque generator, a pointwise map, a product, or a
warp. The refusal names the term.

**Soft edges.** A partial fades with a smoothstep edge `t²(3 − 2t)` as
its frequency nears Nyquist (by default over the top 10% below it) or
0 Hz (by default 20 Hz). The edge is exactly 1 in band, so an in-band
partial's value is untouched bit for bit. Partials above Nyquist are not
evaluated: the region trips `min(liveCount, ⌊Nyquist/|f0|⌋)` partials,
and a skipped partial's edge weight is 0 anyway. A partial exactly on
Nyquist is evaluated, with edge weight 0.

**Fixtures and gates.**

- `lean/Tropical/Testing/SpectralFixtures.lean` holds `SpectralSaw`,
  `SpectralLowpassSaw` and `ExpCutoffLfo`. They are registered under
  `--fixtures`, so patches can instantiate them.
- `lean/Tropical/Tropicaltest/Spectral.lean` holds seven tropicaltest
  gates, the five of §4 and the two playground gates of §8;
  `tropicaltest --spectral-only` runs them alone.
- `tests/web/wasm_vs_jit.test.ts` holds two WASM≡JIT cases.
- `benchmarks/spectral/bench.ts` takes the cost measurements.

## 2. The owner's decisions (2026-11-07)

1. The family is a new `ArrowTerm` constructor lowering to `bankSum`,
   not an opaque leaf with metadata. The lesson of `90242aa` is that the
   algebra must see the family.
2. Modal keeps its place: `ModalKernelExpr` stays the LTI sub-algebra a
   bundle enters at events. `ModalMode` is not absorbed in this slice.
3. The envelope is complex, not real. Lowpass, bandpass and highpass are
   named shapes. Cutoff and Q are animated signals; the animated case is
   the main one.
4. A partial near Nyquist or 0 Hz fades with a soft edge, not a hard cut.
5. Aliasing from a sharp gain at high Q under fast modulation is
   accepted as character. There is no oversampling (see §5).

## 3. Limits

- **Uniform fundamental.** `f0` must be constant within a kernel call,
  so a partial's frequency `k·f0` is a constant the envelope can be
  evaluated at. The builder refuses an `f0` whose stage signature reads
  τ or an instance output. Program inputs are trusted: the rate-inlet
  rule (a freq inlet accepts only uniforms) belongs to the wiring layer
  (#248). Phase-modulated partials are S5.
- **No envelope under a warp.** A warp between an envelope and its
  family is refused, because the warped partial's frequency needs θ′
  (S5). A delay would be exact, but a delay and a rate-changing warp
  cannot be told apart syntactically, so both are refused. A family
  without an envelope warps freely: it is a function of its clock.
- **Envelopes reach families only.** This is the point of decision 1,
  not an accident.
- **DC from sidebands is not removed.** The soft edges act on partial
  carrier frequencies, which the algebra knows. The sidebands an
  animated envelope creates (`k·f0 ± n·fm`) are not partials the algebra
  can see, so a sideband landing on 0 Hz still carries DC. This is the
  case the listening set measured at −11 dB in `harmonic_q8`. Removing
  it exactly needs the modulation as a family, so the sideband
  frequencies are explicit; that is S4. No stateful DC blocker was
  added.
- **The uniform envelope is not folded into stage 0.** When cutoff and
  Q are uniforms, the per-sample scalars (`f0/fc`, `1/Q`) hoist to the
  coefficient kernel, but the per-partial gain still runs per sample.
  Folding it into stage-0 weights needs per-partial arrays crossing from
  the coefficient kernel, and arrays are per-sample in v1 (`Stage0`).
  Decision 3 made this optional; it is a follow-up.
- **Capacity.** `K ≤ 2^(31−F) − 1 = 32767` partials, because `k·P` must
  stay below `2^63`.
- **Guards.** Cutoff and Q are floored at 1e-9, so a zero control cannot
  divide by zero. The bandpass shape is normalized to unity gain at
  `fc`.
- **Quasi-static.** `G` is evaluated at each partial's constant
  frequency and the current τ. That is exact by definition, since the
  envelope is the primitive and there is no filter for it to fall short
  of. It is not an emulation of SVF dynamics: there is no resonant
  ringing and no smear. The listening set's spectral-vs-SVF tables show
  where the two part.

## 4. Gates and numbers

All gates run in CI, and none depends on an untracked file.

| gate | result |
|---|---|
| `family-plan-size` | 102 instructions at K = 24, 181, 1000 and 8000; operands grow only by the K-entry weight column |
| `family-old-saw` | `90242aa`'s four 24-partial saws, re-expressed as four family terms: **bit-exact** against SHA-256s of that commit's own render (`diffcli render-graph`, channels saw1–saw4, τ₀ = 0 and 1000003, 16384 samples each), and bit-exact against today's compile of the same graph (`tests/fixtures/spectral/synced-scope-90242aa.json`) |
| `envelope-oracle` | `sweep_q0.7/q4/q12` at 9 windows from fm 0.5 Hz to the last window before 40 s (fm ≈ 440 Hz). Operator NMSE −177.8 to −180.3 dB. End to end −152.3 dB worst (Q 12) |
| `envelope-residue` | LP envelope at the modal Filter's (fc, Q) ≡ `residueComposeEC` forced-mode amplitudes `a·H(iω_k)`, worst relative error 1.6e-15 over 4 settings × 12 partials |
| `envelope-algebra` | `G·(w·a + b)` normalizes to `w·(G·a) + G·b` and emits identical IDs; the generator, warp and moving-`f0` cases are refused |
| WASM ≡ JIT | `SpectralSaw` (200 partials) and `SpectralLowpassSaw` with its cutoff wired from a 220 Hz `ExpCutoffLfo`, 512 samples each, within 1e-12 |

**Why the old saw is bit-exact.** The order is preserved.
`90242aa`'s partial `n` had increment `n·inc` and offset `n·K`, written
by the host. Its sine was the same `fixedSinCycSig`, its weight a `1/n`
knob, and its mix a left fold starting from partial 1. The family
computes the same integer phase (§1), multiplies by the same doubles
(`litExact(1/k)`, an exact decimal), and folds in the same order (the
`bankSum` order theorem). The edge weight is exactly 1 in band.

**The oracle.** The reference is a Lean port of the listening set's
`sweepCutoff` and `renderSpectralDirect` (`scripts/dsp.ts`): libm
`cos`/`atan2`/`exp`/`pow`, with the partial phase in the direct form.
There are two comparisons:

- *Operator.* The reference is fed the kernel's own cutoff samples, so
  only the family and envelope arithmetic differ.
- *End to end.* The reference evaluates the cutoff law with libm. The
  kernel's cutoff is good to 4.7e-9 relative: the fixed-point sine's
  Q30 step. That needed a double-precision `exp` in the fixture
  (`expPreciseSig`). The core `expSig` is a ~1e-9 minimax fit. At 40 s
  the chirp's phase is about 1.5e4 rad, so that error alone limited end
  to end to −77 dB at Q 12.

**The phase convention.** The script's partial phase is
`2π·k·f·n/rate`. Tropical's is the integer rail,
`2π·((k·inc·n) mod 2³²)/2³²` with `inc = ⌊f·2³²/rate⌋`. The rail runs
the 110 Hz fundamental 3.6 µHz slow at 48 kHz, so partial 181 drifts
0.16 rad by 40 s. The reference uses the rail. The rail-vs-exact
difference is printed: −40 to −68 dB NMSE, growing with τ. The envelope
evaluates `G` at the authored `f0`, as the script does.

## 5. Measured cost

`bun benchmarks/spectral/bench.ts`, run from the repo root after
`make lean`. It compiles with `diffcli compile-wasm` /
`compile-kernel --fixtures`, drives the kernel through `web/runtime`
(WasmKernel, 128-frame calls) on one thread, warms up for 1 s, and takes
the best of three 10 s renders. The machine is an Apple-silicon Mac.
Bun runs JavaScriptCore; Node 26 runs V8 and loads the same runtime,
bundled.

**The kill criterion:**

- the patch is 4 voices at 55, 68.75, 82.5 and 96.25 Hz;
- each voice is its own 200-partial saw family (all 200 below the
  Nyquist edge) under a complex SVF lowpass at Q 8;
- the cutoff is 800·2^(2·sin(2π·220·τ)), an audio-rate LFO;
- the rate is 48 kHz.

| case | wasm | JSC (bun) | V8 (node) |
|---|---|---|---|
| kill: 4 × 200, animated complex lowpass | 20.5 KB | **15.3–16.4%** of real time | **17.9%** |
| 4 × 200 saw families, no envelope | 18.1 KB | 9.5–10.5% | 9.1% |

This is the direct path. Each partial evaluates the fixed-point sine and
cosine of `k·φ` (about 30 i64 operations each), the complex gain (one
division) and the edges. It uses no recurrence over `k`. The rate is
38.4 M partial evaluations per second at about 4 ns each. The cost
divides roughly as follows:

- base family: ~9% of real time;
- complex envelope: +~6%;
- soft edges: ~1.3% of the total (measured with the edges switched off,
  not shipped).

That is under the 25% kill line, so the bounded fold (Clenshaw, or
rotation across `k`) was not added.

**Against `90242aa`** (44.1 kHz, same method):

| case | wasm | JSC | V8 |
|---|---|---|---|
| `90242aa` synced-scope graph, as measured at that commit | 111.1 KB | 7.47% | — |
| its four 24-partial saws alone, `90242aa` build | 44.0 KB | 1.33% | — |
| the same saws, today's compile of that graph | 40.5 KB | 1.2–1.4% | 1.20% |
| the same saws as four family terms | **18.1 KB** | 1.7–1.9% | 1.74% |

The family is far below 111 KB and 7.5%: the old figure includes four
flangers that read the saws at three clocks each, plus 14 taps. Against
the saws alone, the family is 2.2× smaller, but at 24 partials it costs
about 30–45% more per partial than 96 unrolled sine nodes. The
per-partial arithmetic is the same. The difference is the loop: an
in-order accumulator, a bounds-checked table read, and the edges, where
the unrolled form has 24 independent straight-line chains. The family
wins on plan and wasm size, which are O(1) in K, and on authoring: one
term, no host-written partial frequencies.

**Accepted aliasing.** The renders reproduce the oracle to −152 dB, so
they alias exactly as the listening set measured. In-band aliasing is
negligible for Q ≤ 4 and below fm ≈ 100 Hz. At Q 12 it reaches −46 dB
at fm 200 and −26 dB at fm 400. It comes from the low partials sweeping
through a sharp, fast-moving resonance: a near-impulsive gain spike per
crossing. Decision 5 accepts this as character, so there is no
oversampling. If it is ever wanted, the closed-form fixes are to
evaluate at 4× and decimate, or to band-limit each partial's gain
modulation.

## 6. Findings outside the slice

**Registration expanded the DAG (fixed in #264).** Registering a
program whose expression nests transcendentals over an input took
40–70 s under `--fixtures`. The case was `expSig` of `logSig(fb/fa)`,
the first draft of the chirp fixture. The registration path rendered a
catalog entry that wrote the resolved expression out as a tree
(`tropical_resolved_1`): for a three-level nest the entry was 21 MB of
JSON, and `adoptResolved` re-parsed it. The fixture folds `ln(fb/fa)`
at assemble time. Registration now adopts the post-strata program in
place and the codec is deleted, so shared subterms stay shared. One
side effect: the round trip canonicalised number literals (`0.50` came
back as `0.5`), so two spellings of one constant in an exported program
were merged into one node; they now stay two nodes. The output is
unchanged.

**An honest playground kind is easy.** A `harmonic` node (a family with
a uniform `f0` knob) and an envelope node whose input must lower to
families would need no decoder tricks: a non-family input is refused at
emission. This landed later; see §8.

## 7. What S4–S6 need

- **S4, products of families.** A product term over two families whose
  partials are pairs `(j, k)`, with phases added on the integer rail
  (Q32 increments add exactly). That is a nested `bankSum` (inner
  binder id ≠ 1) or a flattened pair table. Nyquist and DC soft edges
  then apply per product partial. The sideband-DC gap of §3 closes when
  the envelope's modulator is itself a family. Gate: the product-to-sum
  identity, pointwise.
- **S5, warps inside partial phases.** Lift the warp refusal: `normalize`
  slides a warp into each partial's θ, and the envelope and edges read
  θ′. `f0` can then move (a phase-modulated family). This needs θ′ for
  arbitrary arrow terms: autodiff, or a finite difference of the closed
  form at τ ± h. Random access makes the second legitimate.
- **S6, WebGPU.** The family's phase is already `u32`-shaped: `P` is the
  fundamental's phase with the clock's fraction bits kept, and partial
  `k` is `(k·P >> F) mod 2³²`. A WGSL evaluator needs the host's
  block-start `P` and `k·P` in wrapping `u32`/`u64` emulation.
- **Cost.** If more partials or voices are wanted, the options are:
  - a bounded fold over `k` (a Clenshaw or rotation recurrence, which
    is an IR node and a sibling of `bankSum`);
  - wasm SIMD across partials (the accumulation order is the obstacle;
    a pairwise-tree order would have to be the authored order);
  - skipping the edges for partials a stage-0 bound proves in band;
  - folding a uniform envelope into stage-0 weights.

  None of these was needed to meet the 25% line.

## 8. Playground

The family and the envelope are served as two playground node kinds,
`harmonic` and `envelope`. Each maps one to one onto the term algebra:
a `harmonic` node lowers to one family term, an `envelope` node wraps
the term arriving on its `in` wire. The playground lowering carries the
upstream term across a wire (`lowerNode` in `EmitArrow/Patch.lean`), so
the envelope sees the family as the algebra sees it. It never asks what
kind of node is upstream and never reads another node's params.

### `harmonic`

Partials `k = 1..K` at `k·f0`, with weights
`w_k = base_k · k^(−tilt) · (k even ? even : 1)`.

| port | discipline | notes |
|---|---|---|
| `freq` | uniform inlet, anchored knob (110 Hz) | `f0`. A wire must be constant within a kernel call (a knob, arithmetic on knobs). |
| `tilt` | any-wire inlet, glided knob (1) | The spectral slope. With no table, tilt 1 is a saw, 2 a triangle-like slope, 0 flat. |
| `even` | any-wire inlet, glided knob (1) | The even partials' gain relative to the odd ones. 0 with tilt 1 is a square. |
| `partials` | uniform inlet, raw knob (64) | The live partial count, clamped to the capacity. |

Structural fields in `params` (not slots). A change is a structural edit:
it recompiles, and continuity across it is currently unsupported, so it
is an authoring operation:

- `partials_max`: the capacity `K` (default 64, at most 32767).
- `wave`: `sine` (`Σ w_k sin kφ`, the default) or `cosine` (zero-phase
  cosines).
- `table`: an optional literal base table `base_k`, one number per
  partial. Without it `base_k = 1`. The table is the node's own
  structural data, not a signal: making it live would need table inputs
  in the kernel port, which is out of scope.

The output is an ordinary signal. It can be heard, scoped, mixed, warped
and modulated like any other.

### `envelope`

| port | discipline | notes |
|---|---|---|
| `in` | signal inlet (fan-in sums) | Must be a family, a mix of families, or a constant scaling of one. |
| `cutoff` | any-wire inlet, glided knob (800 Hz) | An LFO at any rate, slow to audio, may drive it: filter FM. |
| `q` | any-wire inlet, glided knob (0.707) | Any wire, as `cutoff`. |

Structural field: `shape`, one of `lowpass` (default), `bandpass`,
`highpass`. An unknown shape is an error, not a fallback.

### What composes

- `harmonic → envelope`.
- `mix(harmonic, harmonic) → envelope`: the envelope distributes over the
  sum, one gain per family.
- `ring(harmonic, knob) → envelope`, a VCA by a knob: a product whose
  other factor is stage 0 (knobs and arithmetic on knobs) is a constant
  scaling, which the envelope commutes with.
- `harmonic → envelope → anything`: the envelope's output is a signal. A
  delay, flanger or FM after the envelope reads the whole enveloped
  signal at its warped clock.
- Envelopes in series on one family multiply.
- A delay or warp of a bare `harmonic` is fine. The family is a function
  of its clock.

### What is refused

The compile fails with a message that names the envelope node, its `in`
wire, and what was found:

- a plain oscillator (`sine`, `saw`, `source`, …): its partials are not a
  family the algebra can see;
- a `ring` of two signals that vary over time (two harmonics, a harmonic
  and an LFO): a product of families, S4;
- a VCA by a time-varying signal: the same product, S4;
- a delay, flange, comb, reverse or FM between the envelope and the
  family: a warp inside the partial phases, S5;
- a constant, a realized modal node, or any other pointwise map.

### How the envelope sees the family

The playground lowering is one recursion over the wires: `lowerNode`
(`lean/Tropical/EmitArrow/Patch.lean`, the `effectC` case at line 848)
lowers each input wire to the upstream node's *term* and hands the terms
to the node's body. The `envelope` body
(`lean/Tropical/Playground/Decode.lean:347`) is
`ArrowTerm.envelope law [cutoff, q] inTerm`, and the `harmonic` body
(`Decode.lean:331`) is `ArrowTerm.familyC`. `normalize`
(`EmitArrow/Term.lean:170`, `envelopeInto` at line 142) distributes the
envelope over sums and scalings, and emission (`emitTermE`, line 243)
either reaches a family (`familyC` at line 318) or refuses. Nothing reads
an upstream node's kind or params.

Two pieces of core were added for this:

- `ArrowTerm.familyC`, a family whose fundamental, live count and weight
  inputs are signal terms, emitted in the family's clock context like
  `genC`'s controls. Wired freq and partials are checked uniform; tilt
  and even take any wire.
- Under an envelope, a product with one stage-0 factor is a scaling
  (`emitTermE`'s `prod` case, line 275). The factor is found structurally
  (`ArrowTerm.isScalar`: constants and sums, products and maps of them)
  and then confirmed stage 0 on its emitted value. That is the knob VCA.
  Any other product is refused.

The weight law is `PartialWeights.closedForm`: K-entry structural
columns (`1/k` and `ln k`, the latter in exact arithmetic) and per-sample
inputs (tilt, even) that ride the region's loop-invariant columns. Without
a table `k^(−tilt)` is computed as `(1/k)·exp((1 − tilt)·ln k)`, so tilt 1
is the saw's `1/k` bit for bit. It costs one `expSig` per partial per
sample. The playable patch (128 partials, the animated lowpass) runs at
4.8% of real time in wasm under bun at 44.1 kHz.

### Gates

- `playground-envelope-equiv` (tropicaltest): the static graph is
  bit-identical to `SpectralLowpassSaw`'s body at τ = 0 and ten hours in.
  With the cutoff wired from an LFO patched out of playground nodes, it
  matches the oracle closed form at −179 dB NMSE (τ = 0 and one hour).
- `playground-envelope-algebra` (tropicaltest): the four refusals, each
  naming the node and wire, and the three acceptances. The mix is bit for
  bit the mix of two enveloped harmonics, and the knob VCA is bit for bit
  0.5 × the enveloped harmonic.
- `graph_wasm_vs_jit.test.ts`: WASM ≡ JIT on a graph using every port of
  both kinds, at τ = 0 and ten hours in. The typed split equals the
  unsplit kernel bitwise. Harmonic → envelope through the graph front
  door equals the registered `SpectralLowpassSaw` through the program
  front door, bitwise.
- `graph_freq_inlets.test.ts`: `harmonic.freq` and `harmonic.partials`
  refuse time-varying wires. The pitch, measured by zero crossings,
  is 220 Hz at frame 0 and ten hours in, and 330 Hz after a knob write.
- `runtime_params.test.ts`: the player's anchored re-pitch of a harmonic
  is continuous ten hours in.

### Findings

- **The typed stage-0 split hoisted loop-index arithmetic.** The
  intern-time stage treats `loopIdx` as stage-neutral, so `toFloat(k + 1)`
  is `fold` by value. The split's per-instruction walk duplicated it into
  the coefficient stream, where its loop-reading operand has no def and
  reads as zero. Every family built at the root rendered silence through
  `render-graph` and `compile-wasm`. The fixtures never hit it, because
  their arithmetic sits inside an instance. The fix
  (`lean/Tropical/Ir/Stage0.lean`, `loopTainted`) pins any instruction
  whose reaching defs read `loopIdx`, transitively. Whole-region moves
  are unchanged. No golden moved.
- **A glide's discipline was not on any kernel port** (resolved by #275).
  `Kernel.ofPlan` attached a discipline to the port named by its base. A
  glided knob has no base port, only `#v0/#v1/#t0` companions, so a host
  that read only the kernel type could not see the glide, and the
  `typed-kernel` gate, which asserts that every discipline names a port,
  failed a corpus patch with a glided knob. The web player therefore
  exposed `knob` nodes (raw or anchor), and the shipped patch wires every
  inlet it plays from one. #275 put the glide on its target companion
  `param:<base>#v1`, with a `base` field (`glideTarget` in
  `lean/Tropical/Kernel.lean`), and the web `ParamWriter` applies it
  (`design/host-param-dispatch.md`, "Patch-bay params";
  `design/typed-kernel.md`).
- **Live tables.** A `table` is structural. Making it live needs table
  inputs in the kernel port (`role: table`), which is out of scope.

### Accepted artifacts

- **Aliasing at high Q under fast modulation.** A sharp resonance swept
  quickly past the low partials puts a near-impulsive gain spike on each
  crossing. Its sidebands can fold. This is decision 5 (§2, §5); there is
  no oversampling.
- **DC from sidebands.** An animated envelope makes sidebands at
  `k·f0 ± n·fm` that the algebra cannot see. One that lands on 0 Hz
  carries DC. The soft edges act on carrier frequencies only. This is
  not removed until S4 (§3).
- **Quasi-static gain.** The envelope is a filter shape evaluated per
  partial at the current τ, not filter dynamics: no ringing, no smear
  (§3).

## 9. Ratio columns: partials that are not integer multiples

Date: 2026-11-25. Branch `feat/partial-ratios`.

A family can carry a frequency-ratio column, `PartialFamily.ratios`
(`EmitArrow/Spectral.lean`): partial `k` runs at `r_k·f0`. The envelope,
the soft edges and the bank are unchanged, because each partial is still
one sine at a known frequency. The envelope's `gain` receives `r_k` where it
used to receive `k`, so `G` is evaluated at `r_k·f0`.

| column | phase of partial `k` | what it sounds like |
|---|---|---|
| `harmonic` (default) | `⌊k·P / 2^F⌋ mod 2³²` (§1) | today's family; no plan or golden moves |
| `rational #[(n, d), …]` | `⌊m_k·X / 2^(E+F)⌋ mod 2³²` | partials drift against each other, but the bundle recurs exactly |
| `free #[r, …]` | `⌊inc_k·τ⌋ + off_k mod 2³²` | inharmonic (bells, stiff strings); no recurrence |

**Rational.** Each `n/d` is first reduced by its gcd. Then `Λ = lcm d_k`
and `m_k = n_k·Λ/d_k`, an integer. (So `2/131072` is `1/65536`, and an
unreduced integer column such as `(4, 2)` is harmonic, bit for bit.) `X` is
one shared position on a ring whose wrap is `Λ` fundamental cycles:
`X ≡ (inc·⌊τ⌋ + off)·2^F + inc·frac(τ) (mod 2^(32+E+F))`, with
`inc = trunc(f0·2^(32+E)/(Λ·rate))` and `off = trunc(phase·2^(32+E)/Λ)`.
This is the ring position of draft PR #262's ratio clock (`Ψ` with
`Λ = lcm(1..15)`), with two differences. Here `Λ` is the lcm of the
column, not a fixed 360360. And the clock's fraction bits are kept in
`X`, as the harmonic family keeps them in `P`, so the floor is taken once,
after the multiply. Nothing was ported from #262's code: its 32-bit limb
helpers exist for thumbv6m, and this family runs on the 64-bit `int`
rail like the harmonic one.

- `E = 0` when every ratio is an integer (`Λ = 1`). That is exactly the
  harmonic construction, so an integer column renders bit for bit like
  the default family. Otherwise `E = 16`. Any `E ≥ 0` would be exact;
  `E` sets only the ring's resolution, and 16 is the largest for which `X`
  (`32 + E + F` bits) fits a 64-bit word next to the clock's 16 fraction
  bits. The product `m_k·X` wraps mod 2⁶⁴, and bits `E+F .. E+F+31`
  survive exactly.
- **Lock.** Every partial reads the same `X`. The ratio of any two
  partials' frequencies is `m_k/m_j = n_k·d_j/(n_j·d_k)` exactly, at every
  τ. Their phases are locked to within one Q32 unit each, because each
  partial's phase is floored separately.
- **Recurrence.** The bundle repeats bit for bit whenever `X` does. That
  happens every `Λ` fundamental cycles in ring terms. In samples, it is
  every `T` with `inc·T ≡ 0 (mod 2^(32+E))`, so an exact sample period
  needs `inc` to have enough factors of 2 (#262's gap 8, the same fact).
- **Precision.** The realized fundamental is `inc·Λ·rate/2^(32+E)`. For
  `Λ > 1` it is within `Λ·rate/2⁴⁸` Hz of `f0` (1.0e-8 Hz at `Λ = 60`,
  48 kHz), and partial `k` within `r_k` times that.
- **The cap `Λ ≤ 2¹⁶`** (`rationalLcmCap`) is refused at assemble time
  above it. At `Λ = 2¹⁶` the fundamental's error bound is `rate/2³²`, which
  is the harmonic family's precision and each free partial's. Above the
  cap the rational regime would be coarser than the free one. The error
  grows with `Λ` until `inc` truncates to 0 and the bundle freezes. The
  review's example, near-unity fractions with denominators near 1000, has
  `Λ ≈ 9.4·10¹¹` and would play 323.6 Hz for 440. Ratios that are not
  small fractions belong in a free column.
- **Capacity.** `m_k < 2⁵³`, because the multipliers ride a float column.
  The partial count is not limited by the ring. `f0` itself is unchecked:
  a uniform above `2¹⁵·Λ·rate` would overflow `inc`.

**Free.** Partial `k` has its own increment
`inc_k = trunc(r_k·(f0·2³²/rate))` and offset
`off_k = trunc(frac(r_k·phase)·2³²)`. Its phase is exact on the integer rail
given `inc_k`: no accumulation, the same value at any τ. Against the real
frequency `r_k·f0`, the truncation costs less than one LSB, `rate/2³²` Hz
(1.1e-5 Hz at 48 kHz), so the phase drifts from the ideal by under
`n·2⁻³²` cycles after `n` samples. That is the harmonic fundamental's own
precision, applied to each partial separately. Two free partials whose
ratios happen to be rational are not locked to each other. This is the
same phase construction a modal mode uses: an increment per mode, reduced
on ℤ/2³² (`modePhaseQFromIncr`, `Modal/Residue.lean`).

The offset is taken mod one cycle, `off_k = trunc(frac(r_k·phase)·2³²)`.
That equals `trunc(r_k·phase·2³²) mod 2³²` for `r_k·phase ≥ 0`, and no
ratio or phase can overflow it.

A free column may turn the Nyquist edge off, like the other columns. A
large increment then wraps correctly: only bits 16..47 of `inc_k·τ` are
read, so the partial merely aliases. The one limit, shared with the
harmonic and rational columns, is the float-to-int conversion of the
increment. It saturates once `|r_k·f0| ≥ 2³¹·rate`, and this is not
checked when `f0` is live.

**Retune.** A rational or free family is not phase-continuous under the
current anchor discipline (`design/host-param-dispatch.md`). The host
moves one `#phase` companion by the fundamental's jump on ℤ/2³²
(`inc = trunc(f·2³²/rate)`), and the family offsets partial `k` by
`r_k·phase`. Two things break:

- the companion holds the fundamental's phase mod 1 cycle, and
  `r_k·(φ + j) ≢ r_k·φ (mod 1)` for a non-integer `r_k`;
- the kernel's increments (`inc` on the `Λ`-ring, or each `inc_k`) are
  not `r_k` times the host's `inc`, so the jumps differ by roughly
  `(r_k + 1)·C·2⁻³²` cycles at clock `C` samples.

For a rational family, an anchor needs a discipline that works on the
family's ring: `Φ = ⌊inc·C / 2^F⌋ mod 2^(32+E)`, with `inc` and the
companion in that ring's units, a phase over `Λ` cycles. That is one
companion and one more discipline. A free family needs one offset
companion per partial, which is a table input at the kernel port, the
same gap as live tables (§8). The default harmonic family keeps its
documented behaviour (bit-exact at integer clocks).

**The column is assemble-time data.** Ratios are not signals, for three
reasons:

1. A rational column fixes the ring (`Λ`, `E`, the `m_k`). A live ratio
   would need a live lcm.
2. The cull below needs the order of the column, and the order of live
   values is not known at assemble time.
3. A live ratio is a retune of that partial, and the previous paragraph
   says what continuity that would lack.

The weights stay what they were: a table whose entries may be live slots.
A column change is a structural edit: it recompiles, and continuity across
it is currently unsupported.

**Sort and cull.** The lowering sorts the column ascending at assemble
time, and the weights move with it (stable, ties in authored order). With
a uniform `f0`, the partials at or below Nyquist are then a prefix, and
the cull is still a trip count: `#{k : r_k ≤ Nyquist/|f0|}`
(`ratioTripCount`). It is a binary search over the ratio column,
`⌈log₂(K+1)⌉` table reads per sample, before the region. The threshold
is `Nyquist/max(|f0|, Nyquist/(2·r_max))`. The floor keeps it finite at
`f0 = 0`, and below it every partial is under Nyquist/2 and all are
counted. (A floor of `Nyquist/(K+1)`, the harmonic one, would cull
partials with `r_k > K+1` that are far below Nyquist.) A live partial
count keeps the lowest-ratio partials, in sorted order, not the first
authored ones. The bank sums in
ascending-ratio order, not authored order. For an already ascending
column (any harmonic column) the two orders are the same, and that is why
the integer column is bit-identical. The other choice would be to keep
authored order, evaluate every partial, and zero the ones above Nyquist.
That would break "not evaluated above Nyquist", and the cost would be K
partials per sample whatever the pitch.

**Weights.** A ratio family takes a weight `table`. A closed form in the
partial number (`law`, `closedForm`) is refused. So are `complex` weights,
because their law reads the partial index and number (for a spline, a DFT
table at `n mod K`). Once the column is reordered, that number could mean
the index or the ratio, and nobody has chosen which.

**0 Hz term.** A cosine family's `dc` term is supported on a ratio column
as on the harmonic one. It is added outside the region as `a₀·Re G(0)`,
and an empty family plays it alone. The family's own checks (cosine
only, DC edge off) run before the ratio dispatch. The
playground `harmonic` kind's tilt/even law is such a closed form, so no
playground kind was added (below).

**Gates** (`lean/Tropical/Tropicaltest/SpectralRatios.lean`, `tropicaltest
--spectral-ratios-only`, also in the full run):

| gate | result |
|---|---|
| `ratio-integer-column` | the column `(k, 1)` ≡ the harmonic family, 0 bit-diffs. Three pairs: a phased saw; a cosine saw culled at Nyquist under a live count and an animated lowpass; partial 10 exactly on Nyquist. Four windows each: τ0 = 0, 1000003, fractional τ, fractional τ at 2⁴⁰ frames |
| `ratio-rational-exact` | a 13-partial chord, `Λ = 60`, against a big-integer model (no wrap; the fixed-point sine ported to `Int`), at f0 = 703.125 and 440 Hz (phase 0.37). τ runs to 2⁴⁴ frames, fractional τ included. 12288/12288 samples bit-identical. At an `inc` of exactly 2³⁶ the output at τ + 4096 (60 fundamental cycles) and at τ + 2⁴⁰ is bit-identical to τ, while at τ + 2048 every sample differs |
| `ratio-free` | a 9-partial bell, authored out of order, against an f64 reference in authored order (libm `sin` of the integer phase): 4.95e-9, τ0 = 0 and 2⁴⁰. The bound is twice the fixed-point sine's error against libm, MEASURED over 2¹⁸ phases (not proved), per unit weight. Against the ideal real frequencies over 4096 samples: 1.17e-5, inside the `2π·n·2⁻³²` increment bound |
| `ratio-envelope` | the bell under a lowpass (fc 700 Hz, Q 4) against a per-partial reference with `G(r_k·f0)`: 8.4e-9. Bound: the sine bound × the lowpass peak `Q/√(1 − 1/4Q²)` × √2. The same reference with `G(k·f0)` misses by 7.0 |
| `ratio-cull` | 40 fundamentals, 50 Hz to 50 kHz, two of them putting a partial exactly on Nyquist: the trip count equals `#{k : r_k·f0 ≤ Nyquist}` (computed independently, as a product) exactly; every render matches the in-band reference with soft edges; families wholly above Nyquist render exact zeros |
| `ratio-cull-sparse` | columns whose largest ratio far exceeds the partial count (`[1, 2.76, 5.4]` at 440 Hz, `[1, 20]` at 100 Hz, `[1, 1000]` at 24 Hz, …), f0 = 0 included: trip count exact, renders match |

The trip count divides once (`Nyquist/|f0|`) where the gates' expectation
multiplies (`r·|f0| ≤ Nyquist`). The two can disagree at the last ulp when
`r·|f0|` is within about 4e-12 of Nyquist. Such a partial has edge weight
0, so the output does not change, and the cull gates accept either count
in that band. `ratio-integer-column` also renders the saw on the
unreduced column `(2k, 2)`: 0 bit-diffs against the harmonic family.
| `ratio-refusals` | refused by name: `Λ > 2¹⁶` (the near-unity fractions; denominators 1 and 65537), complex weights, a weight law, a 0 Hz term on a sine family, an empty family whose column does not match its count. Accepted: `Λ = 2¹⁶`, an unreduced `2/131072`, a free column with the Nyquist edge off |
| `ratio-dc` | a cosine chord with `dc = 0.25` under a lowpass, minus the chord without it, is 0.25 to within 1e-14; an empty rational family with the term plays exactly 0.25 |
| `ratio-realized-pitch` | the realized fundamental, read back from the kernel (`atan2` of the sine and cosine renders far out), against the exact 440 Hz phase: within `Λ·n/2⁴⁸` cycles at `Λ = 60` (n = 2⁴⁰) and at the cap `Λ = 2¹⁶` (n = 2³⁰); free within `n/2³²` |
| WASM ≡ JIT | `SpectralRatioChord` (rational) and `SpectralBellLowpass` (free, cutoff from an LFO), 512 samples, within 1e-12 (`tests/web/wasm_vs_jit.test.ts`) |

The family is not gated on Metal (neither is the harmonic family).

**Not built.**

- *A playground kind.* A `partials` kind with structural `ratios` and
  `table` fields and a `freq` knob would map one to one onto this
  mechanism. It was left out to keep the change narrow: a new kind moves
  the served vocabulary (its count and fingerprint, pinned in
  `Testing/EmitArrow.lean`, and the uniform-inlet list in
  `Tropicaltest/Vocabulary.lean`). The vocabulary gate's minimal patch
  would also need a default column. Giving `harmonic` a `ratios` field
  would not map one to one, because its weight law reads the partial
  number (`k^(−tilt)`, `k` even). That law would first need a defined
  meaning over a ratio column.
- *Anchored retune* of rational and free families (above).
- *Live ratios* (above).
- *Relation to the modal surface.* The free regime and a modal mode share
  their phase construction: each runs on the integer Q32 rail with its own
  increment (`modePhaseQFromIncr`, `Modal/Residue.lean`; used by the
  realize, oriented-realize, factored-terminal and block-realize paths).
  A modal mode (`ModalMode`) has three things this family does not:
  - its own decay `σ`, with a live `σ` over a declared range
    (`sigmaRange`);
  - a pole frequency `ω` that can be a live signal per mode;
  - a complex residue `A = cre + j·cim`, so each mode has its own phase,
    and repeated poles (`deg`).
  Modes are also struck: a mode's response is read on a clock relative
  to a strike, including periodic strike trains (the periodic relative
  clock in `Modal/Residue.lean`). A voice composes with a room mode by mode
  (`residueComposeEC`, folded over a room chain by `foldRoomsEC` in
  `Modal/Forest.lean`). A bloom (`Modal/Bloom.lean`) is a pitch-bloomed
  mode, read on a warped clock, composed with a room pole through the
  incomplete gamma. Cascades and
  parallels stay factored (`ModalKernelExpr`). This family has a real weight per
  partial, one shared phase offset, frequencies fixed by data times a
  uniform `f0`, and no time shape except `G(f, τ)`. `G` can express a
  decay that depends on frequency (`e^(−σ(f)·τ)` is a closed form in `f`
  and `τ`). It cannot express a per-partial decay column, a strike at an
  event, or a per-partial phase. What it has that modal does not: the
  shared-ring lock and exact recurrence for rational columns, the Nyquist
  cull as a trip count, and the complex envelope algebra. If the
  two surfaces converge, the natural joint is a family whose per-partial
  data is the modal `(σ, A)` pair beside `r_k`. That is a column change
  to this type, not a new mechanism.
