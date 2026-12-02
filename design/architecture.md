Status: Current

# Tropical architecture

This document is the authority for the architecture on `main`. Historical
plans and migration records are useful context, but they do not override the
types and paths named here.

## Current architecture in five minutes

Tropical compiles a closed-form signal graph to one function
`f(τ, params)`. The production language has no register, delay, update, or
feedback constructor. A kernel can therefore evaluate any coordinate directly:
the previous sample is not an input.

There are three current construction paths:

```text
Lean arrow builders → assemble → Ir.Strata per-program lowering → registered types
                                                                        │
MCP mutations / program_2 JSON → typed SessionSt → synthetic resolved root
                                                                        │
                                                          assert session acyclic
                                                                        │
                                                                        ▼
                                                   partition + classify/hoist stage 0
                                                                        │
                                                              tropical_plan_7
                                                         ┌──────────────┼───────────┐
                                                         ▼              ▼           ▼
                                                    LLVM → JIT    LLVM → wasm32  MSL → Metal
```

The first path is authoring-time construction. The other two edit a session
whose instances refer to types that were already registered. The
`tropical_program_2` format is a patch bay, not a program-definition language:
an inline `programDecl` is rejected at ingest.

Compilation ends with a typed `Tropical.Plan.FlatPlan`. Lean emits LLVM IR for
the native and WebAssembly routes and MSL for Metal. The C++ runtime consumes
the emitted kernel plus the plan metadata; it does not interpret the plan
instruction stream to generate code.

At run time, parameter changes write slots. They do not lower or compile a new
graph. Structural selector changes and topology changes do, and publish a fresh
kernel at the current coordinate with every slot reseeded from the new plan.
Continuity across a structural edit is currently unsupported (see
[Live-edit contract](#live-edit-contract)).

## The thesis

The kernel is one pure function `f(τ, params)`. It keeps nothing between
samples: no registers, delay lines or feedback. An instrument needs live
inputs, so the parameter vector carries some state. The host applies each
write under the discipline the plan declares (`raw`, `anchor`,
`anchor_clock`, `glide`, `velocity`; [host-param-dispatch.md](host-param-dispatch.md)),
which may also update companion slots: a phase offset (`#phase`), a ramp's
endpoints and start (`#v0`, `#v1`, `#t0` and its limbs), a clock origin
(`tau_base`). That state changes only at writes, sits in named param slots,
and the kernel reads it as a closed form of τ.

So any τ can be evaluated directly under the current parameter vector.
Scrubbing back evaluates the past under that vector, companions included: not
a recording, and not the knobs alone. Before a glide's `#t0` the kernel plays
`#v0`, the value at the write; an anchored oscillator's past carries the
`#phase` chosen at its last write.

Two times stay separate:

- **τ**, the coordinate the kernel is total over. The host fills a Q48.16 τ
  per frame (`clock_of_sample`, monotonic in the sample index); any τ is a
  valid input.
- **Performance time**, the order of writes. Params and companions change
  only here, and hold still while τ is navigated.

In the shipped instrument, navigation is itself a write: the playground's
`master.velocity` and `master.tau_base` are params, and the kernel computes
its master clock `M(n) = tau_base·SR + velocity·n` from them.

The temps the emitters call registers (`register_count`, `NOperand.reg`) are
SSA scratch within one sample, not state. Transcendentals are not IR
primitives: `sinSig` and `expSig` (`EmitArrow/Numerics.lean`) and the `Sin`
and `Tanh` stdlib programs are built from the arithmetic ops.

Because a source is a closed form, its future is computable: an offset read
`x(τ + Δ)` costs the same as `x(τ)`. `ReverseReverb` sums taps of its source
at `τ + k·spacing`, weighted by `decay^k` on the tap index rather than on τ.
Recursion on a signal from outside the closed form (an IIR on live input) has
no closed form and is out of scope here.

What is tested: the frozen `reverse_reverb` and `scrub_reverb` cf goldens
cover reversal; `tropicaltest --anchor-only` checks anchored and glided writes
in rendered audio, with two expected failures recorded there:
`anchor-continuity/structural-edit` (a hot-swap reseeds `#phase`) and
`glide-clock/tau-base` (a modal-control glide measures on the master clock
while the host stamps `#t0` in sample index). There is no palindrome gate:
the reversibility probes were retired in 04b11ac (2026-07-14).

This replaces [cf-only.md](archive/cf-only.md), whose claim that the total
state is the knobs plus τ does not hold once writes need companions.

## Live parameters select complete universes

Every closed-form graph with live numeric controls follows one temporal law.
For the complete deferred graph `G`, the vector `p` of its live controls
(companion slots included, which only the host writes), and the observation
coordinate `t`:

```text
renderLive(G, p, t) = renderStatic(G, freeze(p, t), t)
```

`freeze(p, t)` samples every control under the terminal clock context through
that control's authored clock path, then uses the resulting single parameter
vector throughout the static rendering of the whole graph. It does not freeze
each node after an
upstream node has already rendered its history. Consequently, changing a live
control rewrites observations of earlier coordinates to the counterfactual
history selected by the new vector. For a raw write that is the new value; a
disciplined write also moves its companions, so a glide keeps `#v0` before
`#t0` and an anchor's past carries the new `#phase`. Restoring the same frozen
vector, companions included, restores the same output at the same effective
observation coordinate; writing a knob back to an earlier value does not
restore its companions. Hold, seek, and reverse are different routes to such
coordinates; they do not add hidden history to the result.

Modal effects preserve this law by remaining deferred until an actual signal
consumer or observation tap. A branch address changes only that branch's modal
response coordinate; it does not implicitly retime an independent control
source. Room-local sway follows the branch response clock, while its numeric
depth and rate come from the frozen terminal universe. An ordinary downstream
graph warp pushes a new terminal clock context before branch addresses or
controls are evaluated, so patch algebra retimes both normally. In particular,
an addressed response under context `κ` is `κ(address(κ, t))`, not an
after-the-fact transformation of an already resolved coordinate.

Room direction is local to the room kernel, not a reversal of the complete
upstream modal value.  For a room impulse response `h`, input `x`, time reversal
`T(f)(t) = f(-t)`, and the incumbent linear direction control `d`, the room law
is:

```text
h[d] = (1 - d) * h + d * T(h)
room(h, d, x) = h[d] convolution x
```

Thus every nonterminal room owns an independent direction: a later room acts
on the earlier room's result but never overwrites or reverses the earlier
source.  Endpoint `d = 0` selects the forward kernel and `d = 1` the reversed
kernel.  A separate modal reverse operator, if exposed, would mean `T(x)` and
is not the meaning of `room.dir`.  Mixed forward/reverse convolution may have
nonzero past and future arms, so production modal values retain both supports
until a true signal terminal.

An authored gauge remains a `Modal -> Modal` operator at its exact graph
position.  It rescales the complete modal value by one self-measured norm; it
is not an automatic stability repair and may not be distributed independently
over past/future arms or modalMix branches without an equality proof.

The served Phaser is likewise a deferred `Modal -> Modal` operator, but it is
linear. At each terminal response coordinate its live `center`, `sweep`,
`rate`, and `mix` values select one static six-section continuous-time all-pass
cascade, with each section `(s-a)/(s+a)`. This is a current-universe rational
filter: it scrubs, freezes, seeks, and reverses with the response clock and has
no recursive pedal history or hidden oscillator state. Frozen LTI convolution
allows `room -> phaser -> room` to canonicalize the phaser beside a plain
source, but never across gauge or bloom. Bloom/phaser crossings are a named
refusal until an oriented live all-pass/Gamma bridge exists.

The exact product terminal keeps the ordinary two-room images shared, folds
the six real phaser-pole contributions into those mapped phases, and retains a
small cold-source summary. Its specialization is an EmitArrow construction;
LLVM and MSL consume the same ordinary routed plan and contain no phaser opcode.
The generic sequential identity-plus-tail carrier remains the correctness
reference.

The canonical `Reson(6) → Room(32) → Phaser(6) → Room(32)` qualification
on the 10-core M1 Pro (B=512, refreshed 2026-08-10 after the scalar-liveness
headroom fix) records 2,112 routed floats in the largest reusable arena,
22,688/24,576 bytes of threadgroup scratch, 31 audio array slots (two
coefficient columns), 947,585 bytes / 17,086 lines of MSL, and a 1.255 s first
post-merge Metal load. Three consecutive warmed 1,000-block rows measured
4.676–4.696/5.035–5.069/5.294–5.327/5.621–7.875 ms
median/p95/p99/max: every p99 remains below the 5.805 ms half-deadline, every
maximum remains below the 11.610 ms full deadline, and all three rows have
zero overruns, nonfinite values, dispatch failures, or worker starvation. The
first two process rows after rebuilding showed cold/transient maxima of
19.241 ms and 14.115 ms with one and two overruns respectively, so startup
behavior is not claimed by the warmed throughput qualification. The nominal
and far fast/wide Metal rows remain above the routed f32 18 dB SNR floor; the
dry/wet notch row uses the declared `6e-4` absolute lens and measured
`5.246e-4`.

Rooms may use fixed structural topology, immutable tables, and bounded
capacities, but they do not contain parameter-history state. What history
there is lives in `p`: a glide source's companions hold the value at its last
write (`#v0`) and the write's start (`#t0`). A room consumes the glide's value
in the selected universe and keeps no history of its own. In particular, the
public room envelope for source age `|t-u|` is
`exp(-6.91 * |t-u| / rt60(t))`: RT60 names the nominal ratio-one decay of the
universe frozen at `t`, using the incumbent approximation to `ln(1000)`. It is
not the accumulated physical loss
`exp(-integral(u..t, 6.91 / rt60(τ), dτ))`.

A physically accumulated response would therefore be a separately named
stateful module in a sister runtime, not an implementation of this contract.
The generic lifting and canonical whole-graph commutation obligation are
formalized in
[`Semantics.ModalUniverse`](../lean/Tropical/Semantics/ModalUniverse.lean).
Production modal lowering must refine that canonical stage model; the theorem
is not, by itself, permission to optimize or collapse the production forest.

## Four different times

Keeping these phases separate prevents most architectural misunderstandings.

| Phase | What happens | Current representation |
|---|---|---|
| Authoring time | Lean `BuildM` combinators intern expression nodes immediately and collect ordered declarations; `assemble` publishes the completed program atomically. | [`EmitArrow.Sig`](../lean/Tropical/EmitArrow/Sig.lean) over [`Ir.ENode`/`ExprArena`](../lean/Tropical/Ir/Nodes.lean) |
| Compile time | Program registration performs direct `Ir.Strata` lowering. A structural session compile links those resolved types into a checked synthetic root, then partitions, classifies binding time, and emits backends. | [`Engine.Compile`](../lean/Tropical/Engine/Compile.lean), [`Ir.Strata`](../lean/Tropical/Ir/Strata.lean), [`Compile`](../lean/Tropical/Compile.lean), [`Ir.Stage0`](../lean/Tropical/Ir/Stage0.lean) |
| Control time | A host dispatches a parameter write according to the plan-carried discipline and writes one or more slots. | [`Plan.ParamDiscipline`](../lean/Tropical/Plan.lean), [`Engine.Audio`](../lean/Tropical/Engine/Audio.lean), [`tropical_socket`](../engine/c_api/tropical_socket.cpp) |
| Sample time | The selected backend evaluates the closed-form kernel at a coordinate and current slot values. | [`EmitLlvm`](../lean/Tropical/Ir/EmitLlvm.lean), [`EmitMsl`](../lean/Tropical/Ir/EmitMsl.lean), [`FlatRuntime`](../engine/runtime/FlatRuntime.hpp), [`WasmKernel`](../web/runtime/kernel.ts) |

Stage 0 is parameter-only computation, not persistent sample state. On the
JIT and wasm it is the kernel's own prologue, run once per kernel call before
the frame loop (once per buffer). On Metal the artifact carries it separately
as `stage0Ir`, a CPU pre-pass that `FlatRuntime` runs at load and after every
accepted param write, publishing slots and coefficient-column generations for
the GPU kernel.

## Front doors

### Lean arrow builders

[`Tropical.EmitArrow.Sig`](../lean/Tropical/EmitArrow/Sig.lean) defines `Sig`
as a stable `ExprId` in the active builder's `ExprArena`. Every smart
constructor interns its `ENode` immediately after its child IDs exist;
`assemble` publishes the expression arena and ordered declarations only after
the complete build succeeds. The standard library is a chain of these builders
in [`EmitArrow.Stdlib`](../lean/Tropical/EmitArrow/Stdlib.lean), re-exported by
[`Tropical.Stdlib`](../lean/Tropical/Stdlib.lean). There is no recursive
authoring tree, adapter, literate parser, or name-resolution elaborator between
a builder and the trunk IR.

Authoring and compilation therefore share one expression vocabulary. Other
current producers can use trunk nodes such as `bool` and `arraySet`; `bankSum`
is deliberate backend-visible data describing a bounded ordered reduction,
not a combinator waiting for a later “sum lowering” pass.

### MCP session mutations

The Lean frontend owns the live [`SessionState`](../lean/Tropical/Session.lean).
MCP tools add registered instances and store wiring as
[`Tropical.WireExpr`](../lean/Tropical/WireExpr.lean). The decoder is the
language boundary: state operations and retired functional/combinator
spellings do not decode.

[`Engine.Compile.sessionToResolvedRoot`](../lean/Tropical/Engine/Compile.lean)
builds one synthetic resolved root directly from instance snapshots and typed
wires. It does not serialize a parsed program and does not invoke an
elaborator.

The playground is a product-specific authoring surface over the same waist.
[`Playground.compilePlanPure`](../lean/Tropical/Playground/Compile.lean)
decodes its graph, builds an arrow term, assembles a resolved program, and
continues through the same session-plan compiler.

### `tropical_program_2` patch JSON

[`Parse.Raise.normalizeProgramFile`](../lean/Tropical/Parse/Raise.lean)
validates and normalizes the outer document. Then
[`ProgramIO.Ingest`](../lean/Tropical/Engine/ProgramIO/Ingest.lean) loads
instances, params, wiring, and device outputs over registered program types.

This format cannot define a new DSP type. A `programDecl` fails with the
retirement message, and wire expressions pass through the closed
`WireExpr` decoder. `export_program` is the one live way to crystallize a
selected session subgraph into a registered type; it constructs resolved IR
directly in [`ProgramIO.Export`](../lean/Tropical/Engine/ProgramIO/Export.lean).

## The trunk and direct lowering

The trunk is [`Tropical.Ir.ENode`](../lean/Tropical/Ir/Nodes.lean) interned in
an `ExprArena`. Positional indices represent resolved inputs, params,
instances, and outputs. There is no rich AST and core-expression twin.

[`Tropical.Ir.Strata`](../lean/Tropical/Ir/Strata.lean) is a direct lowering,
not a progressive rich-to-core pipeline:

1. `assertAcyclic` checks the graph contract.
2. `inlineInstances` optionally removes nested instance boundaries. The
   per-program inline route enables it; the fractal session route may preserve
   boundaries for partitioning.
3. `identityElim` applies the categorical identity law.
4. `EArena.toResolved` copies only evaluator-reachable nodes into a fresh
   arena in the same vocabulary and checks the resolved shape.

The former specialization, sum-lowering, and array-lowering passes, and the
former separate core arena, are historical. They are not current compiler
stages.

## Session plan construction and staging

[`Tropical.Compile.compileSessionStaged`](../lean/Tropical/Compile.lean)
allocates typed module slots, partitions the synthetic root into nested
`InstanceFunction` blocks, adds runtime sources and device sinks, and returns a
`Tropical.Plan.FlatPlan` plus typed stage blocks.

[`Tropical.Ir.Stage0.hoistTyped`](../lean/Tropical/Ir/Stage0.lean) uses those
blocks to split τ-independent, slot-derived work from the audio kernel. If
nothing is hoisted there is only the audio plan. The load carries
([typed-kernel.md](typed-kernel.md)):

- one LLVM port kernel (JIT, wasm), with the coefficient plan as its prologue;
- on Metal, an MSL audio kernel plus `stage0Ir`, the coefficient plan as a
  CPU pre-pass;
- one `tropical_kernel_1` manifest, with the `tropical_plan_7` plan nested.

Each control write publishes one of three slot generations, and on Metal one
of three coefficient-column generations, so a kernel call observes one whole
published generation. For live Metal, the control thread narrows the selected
slot/column generation into an immutable render-epoch request; the audio
callback does not pack coefficient data.

## Invariant index

| Invariant | Created or checked at | Represented by | Downstream consumer |
|---|---|---|---|
| Acyclic graph | session compilation and direct program/export construction in [`Ir.Cycles`](../lean/Tropical/Ir/Cycles.lean), [`Tropical.Lowering`](../lean/Tropical/Lowering.lean), and [`ProgramIO.Export`](../lean/Tropical/Engine/ProgramIO/Export.lean) | topological order plus explicit cycle refusal | direct lowering, partition, and all emitters |
| Closed-form kernel | the authoring and wire vocabularies | absence of state/register/delay/update constructors in [`EmitArrow.Sig`](../lean/Tropical/EmitArrow/Sig.lean), [`Ir.ENode`](../lean/Tropical/Ir/Nodes.lean), and [`WireExpr`](../lean/Tropical/WireExpr.lean) | LLVM, wasm32, and Metal execution |
| Whole-graph parameter universe | canonical modal proof; production refinement is tracked as an open trust obligation | one terminal-context control freeze, with branch address isolated to response-coordinate resolution | random-access JIT/wasm/Metal rendering and observation taps |
| Typed wire | [`WireExpr` JSON decoder](../lean/Tropical/WireExpr.lean) and port validation in [`Engine.Wire`](../lean/Tropical/Engine/Wire.lean) | `Tropical.WireExpr` plus declared port positions/types | `sessionToResolvedRoot` and export construction |
| Source-expression meaning | total [`ExprArena` denotation](../lean/Tropical/Semantics/Expr.lean) and extension stability in [`Semantics.Arena`](../lean/Tropical/Semantics/Arena.lean) | carrier-parametric denotation of stable `ExprId` roots as the arena grows | authoring inspection and later backend refinement proofs |
| Bank order | direct arena denotation in [`EmitArrow.BankOrder`](../lean/Tropical/EmitArrow/BankOrder.lean) and emitter laws in [`Ir.EmitBankLaws`](../lean/Tropical/Ir/EmitBankLaws.lean) | `ENode.bankSum`, `ReduceBegin`/`ReduceEnd`, ordered tables | LLVM/JIT, wasm32, and MSL/Metal |
| Stage separation | stage attributes and [`Stage0.hoistTyped`](../lean/Tropical/Ir/Stage0.lean) | typed per-instruction stage blocks plus coefficient slots/columns | staged native and Metal loads |
| Host write discipline | playground decode/report in [`Playground`](../lean/Tropical/Playground/) and the session compile (`anchorParams`, `glideParams`) in [`Session/Compile`](../lean/Tropical/Session/Compile.lean) | `FlatPlan.paramDisciplines` and named companion slots | the native executor `FlatRuntime::dispatch_param_sync` (reached by Lean `set_param` and the socket) and the web `ParamWriter` |

The formal and empirical status of these claims is tracked in the
[trusted-boundary ledger](trust-boundary.md). Backend agreement is evidence for
a refinement obligation; it is not by itself a proof of source semantics.

## Live-edit contract

| Edit | Compiler work | Publication behavior |
|---|---|---|
| Parameter value | No relower. The host applies the `raw`, `glide`, `anchor`, `anchor_clock`, or `velocity` discipline and writes slots; stage-0 work reruns when present. | JIT publishes the captured generation at a callback boundary. Metal prepares a new render epoch off the callback and activates it at its reported exact `E`. |
| Structural selector | Decode/lower/partition/emit again. Examples include a voice kind or a baked realization choice. | Publish a fresh kernel at the current coordinate; slots reseed (below). |
| Topology | Rebuild the synthetic root, lower, partition, emit, and load. | Publish a fresh kernel at the current coordinate; slots reseed (below). |
| Kernel publication | No state migration. `FlatRuntime` carries only `sample_index`; every slot, companions included, starts from the new plan's defaults. The MCP session puts its raw param values into those defaults; the playground's come from the graph JSON. No host reapplies companions. | Atomic inactive-state build and flip; optional fade remains a device policy. |

Continuity across a structural edit is currently unsupported; structural edits
are an authoring operation. After a swap, raw session params come back at
their last value, a glide snaps to its target, an anchored `#phase` returns to
0 (so an anchored oscillator jumps), and the playground's and Reversible's
`master.velocity` and `master.tau_base` return to 1 and 0, so every clock
moves to the raw sample index. The native swap has no crossfade. The expected
failure `anchor-continuity/structural-edit` records the anchor case.

There is no universal “every edit is sub-millisecond” contract. Parameter
writes and structural recompiles are different operations and must be measured
separately. Current dated measurements, cache conditions, machine details, and
percentiles live in the [performance baseline](../benchmarks/current_baseline/findings.md).

## Plan and retired-schema boundary

[`Tropical.Plan`](../lean/Tropical/Plan.lean) is the typed
`tropical_plan_7` producer contract. It carries:

- typed instruction and destination forms;
- nested instance functions;
- runtime sources and device sinks;
- module slots and defaults;
- stage-0 coefficient-column metadata;
- host parameter disciplines.
- compact `RoutedSumBegin` / `RoutedSumYield` / `RoutedSumEnd` regions and
  optional cooperative-Metal execution metadata.

Lean's type has no legacy state initialization, state-register types/names, or
register update targets. The wire field `register_count` sizes the SSA temp
pool; `NOperand.reg` is a temp read, not persistent state.

The native C APIs and Lean `FlatPlan.ofWire` accept `tropical_plan_7` only.
Older or unknown schema tags and retired state/output carriers fail clearly at
the serialized-plan boundary; there is no compatibility lift. The C++ runtime
allocates no persistent state-register backing store. See the
[compatibility matrix](compatibility-matrix.md).

## Execution targets

| Target | Numeric regime | Product role | Correctness evidence |
|---|---|---|---|
| LLVM → ORC JIT | f64 value path plus i64 and i32 integer rails | Native reference, scopes/random-access windows, and portable native audio | frozen audio and plan goldens; native realization checks; trust-ledger obligations |
| LLVM → wasm32 | The same LLVM/f64 and i64 semantics, hosted in WebAssembly | Precompiled browser player | [`wasm_vs_jit`](../tests/web/wasm_vs_jit.test.ts) and precompiled-plan checks |
| MSL → Metal | f32 value path plus exact i64 and i32 integer rails; stage-0 coefficients originate in CPU f64 and narrow at upload | Heavy live modal audio on supported Apple builds; JIT remains dual-loaded for scopes/reference | [`metal_vs_jit`](../tests/web/metal_vs_jit.test.ts), MSL goldens, and Metal runtime tests |

Metal is selected with `TROPICAL_BACKEND=metal` on a Metal-enabled build.
The runtime dual-loads the JIT artifact: `process()` uses Metal, while
`render_window` retains the f64 reference. Hardware-specific latency,
reliability, and any completed or blocked soak rows are reported without
generalization in the
[Metal findings](../benchmarks/metal_live/findings.md).

### Live Metal epoch handoff

Live Metal submission is owned by one dedicated render worker, never by the
audio callback. `MetalKernel::render_tile` is a blocking worker primitive.
The worker renders into a fixed two-bank handoff with four preallocated tiles
per bank. Tile ownership moves only through:

```text
worker:   Free → Rendering → Ready
callback: Ready → Reading   → Free
```

The device callback quantum `Bdev` and GPU render quantum `Rgpu` are
independent. `Rgpu` must be a positive multiple of `Bdev`; the default is at
least 512 frames, rounded to that multiple. The callback consumes one exact
`Bdev` slice from a prepared tile. It does not submit or wait for Metal, take a
lock, allocate, reclaim worker state, inspect movable `KernelState` storage, or
pack slots/columns.

Each tile is tagged with an epoch id, monotonic device-frame start, independent
Tropical source-sample start, and frame count. A control transaction first
reserves a device activation boundary, computes its source-coordinate
`effective_sample_index`, materializes every companion slot at that exact
coordinate, renders a complete candidate window, and release-publishes one
activation descriptor. The callback makes one bounded descriptor read and
switches only at that boundary. Old audio is emitted strictly before `E`; the
new epoch begins at `E`. Clock jumps change the source coordinate without
rewinding the device frame; hot-swaps carry the source coordinate.

A missed candidate target is retargeted off the callback and all companion
math is recomputed at the replacement `E`. A candidate render failure refuses
activation and leaves the active epoch intact. Once active, a missing exact
tile, tag mismatch, or terminal Metal command failure produces whole-callback
silence and latches that epoch fault until a fresh explicit epoch activates.
The runtime never replays a tile, stretches a sample, waits, or falls back to
JIT on the live callback.

`TROPICAL_METAL_RENDER_TILE_FRAMES` is the qualification/test render-quantum
override. Runtime diagnostics expose device/render quanta, worker capacity,
published/acknowledged activation ids, dispatch failures, render starvation,
tag mismatches, activation retargets/failures, callback-thread provenance
violations, stage timestamps, activation-latency statistics, and worker
CPU/wall time. These measurements separate callback deadline, activation
latency, GPU tile duration, and render-ahead reserve; none may be substituted
for another.

## What the test layers establish

- Frozen audio goldens are the behavioral regression anchor.
- Stdlib plan/port goldens pin the builder-to-plan contract.
- Native realization checks compare supported JIT realization choices.
- wasm-vs-JIT checks backend agreement from the same plan.
- Metal-vs-JIT checks the documented f32 tolerance/SNR boundary and exact
  integer-clock behavior.
- Cycle and patch-bay refusal gates prove current front doors reject feedback
  and inline program definitions.
- The production non-emission gate inspects typed plans from representative
  builder, session, playground, and export paths before checking the schema
  tag on their wire form.

No differential can prove both sides correct. The
[trusted-boundary ledger](trust-boundary.md) names what is theorem-backed,
what is implementation-backed, and what remains empirical.

## Repository map

```text
lean/Tropical/
  EmitArrow/                 ID-native `BuildM` authoring and modal builders
  Ir/Nodes.lean              ResolvedProgram / ENode / ExprArena trunk
  Ir/Strata.lean             direct lowering
  Compile.lean               partition + tropical_plan_7 construction
  Ir/Stage0.lean             typed binding-time split
  Ir/EmitLlvm.lean           LLVM kernel emitter
  Ir/EmitMsl.lean            Metal kernel emitter
  Engine/                    session, MCP mutations, ingest/export, hot-swap
  Playground/                product graph decode/lower/report
engine/
  runtime/                   manifest host and exact-epoch tile handoff
  jit/                       textual LLVM → ORC and LLVM → wasm32 support
  metal/                     Metal kernel plus dedicated render worker
  c_api/                     stable native and socket boundary
web/
  runtime/                   precompiled WebAssembly player
tests/                       cross-backend and golden fixtures
```

For contributor commands and platform requirements, see
[`CLAUDE.md`](../CLAUDE.md). For retired-surface rejection evidence, see
the [compatibility matrix](compatibility-matrix.md).
