# tropical

Realtime audio synthesis. The whole patch — every oscillator, filter,
envelope, and wire — compiles to a single per-sample kernel. There is no
runtime interpreter and no module boundary in the audio callback. Every
kernel is closed-form: a pure function `f(τ, params)` of a time
coordinate, with no per-sample state: oscillator phase is computed from the
time coordinate, not latched. The state an instrument needs for live input
sits in the parameter vector: the host applies each write under the
discipline the plan declares (`raw`, `anchor`, `anchor_clock`, `glide`,
`velocity`), which may also update companion slots (`#phase`, a glide's
`#v0`/`#v1`/`#t0`, `tau_base`). That state changes only at writes, and the
kernel reads it as a closed form of τ (`design/architecture.md`, "The
thesis"). Phase is `inc·C + φ` on the clock `C`, so a raw frequency write
jumps it by `Δinc·C`; the `anchor` discipline moves `#phase` so the phase
stays continuous (`design/host-param-dispatch.md`). A warped tap steps by
`Δinc·shift` on a re-tune, by design.

Parameter edits write live slots. Structural and topology edits recompile
and publish a fresh kernel at the current coordinate, but live recompile is
currently unsupported as a performance feature: the swap carries only the
sample index, and every slot reseeds from the new plan (session raw params
come back at their last value; glides snap to target; anchored `#phase` → 0,
so anchored oscillators jump; playground/Reversible `master.velocity` → 1
and `master.tau_base` → 0). Continuity across a structural edit is
unsupported; treat structural edits as an authoring operation. The expected
failure `anchor-continuity/structural-edit` records it. The native runtime
swaps with no crossfade (it fades only on device start, stop and switch).
The web player plays precompiled patches and issues no structural edits;
its only envelope is a smoothstep fade on start and stop.

## Build

```bash
make build          # C++ core, outputs build/libtropical.dylib
make lean           # Lean binaries: frontend (compiler + MCP server), diffcli, tropicalc, tropicaltest, tropicaltest-core, trustreport
make mcp-lean       # build C++ + Lean front door, then launch the MCP server
make validate       # build + lean + tools/ checks + tsc + tropicaltest(-core) + embedded objects + web build + bun test + ctest + metal_live smoke
make clean          # remove build directories
```

**Requirements:** CMake 3.20+, C++20, LLVM 22 (Homebrew: `/opt/homebrew/opt/llvm`;
the JIT-only core builds on LLVM ≥ 19, but `make build`/CI and the in-process
wasm emitter target 22), Lean 4 (via elan), Bun (for the surviving behavioral
suites). The wasm emitter (`TROPICAL_WASM_EMIT`, on by default in `make build`)
also needs lld (`brew install lld`) and LLVM ≥ 21 for its Triple-based codegen API;
it builds into its own library, `libtropical_wasm`, which only `diffcli` links.

## Test

```bash
cmake --build build -j4 && ctest --test-dir build   # C++ tests (JIT + C API, no audio device)
./lean/.lake/build/bin/tropicaltest                 # audio goldens + realization-variant equivalence
TROPICAL_ENGINE_CMD="./lean/.lake/build/bin/frontend --rpc" bun test   # WASM≡JIT + MCP behavioral
```

The compiler is the Lean `frontend` binary — there is no TS compiler and no
koffi FFI subprocess. `tropicaltest` (the built binary at
`./lean/.lake/build/bin/tropicaltest`) drives the goldens and the native
realization-variant equivalence directly through the engine. The bun suites
are the cross-backend and runtime-contract suites (`tests/web`), most of
which run the built `diffcli`, `tropicalc` and `frontend` binaries directly
(a few exercise the web runtime alone), and the MCP
protocol tests (`mcp/`), which speak to `frontend --rpc` through
`TROPICAL_ENGINE_CMD`.

**Run these binaries directly — never via `lake exe`.** `libtropical_wasm`
(the wasm emitter, linked only by `diffcli`) hard-links Homebrew's
`liblldWasm`, which in turn binds the absolute
`/opt/homebrew/opt/llvm/lib/libLLVM.dylib`. `lake exe` forces the Lean
toolchain's lib dir onto `DYLD_LIBRARY_PATH` so the process can find
`libleanshared`, and that shadows `libLLVM.dylib` *by leaf name* with Lean's
own bundled libLLVM — so `lake exe diffcli` dies at load with
`Symbol not found: …` referenced from `liblldWasm.dylib`. The built binary
instead resolves `libleanshared` via rpath (which only applies to `@rpath/…`
refs and never shadows the absolute Homebrew libLLVM), so it runs clean.
`libtropical` itself links LLVM statically and carries no lld, so the other
binaries (`frontend`, `tropicaltest`, …) load either way; the rule is one rule
for all of them, and `make validate` invokes `./lean/.lake/build/bin/…`
directly throughout and never `lake exe`. (Not a version mismatch — pinning
won't help; it's the `lake exe` DYLD environment. Run the binary, not the
wrapper.)

**If equivalence tests fail unexpectedly, clear the JIT cache first.**
`rm -rf ~/.cache/tropical/kernels` — the compiled-object cache is keyed by an
MD5 of the emitted LLVM IR text, in a directory named for libtropical's
build-id. Clearing the cache is cheap; chasing a phantom regression is not.

## Ideological backbone

If you want a single sentence to hang the whole codebase off:

> tropical's IR is a DAG-shaped operad — programs are typed signal-flow
> graphs with cycles rejected outright (there is no state primitive to
> break them through), and the compiler is a functor between this operad
> and the slot-operational operad consumed by the runtime.

That's not load-bearing vocabulary you have to use day-to-day, but it
*is* the shape of the system: programs are graphs, parallel composition
is the cartesian product, sequential composition is graph wiring,
feedback is forbidden at the source-language layer (any cycle is a
compile error at the boundary that constructs the graph — the session
compile, export's direct construction (`Ir/Cycles.lean`) — there is no
`reg`/`delay` escape hatch; recursive filtering of live/external input
is the ceded island, deferred to a future stateful sister runtime). The lowering is
what makes this concrete — and it is DIRECT, not a pipeline: the
authoring surface (`Sig = ExprId` with `BuildM` smart constructors) interns
directly into the trunk IR, so there is nothing left to progressively retire.
The historical
five-pass strata drop sequence (specialize → sumLower →
inlineInstances → arrayLower → identityElim) was retired 2026-07-25:
four of the five passes had no live producer for the structure they
existed to erase — the literate surface parser and generics that
produced it are gone, and `Sig` cannot spell it (a type-level fact).
Backends interpret the lowered graph into different runtime targets.

Reading the path from top to bottom:

```
arrow-combinator builders (Tropical.Stdlib / EmitArrow)  ·  MCP patch graphs  ·  tropical_program_2 JSON (load / export)
  │
  │  There is no surface language: the literate .md parser was retired,
  │  and the ELABORATOR WITH IT (2026-07-26) — there is no ParsedProgram
  │  and no name-resolution pass. The stdlib and new instruments are
  │  authored as arrow builders that `assemble` DIRECTLY into the
  │  resolved-IR DAG (EmitArrow.Sig → Nodes). The JSON front door is a
  │  PATCH BAY: `normalizeProgramFile` (lean/Tropical/Parse/Raise.lean,
  │  schema check + node/metadata split) → the session ingest
  │  (Session/Ingest.lean) walks the node directly — instances +
  │  wiring + params of REGISTERED types (a type-family member,
  │  `<family><size>`, is assembled and registered on first use —
  │  Family.lean). Ingest is the refusal site:
  │  a programDecl (a program body over the wire) dies with the
  │  retirement message; wire expressions are a TYPED inductive
  │  (Tropical.WireExpr — the decoder is the refusal site; no
  │  combinator/binder/state-op spellings exist) —
  │  the grammar you can spell is the language that compiles.
  ▼
resolved `Program` (lean/Tropical/Ir/Nodes.lean)
  DAG-shaped graph IR — cycles are not representable in a valid
  resolved program (they're rejected at every constructing boundary
  via Ir/Cycles.lean). There is no state primitive: kernels
  are closed-form `f(τ, params)`. (`reg`/`next`/`delay` are gone —
  there is no IR node for them and no way to author one; recursive
  feedback is the ceded island, deferred to a future stateful sister runtime.)
  │
  │  the direct lowering (lean/Tropical/Ir/Strata.lean — two named
  │  rewrites and a type boundary, not a pass pipeline):
  │  ────────────────────────────────────────
  │   assertAcyclic    — confirms the caller honored the contract
  │   inlineInstances  — OPTIONAL (opts.inlineNested): inner bodies lifted
  │                      in place; registration on the session path runs it,
  │                      so each type's nested instances are inlined, and only
  │                      the session root keeps its instances as kernel
  │                      boundaries  (InlineInstances.lean)
  │   identityElim     — categorical identity-law peephole  (IdentityElim.lean)
  │   toResolved       — the reachability GC (Strata/EArena.lean): copy the
  │                      evaluator-reachable graph into a fresh arena of the
  │                      SAME vocabulary (there is one expression type,
  │                      `ENode`; the former CNode/CoreArena twin dissolved
  │                      into it). No refusal remains here — retired
  │                      constructors are refused at raise and are
  │                      unspellable in the IR. Combinator programs are
  │                      authored in Lean — the host language is the
  │                      meta-level (Array.map builds coefficient tables at
  │                      assemble time); only structure a backend wants
  │                      AS DATA earns an IR node, the way `bankSum` did.
  ▼
resolved `Program` (lowered)
  scalar-only · monomorphic · acyclic · non-nested (inline path) ·
  DECISION-FREE: no combinator exists except `bankSum`, the bounded
  reduction that is itself the normal form for uniform indexed families
  (modal banks, reverbs, partial banks). Whether a bank is REALIZED as a
  `bankSum` region or unrolled is chosen at AUTHORING time, by the arrow
  modal builder reading the one shared flag (`Ir/BanksFlag.lean`,
  `TROPICAL_BANKS_UNROLL` — a debugging bisection, banked is the
  default); backends realize whatever arrives. Order preservation makes
  every realization bit-identical, floats included (no associativity
  precondition) — a theorem since slice 3c (`EmitArrow/BankOrder.lean` +
  `Ir/EmitBankLaws.lean`; trusted base = one named assumption,
  `REDUCE_REGION_EXECUTES_IN_ARRAY_ORDER`). One exception: cooperative
  Metal folds a wide (≥ 32) float bank as lane partials, which reassociates
  the sum and is held to the f32 tolerance instead. The waist of the
  hourglass: the smallest IR sufficient for any per-sample evaluator.
  `Sig` is a stable `ExprId` in this `ENode` trunk. Smart constructors
  intern children before parents in the active `BuildM`; other producers
  can use nodes such as `bool` and `arraySet`. All paths share one
  expression vocabulary and complete at the atomic `assemble` seam.
```

Sessions (the MCP/runtime view of a graph in flight) reuse the
per-program pipeline at the instance level — each instance type is
lowered once, at registration — and build the whole session
**directly into one synthetic root `Program`**
(`sessionToResolvedRoot`, no ParsedProgram round-trip). The root does not
run the inline or identityElim rewrites; it goes straight to the
`toResolved` type boundary (`checkResolvedArena`), keeping instances as
kernel boundaries:

```
SessionSt  (instances + wiring + graph outputs + params)
  │
  │  Session.compileStaged (lean/Tropical/Session/Compile.lean, with
  │  Lowering.lean and Compile.lean):
  │     each instance type was lowered once, at registration;
  │     liftIfNeeded lifts array-literal wires into anonymous `__wire_N` instances;
  │     assertSessionAcyclic, then the slotted root-program lowering:
  │       sessionToResolvedRoot: the session graph is already
  │         post-elaborate-shaped, so the resolved root `Program` is
  │         built DIRECTLY — instances → InstanceDecls linking each
  │         instance's already-resolved type snapshot, wires → `ENode`
  │         expressions (`wireExprToResolved`)
  │       → checkResolvedArena → partitionKernel → tropical_plan_7
  ▼
tropical_plan_7  (instance_functions[] + sinks[] + sources[])
```

**The IR is acyclic by construction.** There is no register to break a
cycle through, so every boundary that constructs a graph rejects them
(`Ir/Cycles.lean`): the session-acyclicity check
(`Lowering.assertSessionAcyclic`) is a plain "no cycles at all" rule, run in
the session-compile prologue (`Session/Compile.lean`, `buildSessionInput`)
before the root is built, and
`export_program`'s direct construction enforces the same contract. Nothing breaks cycles for you — there are no
per-wire delays, so wires add no latency, and a back-edge (in MCP
mutations or hand-written JSON) is a compile error, not a one-sample
feedback path. Recursive feedback on live/external input is the ceded
island, deferred to a future stateful sister runtime.

## What sits below the waist

Four targets consume the same typed `FlatPlan`; they are target
interpretations, not more source-language stages.

```
tropical_plan_7 / FlatPlan
  ├─ EmitLlvm → textual LLVM → OrcJitEngine::compile_ir_text → FlatRuntime
  ├─ EmitLlvm → the same LLVM → wasm32 TargetMachine + lld → browser player
  ├─ EmitLlvm → the same LLVM → TargetMachine for a triple → relocatable object
  │             (`diffcli compile-object --triple`: host by default; thumbv6m,
  │             thumbv7em-none-eabihf and wasm32 are gated)
  └─ EmitMsl  → MSL → MetalKernel → supported Apple live audio
```

The JIT uses f64 values (binary32 in an artifact compiled at `--float f32`,
below) plus exact integer rails, `int` (i64) and `int32` (i32, two's
complement, wrapping), and is the native reference and scope path.
WebAssembly and the relocatable objects share the LLVM semantics. Metal uses an f32
value path plus the same exact `int` and `int32` kinds; on Metal sessions the
JIT remains dual-loaded for `render_window` and reference comparisons.
Integer widths are meaning and hold on every target. Every integer op is
total, so no backend is handed undefined behaviour: `div`/`mod` by zero is 0,
`MIN / -1` is `MIN`, a shift amount is taken modulo the width, and float → int
saturates with NaN → 0 (`Ir/ConstFold.lean` is the definition,
`Semantics/Scalar.lean` the reference). `int32` never meets `int` or `float`
without an explicit cast (`toInt32`, `toInt`, `toFloat`). The compiler refuses
an implicit crossing at an op, an instance input or an output port.
`PlanDecode` and both emitters refuse a plan that spells one
(`FlatPlan.kindError?`).

`NumericProgramParser` is now a manifest reader. Lean owns code generation:
the C++ runtime receives textual LLVM plus plan metadata, compiles the text, and
publishes the resulting kernel. The parser's instruction graph does not
generate native code.

**The port.** The compiler's product is one typed pure kernel
(`design/typed-kernel.md`): `@tropical_kernel(ptr tau, ptr in_1.., ptr out)`
— `tau` the Q48.16 clock of each frame (`design/fixed-carrier.md`), one value
per `param:` slot, one frame-major output — with static shapes (a different
buffer length is a different artifact) and everything else inside the
function. A param is a float unless it declares an integer word (`int32` or
`int` with `frac_bits`, e.g. Q16.16), and the output is a float unless the
program's output is an `int32` (then `i32` with the output's declared
`frac_bits`); the kernel loads and stores those words as words, never
through a float (`design/typed-kernel.md`, "Typed ports"). A float is `f64`,
or `f32` in an artifact compiled at `--float f32` on the LLVM path
(`design/typed-kernel.md`, "The float format per target"). The manifest is
its type, `tropical_kernel_1`. The scope reads output channels of a separate
observation artifact of the same plan.

**Fixed-topology compilation.** Topology and structural selector changes
rebuild the synthetic root, lower, emit, and hot-swap. Ordinary parameter
changes write `param:<name>` slots without relowering. `FlatRuntime` carries
only `sample_index` across publication; it does not transfer registers, arrays,
or slots by name. Every slot starts from the fresh plan's defaults: the MCP
session puts its raw param values there, and companion slots reseed (see the
top of this file).

**Stage 0.** Parameter-only work is split off (`Ir/Stage0.lean`). On the JIT
and wasm it is the kernel's prologue, run once per kernel call before the
frame loop. A Metal artifact carries it as `stage0Ir`, a CPU pre-pass that
`FlatRuntime` runs at load and after every accepted param write.

There is no per-instance runtime gating: every included instance runs every
sample. Current timing data, split by parameter writes versus structural
recompiles, lives in `benchmarks/current_baseline/findings.md`.

## Equivalence gates

With the TS implementation gone there is no second implementation to
diff against — a differential proves *agreement*, not correctness.
Correctness is anchored by **frozen audio goldens**; the surviving
cross-checks pin target refinements and the JIT's realization variants:

- `tests/web/wasm_vs_jit.test.ts` — WASM and JIT agree sample-for-sample
  (`diffcli compile-wasm` vs. `diffcli render-bytes`), f64, integer and f32
  cases.
- `tests/web/web_plans_vs_jit.test.ts` — every precompiled artifact in
  `web/dist/patches/` matches the JIT output.
- `tests/web/metal_vs_jit.test.ts` — Metal meets the documented f32
  tolerance/SNR boundary against the f64 JIT.
- `tests/web/graph_wasm_vs_jit.test.ts` — playground PatchGraphs through
  `compile-wasm` vs. `render-graph` (the JIT), every output channel, plus
  the unsplit (`TROPICAL_STAGE0=0`) kernel against the stage-0 split one.
- `tests/web/param_dispatch_conformance.test.ts` — the same param-write
  sequence through the C++ socket data plane and through the Lean engine's
  `set_param` (two routes to the one native executor) renders
  byte-identical output, with the companion slots pinned to their closed
  forms; a patch-bay glide through the web `ParamWriter` matches the native
  host.
- `tests/web/render_ahead.test.ts` — with no knob moving, the browser
  player's render-ahead output equals the direct render, sample for sample.
- `tests/web/embedded_object.test.ts` and `tools/embedded_object.py` (in
  `make validate`) — `compile-object` for Cortex-M0+, Cortex-M4F at
  `--float f32`, host and wasm32: the manifests, no libcalls, and the
  refusals by name. `tools/test_embedded_object.py` holds the M0+ cycle
  bounds (shortest/longest path over the loop-free CFG) to the path
  enumeration they replaced, on the fixture objects and random graphs.
- `tropicaltest` (`lean/Tropicaltest.lean`, run as the built binary) — byte-for-byte
  audio goldens (`tests/golden/`) plus realization-variant equivalences
  *within* the JIT (a reduce region ≡ its unrolling, the typed stage-0 hoist
  ≡ the flow hoist), driven directly through the engine. `tropicaltest-core`
  runs the runtime-free subset with no libtropical linked.

The other `tests/web` suites pin single contracts: CLI flags, graph
compiles, the web runtime's params, typed ports, multichannel layout and
memory import, and the engine's compile handshake.

Any disagreement is a lowering or backend bug, but agreement alone does not
prove source semantics; see `design/trust-boundary.md`. The former
`make diff-*` differential harness (Lean-vs-TS) is gone along with the
TS implementation; there are no longer differential gates.

## Schema versions

Three distinct JSON schemas; do not confuse them.

| Schema | Produced by | Purpose |
|--------|-------------|---------|
| `tropical_program_2` | read by `lean/Tropical/Parse/Raise.lean` + `Session/Ingest.lean`; written by `Engine/ProgramIO/Export.lean` | The PATCH-BAY shape: instances of registered types + wiring + params, a body block of instanceDecls/paramDecls/outputAssigns. A `paramDecl` may declare `"discipline": "anchor"`, a pitch retuned without a phase jump, or `"discipline": "glide"` with `glide_dur_sec`, a value that ramps to each write (`design/host-param-dispatch.md`, "Patch-bay params"). The JSON front door for `load`/`merge` (and `save`/`export_program`'s output serialization). Program DEFINITIONS over the wire are retired — a programDecl is refused at ingest with the retirement message; wire expressions decode into the typed session grammar (`Tropical.WireExpr`), which cannot spell combinators/binders/state ops. An instance may name a type-family member, `<family><size>` (`PeriodicCatmullRom12`): ingest assembles it from the family's builder and registers it as an ordinary concrete type, so nothing past ingest sees a family (`lean/Tropical/Family.lean`, `design/type-family.md`). (Programs are authored as `Tropical.Stdlib`/EmitArrow arrow builders, not this schema.) |
| `tropical_plan_7`    | `lean/Tropical/Compile.lean` (`lean/Tropical/Plan.lean` schema) | The low-detail output: nested instance blocks plus `sinks[]`, `sources[]`, typed slots, stage metadata, bank/routed regions, and cooperative-Metal metadata where required. Lean emits LLVM/MSL from the typed plan. Serialized-plan entry points accept this schema only and reject older schemas and retired state/output carriers. See `design/compatibility-matrix.md`. |
| `tropical_kernel_1`  | `lean/Tropical/Kernel.lean` | The port manifest a host loads (`design/typed-kernel.md`): the kernel's inputs (`tau`, then the params with element type, `frac_bits` for an integer word, defaults and disciplines; a glide rides on its `#v1` companion, naming its param as `base`) and its output (element type, shape and channel names), rate, realization, with the `tropical_plan_7` plan nested for the gates. `tropicalc`, `diffcli compile-kernel` and `diffcli compile-object` write it; the C++ runtime and the web player read it. |

Going from the first to the second without losing meaning is exactly
what the session compile does (ingest → liftIfNeeded →
assertSessionAcyclic → sessionToResolvedRoot → checkResolvedArena →
partitionKernel). A
`tropical_program_2` file that carries a program body (`programDecl`)
or spells a retired construct in a wire (`fold`/`scan`/…, generics,
state ops) does not load: ingest refuses it with the retirement
message, and the session wire grammar has no spelling for the rest.
Nothing past the codec can carry it.

## Layout

The Lean `frontend` binary (`lean/.lake/build/bin/frontend`) is the
whole stack — compiler + session + runtime FFI + MCP server, one binary.

```
lean/                 Lean 4: the production compiler + MCP server (one binary)
  Main.lean           the MCP front door → the `frontend` binary
  Diffcli.lean        the `diffcli` CLI (compile / compile-wasm / compile-kernel / compile-object /
                        render-bytes / render-graph / render-sweep / render-metal / emit-ir / emit-msl)
  Tropicalc.lean      `tropicalc`: the compiler with no runtime linked (patch → plan, manifest, artifacts)
  Tropicaltest.lean   golden + native realization-variant equivalence runner
  TropicaltestCore.lean  `tropicaltest-core`: the gates that need no runtime
  TrustReport.lean    `trustreport`: renders design/trust-boundary.md from Tropical/Trust.lean
  ffi/                C shims: shim.c to libtropical, shim_wasm.c to libtropical_wasm (built by `make lean`)
  Tropical/
    Parse/            JSON ingest: Raise (normalizeProgramFile — the patch-bay
                        front door), Nodes (ScalarKind), OrderedJson (JsonV)
                        (the surface parser AND the elaborator are retired)
    Stdlib.lean       re-exports EmitArrow/Stdlib.lean
    EmitArrow/        the arrow authoring substrate (Sig, Term, Numerics, Spectral, Spline, Patch, Modal, Gong)
      Stdlib.lean       the stdlib as 20 arrow-combinator builders (`stdlibBuilders`) — the boot chain
    Ir/               lower → emit (authoring assembles directly; no elaborate)
      Strata.lean (the direct lowering) + Strata/{Basic,EArena,InlineInstances,IdentityElim}
      Core, Nodes, Cycles, Emit, CompileResolved, WireProgram, ConstFold
      Stage0 (binding-time split: audio + coefficient plan), EmitLlvm, EmitMsl
    Session/          the session as a pure state transformer (`SessionM`): Registry,
                        Ingest (the patch-bay walk), Compile (the session compile)
    Session.lean      `SessionSt`, the session state
    Lowering, Compile, Wiring   slot allocation + acyclicity, partition + plan assembly, port types
    Engine/           the engine's stateful shell: tool handlers, syncCompile + publish,
                        ProgramIO (save / export / load / merge)
    Playground/       PatchGraph vocabulary, decoder and graph → plan compiler (`--graph`)
    Plan.lean         tropical_plan_7 schema
    Kernel.lean       tropical_kernel_1: the typed kernel at the port
    PortFormat.lean   a port value's scalar kind and fixed-point format (`frac_bits`)
    Toolchain/        Wasm.lean: bindings over libtropical_wasm (IR → wasm module or object)
    Ffi.lean          FFI bridge to libtropical (Runtime, DAC)
    Semantics/        denotational semantics and the proofs (Expr, Strata, Plan, Staging, ModalUniverse)
    Exact/            the Exact carrier: interval bounds on formulas and constants
    Testing/          executable law and fixture checks
    Tropicaltest/     the gate modules behind `tropicaltest` / `tropicaltest-core`
    Trust.lean        the trust ledger (source of design/trust-boundary.md)
    Tools, Rpc, Serve, Resources, Frontend, …    MCP tool surface + RPC
engine/               C++: plan parsing, LLVM JIT, per-sample execution, audio output
  c_api/              Stable C API — the boundary between Lean and C++
  jit/                LLVM ORC JIT engine
  runtime/            FlatRuntime (plan loading, kernel execution)
  metal/              MetalKernel (the MSL backend's host)
  toolchain/          libtropical_wasm: IR → wasm32 module or relocatable object
  dac/                Audio output (RtAudio)
mcp/                  MCP behavioral tests (errors, wire_dac, type_family) + docs (CLAUDE.md, ERRORS.md)
web/                  WASM/browser backend (precompiled-patch player)
  runtime/            extractable runtime package: KernelManifest + layout + WasmKernel + ParamWriter
  host/               main thread: AudioContext, worklet node, renderer Worker
  worker/             render-ahead thread (owns the kernel)
  worklet/            audio thread: copies queued chunks out, underrun concealment
  site/               browser UI
  patches/            curated source patches; build_patches.ts → .wasm via `diffcli compile-wasm`,
                        manifest via `diffcli compile-kernel`
  dist/patches/       precompiled <slug>.wasm + <slug>.manifest.json (build output, not checked in)
patches/              Example patches (tropical_program_2 JSON)
playground/           Electron demo over `frontend --serve`
reversible/           Swift/macOS control surface over the served engine
tools/                layer, trust, artifact-parity, runtime-dep and embedded-object checks (`make validate`)
tests/                Cross-cutting test surface
  web/                bun suites: WASM/Metal ≡ JIT, shipped artifacts, embedded objects, player + CLI contracts
  fixtures/           Shared fixtures (flat plans, embedded-object patches, spectral, rounding_f32.ll)
  golden/             Audio goldens (cf/, embedded/, migration/), frozen MSL text (msl/),
                        and the per-program stdlib wire+port goldens (stdlib/)
design/               Architecture and design notes (architecture.md is authoritative; archive/ is historical)
benchmarks/           Dated performance studies, each with its data and findings
demos/                Python research and render scripts (modal, block carrier, gong, Karplus)
lib/                  Submodules: json (nlohmann), rtaudio
cmake/                Linker export lists and maps for libtropical / libtropical_wasm
```

Unit tests for the compiler live inside the Lean tree (the `tropicaltest` and
`tropicaltest-core` binaries). Most `tests/web` suites call the built Lean
binaries directly (a few exercise the web runtime alone); `mcp/` reaches
`frontend --rpc` through `TROPICAL_ENGINE_CMD`.

## Conventions

- Commit messages: `type(scope): description` (e.g., `fix(jit):`, `feat(lean):`, `refactor:`)
- Program types: PascalCase (`FixedSinOsc`, `SoftClip`, `ModalVoice`)
- Input/output names: lowercase (`freq`, `signal`, `out`, `saw`)
- C++ is header-heavy by design (templates, inlining for audio perf)
- JIT failures are fatal — no interpreter fallback on the audio path
  (cross-backend agreement is gated by `tests/web/wasm_vs_jit`)

## Don't bake in audio-specific assumptions where it's free not to

Tropical's v2 roadmap includes video synthesis, control-rate signals,
and multi-backend codegen at independent rates. Most of the
infrastructure to support that doesn't need to exist yet — but where
it costs nothing to be neutral, prefer neutral. The asymmetry: small
unforced assumptions today compound into many call-site refactors
when a second signal type or rate or backend arrives.

This is *hygiene*, not abstraction. Don't build generic frameworks
ahead of need; do avoid accidentally precluding generality.

Concrete forms:
- **Naming.** If a parameter is `rate` (just a rate), don't name it
  `sampleRate` — that bakes in "audio." If a slot's element type is
  configurable, don't name the field `audioValue`. Names that don't
  forbid generality cost nothing extra to write.
- **Element types.** Don't hardcode `double` as a slot/wire/array
  element type where the type is already parameterized or could
  trivially be. Audio-rate-double-precision is what v1 uses, but
  there's no reason for that to be load-bearing at every layer.
- **Hardware/timing assumptions.** Don't assume "44100" or "48000"
  or "block of 256 samples" in places where the actual sample rate
  / block size is already available as a parameter. The audio
  callback knows its own rate; pass it, don't redeclare it.
- **Cross-cutting concepts.** "Signal" and "wire" and "slot" are
  rate- and color-agnostic at the conceptual level. Keep them that
  way in code where it's free. The same goes for "kernel",
  "instance", "port" — these are not "audio kernels" / "audio
  ports" / "audio instances" by nature, they're nature-agnostic.

What this isn't a license to do: build abstract frameworks, define
type-level operad machinery, parameterize over backend types
speculatively. The cost-asymmetry is on **unforced** assumptions —
the things you'd be neutral about anyway if you weren't on autopilot.
Anything that requires a deliberate design choice (a new type
parameter, a new module, a new abstraction layer) should wait until
there's concrete evidence the abstraction pays off — typically: a
second concrete consumer.
