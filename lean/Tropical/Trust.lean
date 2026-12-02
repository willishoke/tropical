import Tropical.Proofs

/-!
# Tropical trusted-boundary ledger

This file is the machine-readable source of truth.  Runtime claims remain
ordinary data unless an actual Lean theorem symbol is recorded; the ledger
does not manufacture propositions for facts established by tests, inspection,
numeric tolerance, unsafe optimization, or external dependencies.
-/

namespace Tropical.Trust

inductive EvidenceKind where
  | theorem
  | executableGate
  | differential
  | golden
  | inspection
  | numericTolerance
  | unsafeOptimization
  | externalDependency
deriving BEq, Repr, Inhabited

inductive Status where
  | proved
  | evidenceBacked
  | open
  | external
  | scoped
deriving BEq, Repr, Inhabited

inductive Priority where
  | critical | high | medium | low
deriving BEq, Repr, Inhabited

structure Obligation where
  id : String
  statement : String
  evidence : Array EvidenceKind
  implementationPaths : Array String
  gateNames : Array String
  owner : String
  status : Status
  theoremSymbol : Option String := none
  limitation : String
  priority : Priority
deriving Repr, Inhabited

structure TrustSite where
  id : String
  path : String
  symbol : String
  target : Option String := none
  obligationId : String
  kind : String
deriving BEq, Repr, Inhabited

def knownGates : Array String := #[
  "lake-build:Tropical.Semantics",
  "lake-build:Tropical.Proofs",
  "modal-universe-history",
  "modal-oriented-patch", "block-algebra", "block-realize", "block-banked", "seam-sweep",
  "semantics-production-fixtures",
  "clock-algebra-theorems",
  "reduce-coverage",
  "routed-sum-coverage",
  "runtime-multichannel",
  "msl-goldens",
  "msl-column-guard",
  "msl-column-dup",
  "exact-carrier",
  "patch-goldens",
  "migration-goldens",
  "native-mode-equivalence",
  "wasm-vs-jit",
  "web-plans-vs-jit",
  "metal-vs-jit",
  "metal-ctest",
  "mcp-protocol",
  "patch-bay-refusal",
  "production-non-emission",
  "plan-schema-rejection",
  "current_module_process"
]

/-- Exactly the tracked Lean trust-escape surface. The arena-native authoring
    cutover removed the recursive pointer lowering, leaving no production Lean
    `unsafe def` or `implemented_by` site. -/
def productionTrustSites : Array TrustSite := #[]

def obligations : Array Obligation := #[
  { id := "MODAL_UNIVERSE_CANONICAL_COMMUTES"
    statement := "For the canonical deferred modal graph, lowering sources, authored-order heterogeneous stages, modalMix, branch clocks/addresses, and an enclosing clock context under live controls equals rendering the whole lowered forest in the one static universe frozen at the terminal coordinate."
    evidence := #[.theorem]
    implementationPaths := #["lean/Tropical/Semantics/ModalUniverse.lean"]
    gateNames := #["lake-build:Tropical.Semantics"]
    owner := "Modal semantics"
    status := .proved
    theoremSymbol := some "Tropical.Semantics.ModalUniverse.compileLive_eq_compileStatic_freeze"
    limitation := "This theorem is carrier-generic for the canonical stage model and faithfully states clock-context composition. It is not a refinement theorem for EmitArrow.PatchGraph or lowerModal."
    priority := .critical },
  { id := "PRODUCTION_MODAL_UNIVERSE_REFINES_CANONICAL"
    statement := "Production PatchGraph modal lowering and terminal realization refine the canonical whole-graph frozen-universe semantics for every admitted heterogeneous stage chain."
    evidence := #[.executableGate, .inspection]
    implementationPaths := #["lean/Tropical/EmitArrow/Patch.lean",
      "lean/Tropical/EmitArrow/Modal/Forest.lean",
      "lean/Tropical/EmitArrow/Modal/Block.lean",
      "lean/Tropical/EmitArrow/Modal/BlockRealize.lean",
      "lean/Tropical/EmitArrow/Modal/Oriented.lean",
      "lean/Tropical/EmitArrow/Modal/OrientedRealize.lean",
      "lean/Tropical/EmitArrow/Modal/FactoredTerminal.lean",
      "lean/Tropical/Tropicaltest/Modal.lean",
      "lean/Tropical/Tropicaltest/OrientedPatch.lean"]
    gateNames := #["modal-universe-history", "modal-oriented-patch",
      "block-algebra", "block-realize", "block-banked", "seam-sweep",
      "manual:production modal refinement review"]
    owner := "Modal compiler"
    status := .open
    limitation := "Production now retains an authored ordinary-room/gauge/phaser stage spine, binds live controls together at the true terminal, and carries plain sources through explicit future/past algebra with stable divided-difference and exact fused two-room/phaser routes. Causal spines with more than one nonterminal room now cross through the block-partial-fraction terminal (`lean/Tropical/EmitArrow/Modal/Block.lean`, `BlockRealize.lean`; gates `block-algebra`, `block-realize`, the `blockCompose` seam atom), which forms no `1/Δ` inside a runtime-near-equal cluster of up to three value classes and splits a larger cluster into its classes at the collected floor (total: nothing that lowered before stops lowering). The block terminal is bilateral: a room's past arm enters as the mirrored pole with the two-sided transform's sign, clusters never cross orientation, and past rows realize on the mirrored clock. The divided-difference families (paired, triple) land on the fixed i64 lane with a per-family option-E exponent from their sup bounds (`pairedLandExp`, `tripleLandExp`), no admission cap. Every plain spine now lowers through the block terminal except the two exact cost schedules (fused two-room, fused two-room-with-phaser), which keep their topologies; a gauge splits the spine into segments, the block terminal before it materializing to a collected bank at the status-quo floor. The block families settle to their control targets (`BlockTerminal.settled?`, the `Bank.settled?` discipline) and a dynamic landing rides invariant columns, so the whole coefficient plane hoists: a three-room 14-mode chain is ~6k audio instructions with 34 hoisted columns and renders on Metal at 86.6 dB against the f64 JIT. Full refinement remains open: arbitrary live source-frequency crossings need a declared pole envelope; phaser and live reverse/sway/gauge after bloom need the oriented Gamma bridge; and the bilateral live-gauge cost/backend envelope is not qualified."
    priority := .critical },
  { id := "EXPR_ARENA_DENOTATION_STABLE"
    statement := "For every carrier algebra and environment, extending a well-formed ExprArena preserves the direct denotation of every addressable existing root."
    evidence := #[.theorem]
    implementationPaths := #["lean/Tropical/Ir/Nodes.lean",
      "lean/Tropical/Semantics/Environment.lean",
      "lean/Tropical/Semantics/Arena.lean",
      "lean/Tropical/Semantics/Expr.lean"]
    gateNames := #["lake-build:Tropical.Semantics", "semantics-production-fixtures"]
    owner := "Lean semantics"
    status := .proved
    theoremSymbol := some "Tropical.Semantics.denoteExpr_extends"
    limitation := "The production compiler authors ExprIds directly, so there is no source-tree lowering refinement obligation. Backend execution remains separate."
    priority := .critical },
  { id := "TO_RESOLVED_PRESERVES_PROGRAM_DENOTATION"
    statement := "Every successful reachable EArena.toResolved conversion preserves recursive source-program denotation in the returned CoreProgram for every supported carrier and invocation."
    evidence := #[.theorem]
    implementationPaths := #["lean/Tropical/Ir/Strata/EArena.lean",
      "lean/Tropical/Semantics/Program.lean",
      "lean/Tropical/Semantics/Strata.lean"]
    gateNames := #["lake-build:Tropical.Semantics"]
    owner := "Lean semantics"
    status := .proved
    theoremSymbol := some "Tropical.Semantics.toResolved_preserves_denotation"
    limitation := "The theorem covers the reachable source-to-Core strata exit, including recursive instances and refusal behavior. CoreProgram-to-FlatPlan compilation and backend execution remain separate obligations."
    priority := .critical },
  { id := "CORE_TO_PLAN_PRESERVES_DENOTATION"
    statement := "Every successful compilation of a resolved CoreProgram to a FlatPlan (Ir.Emit hash-consing, CSE, and temp/slot allocation; CompileResolved per-instance packing; the session partition and plan assembly) preserves the program's denotation under Plan execution."
    evidence := #[.executableGate, .golden, .inspection]
    implementationPaths := #["lean/Tropical/Ir/Emit.lean",
      "lean/Tropical/Ir/CompileResolved.lean", "lean/Tropical/Compile.lean",
      "lean/Tropical/Semantics/Plan.lean"]
    gateNames := #["patch-goldens", "production-non-emission",
      "manual:CoreProgram-to-FlatPlan compile review"]
    owner := "Lean compiler"
    status := .open
    limitation := "No whole-compiler theorem is stated. Only fragments are proved (the bank-order, routed-sum, and clock-rail compile lemmas under REDUCE_REGION_EXECUTES_IN_ARRAY_ORDER, ROUTED_SUM_PRESERVES_AUTHORED_ORDER, and CLOCK_RAIL_IS_EXACT), each from premises the recursive compileNode must supply; the universal compileNode invariant and its composition with TO_RESOLVED_PRESERVES_PROGRAM_DENOTATION remain open. Frozen goldens constrain behavior on a finite corpus only."
    priority := .critical },
  { id := "STAGE_SIGNATURE_CLASSIFICATION_IS_CONSERVATIVE"
    statement := "For every generated well-formed expression DAG, an intern-time StageSig upper bound guarantees equal direct denotation in environments that agree through that stage."
    evidence := #[.theorem]
    implementationPaths := #["lean/Tropical/Semantics/Staging.lean"]
    gateNames := #["lake-build:Tropical.Proofs"]
    owner := "Staging semantics"
    status := .proved
    theoremSymbol := some "Tropical.Semantics.Staging.stageSig_sound"
    limitation := "This proves value-level noninterference for generated signatures. Moving Plan instructions and publishing coefficient state are separate refinement obligations."
    priority := .critical },
  { id := "STAGE0_TYPED_SPLIT_REFINES_PLAN"
    statement := "Every successful nontrivial typed Stage0 split reaches the same final Plan observation as direct execution under the documented coefficient-publication protocol."
    evidence := #[.theorem, .executableGate, .inspection]
    implementationPaths := #["lean/Tropical/Ir/Stage0.lean",
      "lean/Tropical/Ir/Stage0Laws.lean", "lean/Tropical/Testing/StagingLaws.lean"]
    gateNames := #["lake-build:Tropical.Proofs", "patch-goldens", "msl-column-dup",
      "manual:Stage0 publication simulation review"]
    owner := "Staging semantics"
    status := .open
    limitation := "Tropical.Ir.Stage0.hoistTyped_refines_of_state_publication proves the observation conclusion only from an explicit StatePublicationRefines premise. Alignment refusal, identity, and multichannel interface preservation are proved, but the actual nontrivial rewrite has not yet been shown to establish the final-state relation."
    priority := .critical },
  { id := "CLOCK_RAIL_IS_EXACT"
    statement := "Per sample, runtime integer rail operations implement the Int denotation modulo the documented i64 image and shift/mask headroom rules."
    evidence := #[.theorem, .inspection, .golden]
    implementationPaths := #["lean/Tropical/EmitArrow/ClockAlgebra.lean",
      "lean/Tropical/EmitArrow/ClockPlanLaws.lean",
      "lean/Tropical/Semantics/Plan.lean", "lean/Tropical/Ir/EmitLlvm.lean",
      "lean/Tropical/Ir/EmitMsl.lean"]
    gateNames := #["lake-build:Tropical.Proofs", "clock-algebra-theorems",
      "patch-goldens"]
    owner := "Backend correctness"
    status := .open
    limitation := "Tropical.EmitArrow.compileClockRail_refines projects an assumed CompileResultRefinesScalar witness; it does not establish constructor compilation. The arena-native identities, signed-i64 image laws, and declared tau source lookup are proved, while whole compileNode constructor closure and correspondence from Plan execution to emitted LLVM/MSL integer execution remain open."
    priority := .critical },
  { id := "REDUCE_REGION_EXECUTES_IN_ARRAY_ORDER"
    statement := "JIT and wasm execute bank bodies at increasing indices with a scalar left fold and a dynamic count clamped to the static capacity. MSL does the same, except in a cooperative Metal plan: a top-level float or i64 region of static capacity at least Plan.metalCoopReduceThreshold (32) with a constant initial value runs strided per-lane partials from the additive identity, and lane 0 then folds the initial value and the partials in lane order. For i64 that equals the array-order fold; for float it reassociates it, deterministically for a given threadgroup width."
    evidence := #[.theorem, .executableGate, .inspection, .numericTolerance]
    implementationPaths := #["lean/Tropical/EmitArrow/BankOrder.lean",
      "lean/Tropical/Semantics/Expr.lean", "lean/Tropical/Semantics/Plan.lean",
      "lean/Tropical/Ir/EmitBankLaws.lean", "lean/Tropical/Ir/BankPlanLaws.lean",
      "engine/jit/OrcJitEngine.cpp", "lean/Tropical/Ir/EmitMsl.lean",
      "lean/Tropical/Plan.lean"]
    gateNames := #["lake-build:Tropical.Proofs", "reduce-coverage",
      "msl-column-guard", "metal-vs-jit", "manual:backend reduce-loop inspection"]
    owner := "Backend correctness"
    status := .open
    limitation := "Tropical.Ir.Emit.denoteExpr_bank_authored_order proves direct source order. Separately, Tropical.Ir.Emit.compileBankSum_execReductionRegion connects a successful stream to execReductionRegion only when recursive body compilation supplies delimiter balance, prefix closure, and freshness. Composition with source denotation, the universal compileNode invariant, and Plan-to-JIT/wasm/MSL execution refinement remain open. The order theorems describe the array-order fold, so they do not cover Metal's cooperative float banks, which are held to the Metal f32 tolerance contract instead."
    priority := .critical },
  { id := "ROUTED_SUM_PRESERVES_AUTHORED_ORDER"
    statement := "Routed reductions map each item once and fold active contributions per output in authored item/emit order; cooperative Metal may parallelize the map but not reassociate the gather."
    evidence := #[.theorem, .executableGate, .inspection]
    implementationPaths := #["lean/Tropical/Semantics/Environment.lean",
      "lean/Tropical/Semantics/Expr.lean", "lean/Tropical/Semantics/Plan.lean",
      "lean/Tropical/Ir/RoutedSumLaws.lean", "lean/Tropical/Ir/EmitLlvm.lean",
      "lean/Tropical/Ir/EmitMsl.lean", "engine/metal/MetalKernel.mm"]
    gateNames := #["lake-build:Tropical.Proofs", "routed-sum-coverage",
      "metal-ctest", "manual:routed backend inspection"]
    owner := "Backend correctness"
    status := .evidenceBacked
    limitation := "Tropical.Ir.Emit.denoteExpr_routed_authored_order proves direct authored item/emit order. Separately, Tropical.Ir.Emit.compileRoutedSum_execRoutedRegion connects a successful stream to execRoutedRegion only when recursive mapped-value compilation supplies routed-depth safety, prefix closure, and freshness. Composition with source denotation and the universal compileNode discharge remain open; LLVM, Metal compiler, driver, and hardware execution remain external refinement assumptions."
    priority := .critical },
  { id := "LLVM_TEXT_EXECUTES_PLAN"
    statement := "Generated LLVM implements tropical_plan_7 instruction, source, instance, and sink semantics."
    evidence := #[.executableGate, .golden, .inspection]
    implementationPaths := #["lean/Tropical/Ir/EmitLlvm.lean", "engine/jit/OrcJitEngine.cpp", "engine/runtime/NumericProgramParser.hpp"]
    gateNames := #["patch-goldens", "native-mode-equivalence", "manual:LLVM emitter review"]
    owner := "JIT backend"
    status := .open
    limitation := "Broad executable evidence exists, but neither LLVM text nor LLVM's optimizer has a mechanized refinement proof."
    priority := .critical },
  { id := "MSL_EXECUTES_PLAN_WITHIN_NUMERIC_CONTRACT"
    statement := "Generated MSL implements the plan within the documented f32 SNR contract."
    evidence := #[.numericTolerance, .differential, .golden, .inspection]
    implementationPaths := #["lean/Tropical/Ir/EmitMsl.lean", "engine/metal/MetalKernel.mm", "tests/web/metal_vs_jit.test.ts"]
    gateNames := #["metal-vs-jit", "metal-ctest", "msl-goldens"]
    owner := "Metal backend"
    status := .evidenceBacked
    limitation := "Evidence is tolerance-based and hardware-dependent; it is not exact equality or a proof of Metal compiler behavior."
    priority := .high },
  { id := "INDEPENDENT_OUTPUT_CHANNEL_LAYOUT"
    statement := "Plan sinks publish independent logical channels and native, wasm, and Metal kernels expose the declared image as frame-major interleaved samples while advancing clocks in frames."
    evidence := #[.theorem, .executableGate, .inspection]
    implementationPaths := #["design/stereo-output-contract.md",
      "lean/Tropical/Plan.lean", "lean/Tropical/PlanDecode.lean",
      "lean/Tropical/Semantics/Plan.lean",
      "lean/Tropical/Ir/EmitLlvm.lean", "lean/Tropical/Ir/EmitMsl.lean",
      "engine/runtime/FlatRuntime.cpp", "engine/dac/TropicalDAC.hpp",
      "web/worklet/processor.ts"]
    gateNames := #["runtime-multichannel", "current_module_process",
      "metal-ctest", "manual:device channel-layout review"]
    owner := "Audio output"
    status := .evidenceBacked
    limitation := "The Plan reference semantics and layout validation are machine checked, and native/web/Metal mappings have executable coverage. Backend refinement, physical device negotiation, callback deadlines, and the fixed-width live Metal queue boundary remain host/runtime obligations."
    priority := .critical },
  { id := "METAL_CALLBACK_CONSUMES_PREPARED_EPOCHS"
    statement := "Live Metal submits and waits only on its render worker; the audio callback copies exact-tagged prepared tiles and activates old-before-E/new-at-E or fails silent."
    evidence := #[.executableGate, .differential, .inspection]
    implementationPaths := #["engine/runtime/EpochTileQueue.hpp", "engine/metal/MetalRenderWorker.cpp", "engine/runtime/FlatRuntime.hpp", "engine/metal/MetalKernel.mm"]
    gateNames := #["metal-ctest", "manual:Metal callback source review"]
    owner := "Metal runtime"
    status := .evidenceBacked
    limitation := "Finite stress, differential replay, and source inspection constrain ownership and activation behavior; they do not prove Metal scheduling deadlines, so release qualification remains hardware-scoped."
    priority := .critical },
  { id := "WASM_SHARES_LLVM_SEMANTICS"
    statement := "The wasm artifact is emitted from the same LLVM instruction semantics and remains sample-equivalent to native JIT on the gated corpus."
    evidence := #[.differential, .executableGate]
    implementationPaths := #["engine/jit/OrcJitEngine.cpp", "tests/web/wasm_vs_jit.test.ts", "tests/web/web_plans_vs_jit.test.ts"]
    gateNames := #["wasm-vs-jit", "web-plans-vs-jit"]
    owner := "Wasm backend"
    status := .evidenceBacked
    limitation := "Same producer narrows implementation drift; target-specific LLVM and linker behavior remain external."
    priority := .high },
  { id := "EXACT_FORMULA_APPROXIMATION"
    statement := "The Exact carrier bounds rounding of implemented formulas and shipped constants."
    evidence := #[.theorem, .executableGate]
    implementationPaths := #["lean/Tropical/Exact", "lean/Tropical/Tropicaltest/Exact.lean"]
    gateNames := #["exact-carrier"]
    owner := "Numeric semantics"
    status := .scoped
    limitation := "The interval results do not yet bound distance from the true transcendental functions over their complete domains."
    priority := .high },
  { id := "HOST_PARAM_DISCIPLINES"
    statement := "The native executor (FlatRuntime::dispatch_param_sync, reached by the socket route and the Lean set_param route) and the web ParamWriter apply the plan's re-anchoring formulas and slot order; Metal recomputes the whole transaction at its exact audible activation epoch E."
    evidence := #[.differential, .executableGate, .inspection]
    implementationPaths := #["lean/Tropical/Engine", "engine/runtime/FlatRuntime.cpp", "engine/runtime/FlatRuntime.hpp", "web/runtime/params.ts", "tests/web/param_dispatch_conformance.test.ts", "mcp"]
    gateNames := #["mcp-protocol", "metal-ctest", "manual:host re-anchor inspection"]
    owner := "Host integration"
    status := .open
    limitation := "A hot-swap carries only the sample index: every slot, companions included, starts from the new plan's defaults, and no host reapplies companions, so continuity across a structural edit is unsupported (anchored #phase returns to 0, glides snap to their target, the playground's velocity and tau_base return to 1 and 0). A playground modal-control glide measures on the master clock while the host stamps #t0 in sample index, so with a nonzero tau_base the write lands as a step. On Metal an anchored write is not phase-exact (the slot-driven increment is computed in f32). These are expected failures or known issues, not refinements; retarget exactness is established by finite replay and stress."
    priority := .high },
  { id := "CACHE_KEY_COHERENCE"
    statement := "Every semantic execution change invalidates cached native kernels."
    evidence := #[.inspection, .executableGate]
    implementationPaths := #["engine/jit/OrcJitEngine.cpp", "engine/runtime/FlatRuntime.cpp"]
    gateNames := #["manual:cache key and build-id inspection"]
    owner := "JIT runtime"
    status := .open
    limitation := "The plan hash plus dylib build id does not automatically protect a runtime-only behavior change when a stale dylib remains installed."
    priority := .high },
  { id := "EXTERNAL_TOOLCHAIN"
    statement := "Lean core arithmetic, LLVM/lld, Metal, RtAudio, and Turnstile are distinct external trusted dependencies."
    evidence := #[.externalDependency, .executableGate]
    implementationPaths := #["lean/lean-toolchain", "lean/lakefile.toml", "CMakeLists.txt", "lib/rtaudio"]
    gateNames := #["patch-goldens", "wasm-vs-jit", "metal-ctest", "mcp-protocol"]
    owner := "Build and release"
    status := .external
    limitation := "Pinning and tests constrain versions; they do not verify the implementations of external compilers, frameworks, drivers, or hardware."
    priority := .high },
  { id := "SERIALIZED_PLAN_SCHEMA_IS_PLAN_7_ONLY"
    statement := "Serialized plan entry points accept tropical_plan_7 only and reject retired schema carriers instead of translating or ignoring them."
    evidence := #[.inspection, .executableGate]
    implementationPaths := #["engine/runtime/FlatRuntime.cpp", "engine/runtime/NumericProgramParser.hpp", "lean/Tropical/PlanDecode.lean"]
    gateNames := #["production-non-emission", "plan-schema-rejection",
      "current_module_process", "manual:serialized-plan boundary review"]
    owner := "Compatibility"
    status := .evidenceBacked
    limitation := "Canonical plan 7 deliberately permits omission of fields whose current defaults are part of the encoder contract, including fused compilation mode, mono output_channel_count, the tau/rate source pair, empty child/instruction arrays, zero loop ids, and the ordinary sample-thread Metal execution description."
    priority := .medium },
  { id := "FROZEN_AUDIO_GOLDENS_ANCHOR_CORRECTNESS"
    statement := "Frozen audio hashes are the independent behavioral anchor after retirement of the TypeScript compiler."
    evidence := #[.golden, .executableGate]
    implementationPaths := #["tests/golden", "lean/Tropicaltest.lean"]
    gateNames := #["patch-goldens", "migration-goldens"]
    owner := "Audio correctness"
    status := .evidenceBacked
    limitation := "Goldens sample a finite corpus and preserve historical output; they do not prove untested programs correct."
    priority := .high },
  { id := "CYCLE_REFUSAL_AT_CONSTRUCTION_BOUNDARIES"
    statement := "Every production graph-construction boundary rejects cycles because the closed-form IR has no delay/state primitive."
    evidence := #[.theorem, .executableGate, .inspection]
    implementationPaths := #["lean/Tropical/Ir/Cycles.lean", "lean/Tropical/Engine/Compile.lean", "lean/Tropical/Engine/ProgramIO/Export.lean"]
    gateNames := #["patch-bay-refusal", "mcp-protocol"]
    owner := "Compiler front door"
    status := .evidenceBacked
    limitation := "Acyclicity checks cover current constructors; new construction boundaries must register their own gate and ledger update."
    priority := .high }
]

private def evidenceName : EvidenceKind → String
  | .theorem => "theorem"
  | .executableGate => "executable gate"
  | .differential => "differential"
  | .golden => "golden"
  | .inspection => "inspection"
  | .numericTolerance => "numeric tolerance"
  | .unsafeOptimization => "unsafe optimization"
  | .externalDependency => "external dependency"

private def statusName : Status → String
  | .proved => "proved"
  | .evidenceBacked => "evidence-backed"
  | .open => "open"
  | .external => "external"
  | .scoped => "scoped"

private def priorityName : Priority → String
  | .critical => "critical"
  | .high => "high"
  | .medium => "medium"
  | .low => "low"

private def join (separator : String) (items : Array String) : String :=
  String.intercalate separator items.toList

private def renderedPaths (paths : Array String) : String :=
  join ", " (paths.map fun path => s!"`{path}`")

private def renderObligation (entry : Obligation) : String :=
  let formal := match entry.theoremSymbol with
    | some symbol => s!"- Formal symbol: `{symbol}`\n"
    | none => "- Formal symbol: none\n"
  let evidence := join ", " (entry.evidence.map evidenceName)
  let gates := join ", " (entry.gateNames.map fun gate => "`" ++ gate ++ "`")
  s!"## {entry.id}\n\n" ++
  s!"{entry.statement}\n\n" ++
  s!"- Status: {statusName entry.status}\n" ++
  s!"- Priority: {priorityName entry.priority}\n" ++
  s!"- Owner: {entry.owner}\n" ++
  s!"- Evidence: {evidence}\n" ++
  formal ++
  s!"- Implementation: {renderedPaths entry.implementationPaths}\n" ++
  s!"- Gates: {gates}\n" ++
  s!"- Limitation: {entry.limitation}\n"

/-- Deterministic, complete human report generated from `obligations`. -/
def renderMarkdown : String :=
  "# Trusted boundary ledger\n\n" ++
  "_Generated from `lean/Tropical/Trust.lean`; do not edit this file by hand._\n\n" ++
  "Only entries with status `proved` and a checked theorem symbol are formal proofs. " ++
  "Runtime execution, numeric tolerances, external tools, and unsafe refinements remain explicit obligations.\n\n" ++
  "## Adding an obligation\n\n" ++
  "Add one owned entry to `obligations`, use only maintained gate names (or an explicit `manual:` gate), " ++
  "and regenerate this report with `trustreport --write`. A new production `unsafe def` or " ++
  "`implemented_by` marker must also add one typed `productionTrustSites` row; " ++
  "`tools/audit_trust_sites.py` makes an unledgered or stale site fail validation.\n\n" ++
  join "\n" (obligations.map renderObligation)

/-- Stable TSV projection consumed by the filesystem audit. -/
def renderTrustSites : String :=
  join "" (productionTrustSites.map fun site =>
    let target := site.target.getD ""
    s!"{site.kind}\t{site.path}\t{site.symbol}\t{target}\n")

private def isKnownGate (gate : String) : Bool :=
  gate.startsWith "manual:" || knownGates.contains gate

private def obligationExists (id : String) : Bool :=
  obligations.any (·.id == id)

/-- Pure audit used both by the library theorem below and the ordinary test
    runner.  Filesystem discovery of trust sites is a documented companion
    shell check; the checked list here makes omissions and ownership queryable. -/
def auditLedger : Array String := Id.run do
  let mut errors := #[]
  for entry in obligations do
    if (obligations.filter (·.id == entry.id)).size != 1 then
      errors := errors.push s!"duplicate obligation id: {entry.id}"
    if entry.id.isEmpty then errors := errors.push "empty obligation id"
    if entry.owner.isEmpty then errors := errors.push s!"ownerless obligation: {entry.id}"
    if entry.statement.isEmpty then errors := errors.push s!"missing statement: {entry.id}"
    if entry.implementationPaths.isEmpty then
      errors := errors.push s!"missing implementation path: {entry.id}"
    if entry.evidence.isEmpty then errors := errors.push s!"missing evidence: {entry.id}"
    for gate in entry.gateNames do
      if !isKnownGate gate then errors := errors.push s!"unknown gate '{gate}' on {entry.id}"
    if entry.status == .proved then
      if entry.theoremSymbol.isNone then
        errors := errors.push s!"proved without theorem symbol: {entry.id}"
      if !(entry.evidence.contains .theorem) then
        errors := errors.push s!"proved without theorem evidence: {entry.id}"
  for site in productionTrustSites do
    if (productionTrustSites.filter (·.id == site.id)).size != 1 then
      errors := errors.push s!"duplicate trust site id: {site.id}"
    if site.path.isEmpty || site.symbol.isEmpty || site.kind.isEmpty then
      errors := errors.push s!"incomplete trust site: {site.id}"
    if !obligationExists site.obligationId then
      errors := errors.push s!"unowned trust site: {site.id}"
  if !productionTrustSites.isEmpty then
    errors := errors.push "production Lean trust-site inventory must be empty after the arena-native cutover"
  return errors

theorem ledger_audit_passes : auditLedger = #[] := by native_decide

end Tropical.Trust
