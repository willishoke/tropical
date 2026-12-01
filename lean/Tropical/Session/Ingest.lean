import Tropical.Session.Monad
import Tropical.Session.Registry
import Tropical.Parse.Raise

/-!
# Session.Ingest — v2 load and merge, over the session state

Parse a `tropical_program_2` document through the ordered `JsonV` reader and
fold it into the session. The normalized v2 node is walked directly with key
order preserved by `JsonV`. Instances resolve only through registered
concrete types, and wires decode into the closed `WireExpr` grammar. The
document is a PATCH BAY: `programDecl` is refused at ingest because programs
are authored in Lean (arrow builders). Boundary failures retain their stable
`internal_error` messages.

`resolveInstanceMeta` is shared with the engine's instance tools, which is
why it carries both failure shapes.
-/

namespace Tropical.Session

open Lean (Json toJson)
open Tropical.Parse (JsonV)

structure InstanceResolution where
  typeArgs : Option Json
  programMeta : ProgMeta
  resolvedIdx? : Option Tropical.Ir.ProgramIdx

def InstanceResolution.toInstanceInfo
    (resolved : InstanceResolution) (baseTypeName : String) : InstanceInfo := {
  baseTypeName
  typeArgs := resolved.typeArgs
  progMeta := resolved.programMeta
  resolvedIdx := resolved.resolvedIdx? }

/-- The type families, for an unknown-type message: empty when there are
    none. Names only, so the message stays within the envelope's 200
    characters as families are added; `list_programs` carries each range. -/
private def familiesHint (st : SessionSt) : String :=
  if st.families.isEmpty then ""
  else
    let names := st.families.map (·.name)
    s!". Type families (a member is <family><size>): {String.intercalate ", " names.toList}"

/-- A type-family spelling that names no member (bare family name, size out
    of range, leading zeros), already classified: its refusal, in the ingest
    shape (`internal_error`) or the tool shape (`invalid_value` on `program`;
    a range miss carries the range as a predicate). -/
private def refuseFamilySpelling (lookup : FamilyLookup)
    (programName programParam : String) (toolEnvelopes : Bool) : SessionM Unit := do
  let some msg := familyRefusal lookup programName
    | pure ()
  if !toolEnvelopes then internalError msg
  match lookup with
  | .outOfRange f size =>
    throwPredicate .invalidValue programParam (Json.str programName)
      s!"size of type family '{f.name}' in range"
      (some (Json.mkObj [("min", toJson f.sizeMin), ("max", toJson f.sizeMax)]))
      (size.map toJson) (message := some msg)
  | _ =>
    throwBare .invalidValue msg (param := some programParam)
      (value := some (Json.str programName))

/-- Resolve a program name (+ optional type args) to instance metadata
    plus the typed-store snapshot for the resolved program. Concrete
    programs take the store's current mapping for the name; no program
    declares type parameters, so `type_args` must be absent or empty.

    A name that is a type-family member (`PeriodicCatmullRom12`) and not yet
    registered is assembled and registered first (`registerFamilyMember`),
    then resolves like any concrete type. A family spelling that names no
    member is refused (`refuseFamilySpelling`) before anything is built.

    `toolEnvelopes := false` selects the LOAD/MERGE ingest path's
    failure shape: a plain `internal_error` carrying the message
    (`Unknown program type '…'. Known: …`), as `mcp/ERRORS.md` documents
    for file ingest, instead of the tool-call `unknown_program` enum. -/
def resolveInstanceMeta (programName : String)
    (typeArgs : Option Json) (programParam : String)
    (toolEnvelopes : Bool := true) :
    SessionM InstanceResolution := do
  let st ← get
  if (st.programs.get? programName).isNone then
    match lookupFamily st.families programName with
    | .member f size => registerFamilyMember f size
    | .none => pure ()
    | lookup => refuseFamilySpelling lookup programName programParam toolEnvelopes
  let st ← get
  match st.programs.get? programName with
  | none =>
    -- The options list is concrete names first, then every catalog name
    -- (concrete ones repeat): the documented `unknown_program` shape. A name
    -- ending in a size adds each family's member at that size, so a misspelt
    -- member is suggested at the size it was written with.
    let concrete := st.catalogOrder.filter fun n =>
      (st.programs.get? n).isSome
    -- A size on a registered type that is not a family (`VCA3`).
    let noSize := match splitSizeSuffix programName with
      | some (stem, _) =>
        if (st.programs.get? stem).isSome then s!". '{stem}' is not a type family and takes no size"
        else ""
      | none => ""
    if !toolEnvelopes then
      let known := String.intercalate ", " (concrete ++ st.catalogOrder).toList
      internalError s!"Unknown program type '{shownName programName}'{noSize}. Known: {if known.isEmpty then "(none)" else known}{familiesHint st}"
    let options := concrete ++ st.catalogOrder ++ familySpellingsAt st.families programName
    let suggestion := match nearestMatch programName options with
      | some s => s!". Did you mean '{s}'?"
      | none => ""
    -- The family list only when there is no suggestion and it fits the
    -- envelope's 200 characters; `list_programs` always carries it.
    let base := s!"Invalid {programParam}: {(Json.str (shownName programName)).compress}{noSize}"
    let withFamilies := base ++ familiesHint st
    let message := if suggestion.isEmpty && withFamilies.length ≤ 200 then withFamilies
      else base ++ suggestion
    throwEnum .unknownProgram programParam (Json.str programName) options
      (message := some message)
  | some pm =>
    -- No generics: no program declares `type_params`, so `type_args` is always
    -- rejected. Return the concrete metadata + its resolved snapshot.
    match typeArgs with
    | some ta =>
      let keys := match ta with
        | .obj m => String.intercalate ", " (m.toList.map Prod.fst)
        | _ => ""
      if keys.isEmpty then pure {
        typeArgs := none
        programMeta := pm
        resolvedIdx? := st.resolvedByName.get? programName }
      else if !toolEnvelopes then
        internalError s!"Program '{programName}' does not declare type_params; got type_args: {keys}"
      else
        throwBare .invalidTypeArgs
          (s!"Program '{programName}' does not declare type_params; got type_args: {keys}")
          (param := some "type_args") (value := some ta)
    | none => pure {
        typeArgs := none
        programMeta := pm
        resolvedIdx? := st.resolvedByName.get? programName }

-- ── v2 ingest (load / merge) ─────────────────────────────────────────────────

private def jvBodyEntries (node : JsonV) (k : String) : Array JsonV :=
  match (node.getField? "body").bind (·.getField? k) with
  | some (.arr items) => items
  | _ => #[]

private def jvStr? (j : JsonV) (k : String) : Option String :=
  match j.getField? k with
  | some (.str s) => some s
  | _ => none

private def jvOp? (j : JsonV) : Option String := jvStr? j "op"

private def jvChannel (j : JsonV) (context : String) : SessionM Nat :=
  match j.getField? "channel" with
  | none | some .null => pure 0
  | some (.num n) =>
    let value := n.toFloat
    if value >= 0 && value == value.floor then
      pure value.toUInt64.toNat
    else
      internalError s!"{context}: dac.out channel must be a non-negative integer"
  | some _ =>
    internalError s!"{context}: dac.out channel must be a non-negative integer"

/-- Resolve a body dac-wire expression (port of
    `resolveDacWireExprToGraphOutput`; exact messages). -/
private def resolveDacWire (st : SessionSt) (expr : JsonV)
    (context : String) : SessionM (String × String) := do
  match expr with
  | .obj _ =>
    if jvOp? expr != some "ref" then
      internalError s!"{context}: dac.out wire requires expr.op === 'ref'; got '{(jvOp? expr).getD "undefined"}'."
    let some instName := jvStr? expr "instance"
      | internalError s!"{context}: dac.out wire ref.instance must be a string"
    let some info := st.findInstance? instName
      | internalError s!"{context}: dac.out wire references unknown instance '{instName}'."
    let outNames := info.progMeta.outputNames
    match expr.getField? "output" with
    | some (.num n) =>
      let i := n.toFloat.toUInt64.toNat
      if n.toFloat < 0 || i ≥ outNames.size then
        internalError s!"{context}: dac.out wire output index {n} out of range for '{instName}' ({outNames.size} outputs)."
      pure (instName, outNames[i]!)
    | some (.str s) =>
      if !outNames.contains s then
        internalError s!"{context}: dac.out wire references unknown output '{s}' on '{instName}'. Valid: {String.intercalate ", " outNames.toList}"
      pure (instName, s)
    | _ => internalError s!"{context}: dac.out wire ref.output must be a number or string"
  | _ =>
    internalError s!"{context}: dac.out wire requires a ref-shaped expression (use \{op:'ref',instance,output}); got literal/array."

/-- A `paramDecl`'s declared format: `type` (`"float"`, the default, or
    `"int32"`/`"int"`) and, for an integer, `frac_bits` (default 0), the
    word's fixed-point format (`Tropical.PortFormat`). The `value` is the real
    value; it must lie in the format's range, since the word it encodes to
    (`Kernel.encodeWord`) would otherwise saturate. -/
private def paramFormatOf (context name : String) (d : JsonV) :
    SessionM Tropical.PortFormat := do
  let kind ← match d.getField? "type" with
    | none => pure Tropical.Parse.ScalarKind.float
    | some (.str s) =>
      match Tropical.Parse.ScalarKind.ofWire? s with
      | some .bool | none =>
        internalError s!"{context}: paramDecl '{name}': type '{s}' is not a param type (float, int32 or int)"
      | some k => pure k
    | some _ =>
      internalError s!"{context}: paramDecl '{name}': type must be a string (float, int32 or int)"
  let fracBits ← match d.getField? "frac_bits" with
    | none => pure 0
    | some (.num n) =>
      if n.exponent == 0 && n.mantissa ≥ 0 then pure n.mantissa.toNat
      else internalError s!"{context}: paramDecl '{name}': frac_bits must be a non-negative integer"
    | some _ => internalError s!"{context}: paramDecl '{name}': frac_bits must be a non-negative integer"
  let f : Tropical.PortFormat := { kind, fracBits }
  if let some e := f.error? then
    internalError s!"{context}: paramDecl '{name}': {e}"
  if let some (.num n) := d.getField? "value" then
    if let some e := f.rangeError? (toString n) n.toFloat then
      internalError s!"{context}: paramDecl '{name}': {e}"
  pure f

/-- The ramp length a `glide` declares when its `paramDecl` gives none:
    0.005 s, the playground's glide window (`Playground/Report.lean`), so
    `glide` means one thing across the two front doors unless stated. -/
def defaultGlideDurSec : Lean.JsonNumber := ⟨5, 3⟩

/-- A decimal with its trailing zeros dropped (`0.030` → `0.03`, `30.0` →
    `30`), so two spellings of one ramp length are one discipline. -/
def normalizeDecimal (n : Lean.JsonNumber) : Lean.JsonNumber := Id.run do
  let mut m := n.mantissa
  let mut e := n.exponent
  while e > 0 && m % 10 == 0 do
    m := m / 10
    e := e - 1
  return ⟨m, e⟩

/-- A `paramDecl`'s declared write discipline: `discipline`, absent or
    `"raw"` (written as is), `"anchor"` (a phasor frequency retuned without
    a phase jump) or `"glide"` (each write ramps from the current value to
    the target over `glide_dur_sec` seconds, a positive number, by default
    `defaultGlideDurSec`); `design/host-param-dispatch.md`, "Patch-bay
    params". Which ports make one valid is the compile's check, where the
    wiring is known. `glide_dur_sec` on anything but a `glide` is refused.
    The other disciplines a host knows are not declarable here:
    `anchor_clock` and `velocity` need a master-clock transport that
    patch-bay programs do not have. -/
private def paramDisciplineOf (context name : String) (d : JsonV) :
    SessionM (Option ParamWrite) := do
  let what := s!"{context}: paramDecl '{name}'"
  let dur? := d.getField? "glide_dur_sec"
  let disc ← match d.getField? "discipline" with
    | none | some (.str "raw") => pure none
    | some (.str "anchor") => pure (some ParamWrite.anchor)
    | some (.str "glide") =>
      match dur? with
      | none => pure (some (ParamWrite.glide defaultGlideDurSec))
      | some (.num n) =>
        if n.mantissa > 0 then pure (some (ParamWrite.glide (normalizeDecimal n)))
        else internalError s!"{what}: glide_dur_sec must be a positive number of seconds, got {n}"
      | some _ => internalError s!"{what}: glide_dur_sec must be a positive number of seconds"
    | some (.str s) =>
      internalError s!"{what}: discipline '{s}' is not declarable on a patch-bay param (raw, anchor or glide)"
    | some _ =>
      internalError s!"{what}: discipline must be a string (raw, anchor or glide)"
  match disc, dur? with
  | some (.glide _), _ | _, none => pure disc
  | _, some _ =>
    internalError s!"{what}: glide_dur_sec is the ramp length of a glide; it declares discipline '{(disc.getD .raw).wire}'"

/-- Walk a normalized v2 node into the session (additive; `loadPatch`
    clears first). Canonical order is body parameter declarations,
    instances (+ wires), defaults, then body graph outputs. -/
def ingestProgram (node : JsonV) (merge : Bool) : SessionM Unit := do
  let context := if merge then "mergeProgramIntoSession" else "loadProgramAsSession"

  -- Parameter declarations live in the canonical body declaration list.
  let paramSpecs := (jvBodyEntries node "decls").filterMap fun d =>
    if jvOp? d == some "paramDecl" then do
      let name ← jvStr? d "name"
      let value : Json := match d.getField? "value" with
        | some (.num n) => Json.num n
        | _ => Lean.toJson (0 : Nat)
      pure (name, value)
    else none
  -- Merge collision checks (fail fast; instances are checked before params).
  if merge then
    let st ← get
    for d in jvBodyEntries node "decls" do
      if jvOp? d == some "instanceDecl" then
        if let some name := jvStr? d "name" then
          if (st.findInstance? name).isSome then
            internalError s!"merge collision: instance '{name}' already exists."
    for (name, _) in paramSpecs do
      if st.params.any (·.1 == name) then
        internalError s!"merge collision: param '{name}' already exists."

  -- Program definitions over the wire are RETIRED — the same
  -- refusal-at-ingest pattern as raise's retiredOp. (The former ingest's
  -- own justification — the FoldProbe fold corpus — self-cancelled: since
  -- the raise refusal landed, a fold-bearing programDecl died at raise and
  -- never reached the elaborator.)
  for d in jvBodyEntries node "decls" do
    if jvOp? d == some "programDecl" then
      let subName := (jvStr? d "name").getD "?"
      internalError <|
        s!"{context}: programDecl '{subName}': program definitions over the wire are retired — " ++
        "programs are authored in Lean (arrow builders); load ingests instances + wiring + params of registered types."

  -- Params before instances (instances may reference them). A typed param
  -- records its format beside its value, an anchored one its discipline.
  -- A name declared twice keeps its first declaration (as its value does);
  -- two that disagree on the discipline are refused.
  let mut seen : Array (String × Option ParamWrite) := #[]
  for d in jvBodyEntries node "decls" do
    if jvOp? d == some "paramDecl" then
      if let some name := jvStr? d "name" then
        let f ← paramFormatOf context name d
        let disc? ← paramDisciplineOf context name d
        if let some (_, first) := seen.find? (·.1 == name) then
          if first != disc? then
            internalError s!"{context}: paramDecl '{name}' is declared twice with different disciplines ({(first.getD .raw).describe}, then {(disc?.getD .raw).describe}); declare each param once"
          continue
        seen := seen.push (name, disc?)
        let st ← get
        if !st.params.any (·.1 == name) && !f.isDefault then
          modify fun st => { st with paramTypes := st.paramTypes.push (name, f) }
        if let some disc := disc? then
          if !st.params.any (·.1 == name) then
            modify fun st => { st with paramDisciplines := st.paramDisciplines.push (name, disc) }
  for (name, value) in paramSpecs do
    let st ← get
    if !st.params.any (·.1 == name) then
      modify (·.setParamValue name value)

  -- Instances + their wires (raw — no auto-delay wrap on this path).
  for d in jvBodyEntries node "decls" do
    if jvOp? d != some "instanceDecl" then
      continue
    let some instName := jvStr? d "name"
      | internalError s!"{context}: instanceDecl missing name"
    let some programName := jvStr? d "program"
      | internalError s!"{context}: instanceDecl '{instName}' missing program"
    let typeArgs : Option Json := match d.getField? "type_args" with
      | some ta => some ta.toJson
      | none => none
    let resolved ←
      resolveInstanceMeta programName typeArgs "program" (toolEnvelopes := false)
    modify (·.addInstance instName (resolved.toInstanceInfo programName))
    -- Wires in declared input-port order (the canonical order; JS's
    -- stable sort leaves unknown ports trailing in JSON-key order,
    -- which JsonV preserves).
    if let some (.obj inputFields) := d.getField? "inputs" then
      let declared := resolved.programMeta.inputNames
      let orderOf := fun (k : String) =>
        match declared.idxOf? k with
        | some i => i
        | none => declared.size
      let sorted := inputFields.zipIdx.qsort fun p q =>
        let oa := orderOf p.1.1
        let ob := orderOf q.1.1
        if oa == ob then Nat.blt p.2 q.2 else Nat.blt oa ob
      for ((input, exprV), _) in sorted do
        -- Decode straight off the ordered JSON — the typed store's
        -- ingest refusal site (no Lean.Json hop).
        let path := s!"{instName}.{input}"
        match WireExpr.ofJsonV exprV path with
        | .error msg => internalError msg
        | .ok expr =>
          -- Same "decodes ≠ compiles" gap the tool boundary closes: a file
          -- may not carry a form only the engine builds, or the session it
          -- loads into is dead on arrival. (The ingest keeps `internal_error`
          -- — the failure is a property of the document, not of a named tool
          -- argument.)
          match expr.uncompilableOp? with
          | some op => internalError (WireExpr.uncompilableMessage path op)
          | none => modify (·.setWireRaw instName input expr)

  -- Input defaults — every instance in registry order, pre-existing
  -- instances included on merge.
  let st ← get
  for (name, info) in st.instances do
    for port in info.progMeta.inputs do
      if let some defaultExpr := port.default then
        let st ← get
        if (st.findWire? name port.name).isNone then
          modify (·.setWireRaw name port.name defaultExpr)

  -- Graph outputs are canonical body `dac.out` wires.
  let st ← get
  let mut outs : Array GraphOutput := #[]
  for a in jvBodyEntries node "assigns" do
    if jvOp? a == some "outputAssign" && jvStr? a "name" == some "dac.out" then
      let some expr := a.getField? "expr"
        | internalError s!"{context}: dac.out wire requires a ref-shaped expression (use \{op:'ref',instance,output}); got literal/array."
      let (sourceInstance, sourceOutput) ← resolveDacWire st expr context
      outs := outs.push {
        channel := ← jvChannel a context
        sourceInstance
        sourceOutput }
  modify fun st => { st with graphOutputs := st.graphOutputs ++ outs }

/-- Parse a document's text and normalize it to the v2 node, with the
    front door's `internal_error` shapes. -/
def normalizePatch (text : String) : SessionM JsonV := do
  let jv ← match JsonV.parse text with
    | .error e => internalError s!"JSON Parse error: {e}"
    | .ok v => pure v
  match Tropical.Parse.Raise.normalizeProgramFile jv with
  | .error msg => internalError msg
  | .ok r => pure r

/-- `load`: replace the session's graph with the document's. The registered
    programs survive — they hold the stdlib. -/
def loadPatch (node : JsonV) : SessionM Unit := do
  modify fun st =>
    { st with instances := #[], wires := #[], graphOutputs := #[],
              params := #[], paramTypes := #[], paramDisciplines := #[],
              nameCounters := {} }
  ingestProgram node (merge := false)

/-- `merge`: fold the document's graph into the session's. -/
def mergePatch (node : JsonV) : SessionM Unit :=
  ingestProgram node (merge := true)

end Tropical.Session
