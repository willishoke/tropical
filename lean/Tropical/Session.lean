import Std.Data.HashMap
import Lean.Data.Json
import Tropical.Expr
import Tropical.WireExpr
import Tropical.Ir.Nodes
import Tropical.Plan
import Tropical.Family

/-!
# Session state — the authoritative graph topology

The Lean frontend owns the complete live session: registered program metadata
and resolved roots, ordered instances and typed wires, graph outputs, control
values and disciplines, and name counters. `Engine.Compile.syncCompile`
constructs a synthetic resolved root from this state and emits/loads the
kernel directly; there is no compiler-service or TypeScript-session mirror.

Wires are already in the closed `WireExpr` grammar. Delay/state spellings are
refused during decoding rather than preserved for a later pass.

`instances` and `wires` remain ordered arrays, and replacing a wire keeps its
position. Tool output and deterministic session construction depend on that
order.
-/

namespace Tropical

open Lean (Json)

/-- One port's metadata from a catalog entry. -/
structure PortInfo where
  name    : String
  typeStr : Option String := none   -- display string ("float", "float[8]")
  typeObj : Option Json := none     -- structured PortType (get_info echo, wire checks)
  default : Option WireExpr := none -- typed ExprNode default (inputs only)
deriving Inhabited

/-- A registered program's current port metadata. `registers` is retained only
    while old catalog-shaped inputs are decoded; production builders leave it
    empty and current kernels have no persistent registers. -/
structure ProgMeta where
  programName : String
  inputs      : Array PortInfo := #[]
  outputs     : Array PortInfo := #[]
  registers   : Array PortInfo := #[]
deriving Inhabited

private def parsePort (j : Json) : PortInfo :=
  let nonNull (k : String) : Option Json :=
    match Tropical.Expr.getField? j k with
    | some .null => none
    | v => v
  { name    := (Tropical.Expr.getStrField? j "name").getD ""
    typeStr := match nonNull "type" with | some (.str s) => some s | _ => none
    typeObj := nonNull "type_obj"
    -- Entry defaults come from `literalDefault`, which only emits the
    -- compilable literal-class forms — decode cannot fail on them; a
    -- malformed default from a hand-written entry degrades to none.
    default := (nonNull "default").bind fun j => (WireExpr.ofJson j).toOption }

def ProgMeta.fromEntry (j : Json) : ProgMeta :=
  let ports (k : String) : Array PortInfo :=
    match Tropical.Expr.getField? j k with
    | some (.arr a) => a.map parsePort
    | _ => #[]
  { programName := (Tropical.Expr.getStrField? j "program_name").getD ""
    inputs      := ports "inputs"
    outputs     := ports "outputs"
    registers   := ports "registers" }

def ProgMeta.inputNames (m : ProgMeta) : Array String := m.inputs.map (·.name)
def ProgMeta.outputNames (m : ProgMeta) : Array String := m.outputs.map (·.name)

/-- A live instance: its registered type name, current port metadata, and the
    resolved-root snapshot captured when the instance is created or adopted.
    The root builder links that snapshot rather than performing a late name
    lookup. `typeArgs` remains in the tool/session shape so obsolete generic
    requests can be rejected explicitly; current programs are concrete. -/
structure InstanceInfo where
  baseTypeName : String
  typeArgs     : Option Json := none
  progMeta     : ProgMeta
  resolvedIdx  : Option Tropical.Ir.ProgramIdx := none
deriving Inhabited

/-- A stored wire. The expression is TYPED — every ingest path decodes
    through `WireExpr` (the refusal site), so the store cannot hold a
    spelling the grammar lacks. -/
structure Wire where
  instName : String
  portName : String
  expr     : WireExpr
deriving Inhabited

def Wire.key (w : Wire) : String := s!"{w.instName}:{w.portName}"

structure ScopeTap where
  name : String
  sourceInstance : String
  sourceOutput : String
deriving Inhabited

def ScopeTap.slot (tap : ScopeTap) : String :=
  s!"{tap.sourceInstance}.{tap.sourceOutput}"

/-- One source routed to an independently addressable DAC channel. Multiple
    routes may target the same channel; compilation folds them into one sink
    in authored source order. -/
structure GraphOutput where
  channel : Nat := 0
  sourceInstance : String
  sourceOutput : String
deriving Inhabited, Repr

/-- The write discipline a patch-bay param declares (`paramDecl`'s
    `discipline`, `design/host-param-dispatch.md`, "Patch-bay params").
    A `glide` carries its ramp length in seconds (`glide_dur_sec`), as
    written, so `save` gives back the same number. -/
inductive ParamWrite where
  | raw
  | anchor
  | glide (durSec : Lean.JsonNumber)
deriving BEq, Repr, Inhabited

def ParamWrite.wire : ParamWrite → String
  | .raw => "raw" | .anchor => "anchor" | .glide _ => "glide"

/-- The discipline as a message names it: its wire name, and a glide's ramp. -/
def ParamWrite.describe : ParamWrite → String
  | .glide d => s!"glide over {d} s"
  | w => w.wire

structure SessionSt where
  /-- Program registration order (stdlib, then exported session types). -/
  catalogOrder : Array String := #[]
  programs     : Std.HashMap String ProgMeta := {}
  instances    : Array (String × InstanceInfo) := #[]
  wires        : Array Wire := #[]
  graphOutputs : Array GraphOutput := #[]
  /-- Opt-in observation points — like `graphOutputs` (dac) but routed to a
      render_window-readable slot instead of the audio output. The keep-set
      the collapse honors: params ∪ dac ∪ scope-taps stay materialized. -/
  scopeTaps    : Array ScopeTap := #[]
  /-- Param mirror: name → last-known value (raw Json preserves lexical number
      forms). The loaded runtime owns the live module slots. -/
  params       : Array (String × Json) := #[]
  /-- The declared format of each typed param (`paramDecl`'s `type` and
      `frac_bits`); a param not listed is `float`. Its mirror value in
      `params` is the real value; the compile encodes it to the word
      (`Kernel.encodeWord`). -/
  paramTypes   : Array (String × Tropical.PortFormat) := #[]
  /-- The write discipline each param declares (`paramDecl`'s `discipline`);
      a param not listed is `raw`. `anchor` and `glide` are declarable on a
      patch-bay param; the compile checks each against the ports the param
      is wired into (`Session.anchorParams`, `Session.glideParams`). -/
  paramDisciplines : Array (String × ParamWrite) := #[]
  nameCounters : Std.HashMap String Nat := {}
  /-- The typed store: every registered program's post-strata resolved IR,
      left where strata appended it (`adoptResolved`). The arena only ever
      grows; indices stay valid for the session's life. -/
  arena        : Tropical.Ir.Arena := {}
  /-- Current name → store index, keyed by the stored program's own
      `name`. Redefinition overwrites; instances are
      insulated by their `resolvedIdx` snapshots. -/
  resolvedByName : Std.HashMap String Tropical.Ir.ProgramIdx := {}
  /-- Registered program name → resolved arena index. The historical field
      name remains internal, but every current entry is concrete: JSON
      load/merge/export and stdlib boot resolve registered instance types
      through this map. Distinct from `resolvedByName`, which is keyed by the
      decoded program's own name. -/
  templateByName : Std.HashMap String Tropical.Ir.ProgramIdx := {}
  /-- The registered type families (`Tropical.Family`). A member is assembled
      and registered under its own name the first time an instance names it
      (`Session.resolveInstanceMeta`). -/
  families : Array TypeFamily := #[]

namespace SessionSt

def addProgram (st : SessionSt) (m : ProgMeta) : SessionSt :=
  { st with
    programs := st.programs.insert m.programName m
    catalogOrder := if st.catalogOrder.contains m.programName
                    then st.catalogOrder
                    else st.catalogOrder.push m.programName }

def findInstance? (st : SessionSt) (name : String) : Option InstanceInfo :=
  (st.instances.find? (·.1 == name)).map (·.2)

def instanceNames (st : SessionSt) : Array String := st.instances.map (·.1)

def addInstance (st : SessionSt) (name : String) (info : InstanceInfo) : SessionSt :=
  { st with instances := st.instances.push (name, info) }

def removeInstance (st : SessionSt) (name : String) : SessionSt :=
  { st with instances := st.instances.filter (·.1 != name) }

/-- Replacing an existing key keeps its deterministic position. -/
def setWireRaw (st : SessionSt) (instName portName : String) (expr : WireExpr) : SessionSt :=
  match st.wires.findIdx? (fun w => w.instName == instName && w.portName == portName) with
  | some i => { st with wires := st.wires.set! i { instName, portName, expr } }
  | none   => { st with wires := st.wires.push { instName, portName, expr } }

def findWire? (st : SessionSt) (instName portName : String) : Option Wire :=
  st.wires.find? (fun w => w.instName == instName && w.portName == portName)

def removeWire (st : SessionSt) (instName portName : String) : SessionSt :=
  { st with wires := st.wires.filter (fun w => !(w.instName == instName && w.portName == portName)) }

def nextName (st : SessionSt) (prefix' : String) : SessionSt × String :=
  let count := (st.nameCounters.get? prefix').getD 0 + 1
  ({ st with nameCounters := st.nameCounters.insert prefix' count },
   s!"{prefix'}{count}")

/-- The declared format of param `name` (`float` when undeclared). -/
def paramFormat (st : SessionSt) (name : String) : Tropical.PortFormat :=
  ((st.paramTypes.find? (·.1 == name)).map (·.2)).getD {}

/-- The declared write discipline of param `name` (`raw` when undeclared). -/
def paramDiscipline (st : SessionSt) (name : String) : ParamWrite :=
  ((st.paramDisciplines.find? (·.1 == name)).map (·.2)).getD .raw

def setParamValue (st : SessionSt) (name : String) (value : Json) : SessionSt :=
  match st.params.findIdx? (·.1 == name) with
  | some i => { st with params := st.params.set! i (name, value) }
  | none   => { st with params := st.params.push (name, value) }

/-- Adopt a post-strata program into the typed store: `arena` (the store's
    arena plus what strata appended to it) becomes the store's arena, and the
    program at `idx` is recorded under its own `name`. The program is not
    copied: strata only appends to the arena and nothing in it is ever
    mutated, so the entry at `idx` is already a stable snapshot. -/
def adoptResolved (st : SessionSt) (arena : Tropical.Ir.Arena)
    (idx : Tropical.Ir.ProgramIdx) : Except String SessionSt :=
  match arena.program? idx with
  | none => .error s!"adopt: program pool index {idx.idx} out of range"
  | some p => .ok { st with arena, resolvedByName := st.resolvedByName.insert p.name idx }

end SessionSt

end Tropical
