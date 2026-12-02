# Tool error envelope

All MCP tool failures return a single uniform JSON shape. The Lean source
of truth is `lean/Tropical/Errors.lean`; this file is its catalog. The goal: an LLM client can discriminate the error class, identify the offending argument, see what *would* have been accepted, and decide whether to retry — without parsing prose.

## Top-level shape

```ts
type ToolResult =
  | { status: "ok",    data:  unknown }
  | { status: "error", error: ErrorEnvelope }

type ErrorEnvelope = {
  code:        ErrorCode    // machine-readable class
  message:     string       // human-readable, single sentence, ≤120 chars
  retryable:   boolean      // false if retrying with identical args will fail identically
  param?:      string       // name of the offending tool argument
  value?:      unknown      // value the caller supplied for `param`
  valid?:      Valid        // structured description of what `param` would accept
  suggestion?: Suggestion   // best guess at what the caller meant, same type as `param` takes
}
```

`message` is fallback copy for humans. Agents read `code` + `param` + `valid` + `suggestion`. Do not put information in `message` that isn't also in a structured field.

## The `Valid` ADT

```ts
type Valid = EnumValid | RecordValid | PredicateValid
```

Three constructors. The `code` already tells the caller *which axis* of the input is wrong; `valid` just describes the alternatives along that one axis.

### `enum` — flat finite set

Use when the valid set is a finite list of atoms. Covers every lookup error (program name, instance name, port name, param name). For errors about a port on a specific instance, the list is scoped to that instance's ports — not the cross-product of all instances and ports.

```ts
type EnumValid = {
  kind:    "enum"
  options: string[]
}
```

```json
{ "kind": "enum", "options": ["input", "cutoff", "resonance"] }
```

### `record` — object with typed fields

Use when the valid value is described field by field — today only `replicate`'s `count`. Each field has its own spec.

```ts
type RecordValid = {
  kind:   "record"
  fields: Record<string, FieldSpec>
}

type FieldSpec = {
  type:     "int" | "float" | "string" | "bool"
  required: boolean
  min?:     number
  max?:     number
}
```

```json
{
  "kind": "record",
  "fields": {
    "count": { "type": "int", "required": true, "min": 1 }
  }
}
```

### `predicate` — non-enumerable constraint

Use when the valid set is defined by a relation, not enumerable as a finite list. Canonical case: type/shape compatibility between a wiring source and dest. Any matching `PortType` is valid; we can't list them.

```ts
type PredicateValid = {
  kind:      "predicate"
  predicate: string   // short name of the relation, e.g. "type_compatible"
  expected?: unknown  // the constraint side (typically a PortType)
  got?:      unknown  // what the caller supplied (typically a PortType)
}
```

```json
{
  "kind": "predicate",
  "predicate": "type_compatible",
  "expected": { "tag": "scalar", "scalar": "float" },
  "got":      { "tag": "array",  "element": { "tag": "scalar", "scalar": "float" }, "shape": [4] }
}
```

## The `suggestion` field

`suggestion` is the agent's recommended next value for `param` — a ready-to-use value of the type `param` takes, not freeform prose.

Only `enum` errors carry one: a `string`, one element of `options`,
computed by Levenshtein nearest-neighbor against `options` (`throwEnum`,
`nearestMatch`). Threshold: `max(2, ⌊len/3⌋)` edits; the first candidate
wins ties. If no candidate is within threshold, `suggestion` is omitted
rather than guessed. `record`, `predicate` and bare errors never carry one.

**Agent contract:** agents that don't parse `valid` should retry with `suggestion` when present, and surface `message` to the user when it isn't. Models that do parse `valid` may use it directly. This makes `suggestion` the single field small models need to read.

`type_mismatch` carries no `suggestion`. A table of canonical fixes per
`(expected, got)` pattern was proposed and never built.

## The `code` taxonomy

Codes are stable identifiers. Add new codes; never repurpose existing ones.
The table lists every `ErrorCode` in `Errors.lean`, in its order. "—" is a
bare envelope (no `valid`).

| Code | When | `valid` kind | `retryable` |
|---|---|---|---|
| `unknown_program` | `add_instance` / `replicate` get a name not in the registry (file ingest: `internal_error`) | `enum` (registered types, plus each family's member at the written size) | false |
| `unknown_instance` | any tool gets an instance name that doesn't exist | `enum` | false |
| `unknown_input` | wiring tool gets a port name not on the named instance | `enum` (scoped to that instance) | false |
| `unknown_output` | wiring tool gets an output name not on the named instance; a `dac` wire names an input other than `out` | `enum` (scoped to that instance); — for `dac` | false |
| `unknown_param` | `set_param` gets a name not in the param registry | `enum` | false |
| `unknown_device` | `start_audio` gets a `device_name` no device's name contains | `enum` (device names) | false |
| `instance_exists` | `add_instance` / `replicate` would shadow a name | — | false |
| `invalid_type_args` | non-empty `type_args` passed (no program declares type params) | — | false |
| `type_mismatch` | wiring source and dest have incompatible `PortType` | `predicate` (`type_compatible`) | false |
| `shape_mismatch` | reserved; not currently raised | — | — |
| `length_mismatch` | `wire_zip`: `sources` and `targets` differ in length | — | false |
| `arity_error` | `wire_chain` with < 2 instances and no `initial_expr`; `fan_in` with no sources | — | false |
| `missing_argument` | required tool arg absent (`load` / `merge` with neither path nor program; `export_program` without `name` or `outputs`) | — | false |
| `invalid_value` | value out of allowed range or wrong primitive type; a wire expression the grammar refuses; a reserved name; a type-family spelling that names no member | `record` (`replicate` `count`), `predicate` (family size out of range), else — | false |
| `invalid_state` | `stop_audio` before any `start_audio` ("DAC has not been created yet.") | — | false |
| `compile_failed` | reserved; not currently raised (a failed session compile is `internal_error`, see `mcp/CLAUDE.md`) | — | — |
| `audio_error` | reserved; not currently raised | — | — |
| `internal_error` | uncaught exception not classified above, including a failed session compile and file-ingest failures | — | false |

`retryable: true` is reserved for transient failures; no current raise
site sets it. Validation errors are never retryable — the args need to
change.

**Wire expressions.** The wire grammar is a closed inductive
(`Tropical.WireExpr`) whose JSON decoder is the single refusal site: a
state op, a retired combinator, an unknown op, a wrong arity, or a
malformed `ref` is refused at the TOOL boundary, before the session
store is touched. Those are bad arguments, so they carry
`invalid_value` with `param` (`set[].expr`, `initial_expr`, `source`)
and the offending expression echoed in `value` — never
`internal_error`, which stays reserved for unclassified throws. File
ingest (`load` / `merge`) is the exception: a decode failure there is a
property of the whole document, not of a named tool argument, so it
keeps `internal_error` with the verbatim message.

**Type-family spellings.** A `program` that spells a member of a
registered type family (`design/type-family.md`) but names none is refused
with `invalid_value` on `program`, before anything is assembled: the bare
family name (needs a size) and a size written with leading zeros are bare
refusals; a size outside the family's range carries
`valid: {kind: 'predicate', expected: {min, max}, got: size}` (`got` is
omitted for a size with more digits than the family's largest). Any other
unregistered name is `unknown_program`. Its message lists the families, and
says so when the name is a registered type followed by digits (`VCA3`: "'VCA'
is not a type family and takes no size"). Its options add each family's
member at the size the name ends in, so a misspelt member gets the right
suggestion (`PeriodicCatmulRom12` → `PeriodicCatmullRom12`). File ingest
reports the same messages as `internal_error`. Messages cut names past 64
characters.

## Helpers

`lean/Tropical/Errors.lean` builds every envelope through four throw
helpers, one per fail-shape, generic over the engine and session monads:

- `throwEnum code param value options (message?)` — computes
  `suggestion` by `nearestMatch` and synthesizes the message when none is
  given;
- `throwRecord code param value fields (message?)`;
- `throwPredicate code param value predicate expected? got? (message?)` —
  no `suggestion`;
- `throwBare code message (retryable := false) (param?) (value?)`.

`internalError message` is `throwBare .internalError`. `Failure.raw`
passes an already-structured lower-boundary error through unchanged.

## What this is NOT

- **Not a JSON Schema for tool inputs.** Tool input shape is declared in each tool's `inputSchema`. `valid` describes what's wrong about a *specific call*.
- **Not a description of the full search space.** `valid` is scoped to the one axis named by `code`. An agent that needs to reconsider multiple axes re-reads the session via `list_instances` / `list_programs` / `list_params`.
- **Not user-facing copy.** `message` is a fallback. The structured fields are the real interface.
