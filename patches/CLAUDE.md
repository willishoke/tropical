# patches/

Example patches in `tropical_program_2` JSON format. Loaded and
compiled by the Lean engine: launch the MCP server (`make mcp-lean`)
and use the `load` tool, or compile one directly with
`diffcli compile <patch.json>`. The curated browser-demo subset lives
under `web/patches/` and is precompiled via `bun web/build_patches.ts`.

## Schema: `tropical_program_2`

```json
{
  "schema": "tropical_program_2",
  "name": "MyPatch",
  "body": {
    "op": "block",
    "decls": [
      { "op": "instanceDecl", "name": "Osc1", "program": "FixedSinOsc", "inputs": { "freq": 440 } }
    ],
    "assigns": [
      { "op": "outputAssign", "name": "dac.out",
        "expr": { "op": "ref", "instance": "Osc1", "output": "sine" } }
    ]
  }
}
```

### Fields

- **body.decls** — ordered `instanceDecl` and parameter metadata over
  already-registered program types. `instanceDecl.program` must match a
  registered type (PascalCase: `Sin`, `ModalVoice`, `FixedSinOsc`, `VCA`, …).
  Generics are retired — there are no `type_args`. A `programDecl` is rejected
  at ingest; register and delay declarations are not part of the current
  patch-bay language.
- **body.assigns** — `outputAssign` wires expressions to named output
  boundaries, including `dac.out` (whose `expr` must be a `ref`). There is
  no next/update assignment.
- **body.decls parameter declarations** — `paramDecl` entries declare
  named control parameters. The MCP `set_param` tool changes values after
  load. A param is `float` unless it says `"type": "int32"` or `"int"`; an
  integer param is a fixed-point word with `"frac_bits"` fraction bits
  (`"type": "int32", "frac_bits": 16` is Q16.16), `value` is its real value,
  and it binds bare only to an input of the same kind and format
  (`design/typed-kernel.md`, "Typed ports"). `value` and every `set_param`
  value must lie in the format's range (Q16.16 holds `[-32768, 32768)`);
  outside it they are refused, not saturated.
- **literals into fixed-point inputs** — a bare literal wired into an input
  that declares `frac_bits` is the real value, like `paramDecl.value`:
  `"inputs": {"freq": 440}` into `SinOscQ15` is 440 Hz (the Q16.16 word
  `440 · 2^16`). It must be exactly representable in the format and in
  range, or the compile refuses it. A literal inside arithmetic
  (`{"op":"add","args":[65536,0]}`) stays a raw word.
- **ports** — *(optional)* port metadata retained for serialization.
  Top-level patches don't need it; a loaded patch cannot use this field to
  define a new program type.

The retired root fields `audio_outputs`, `params`, and `breaks_cycles` are
rejected. Express audio routing with a body `outputAssign` to `dac.out`,
parameters with body `paramDecl` entries, and graphs as closed-form acyclic
wiring.

### Expression format

Input expressions are MCP wire-format `ExprNode`s — the same shape the
session compile reads when translating wiring into resolved IR. The
grammar is a closed inductive, `Tropical.WireExpr`
(`lean/Tropical/WireExpr.lean`), and its JSON decoder is the single
refusal site: what decodes is exactly what compiles. Anything else —
state ops (`delay`, `reg`), retired combinators (`fold`, `scan`), the
old array/functional ops (`map`, `matmul`, `reduce`, `zeros`, …) — is
rejected at ingest.

The serialized plan boundary is independently strict. See
[`design/compatibility-matrix.md`](../design/compatibility-matrix.md).

- **Literal number / boolean** — `440`, `0.5`, `true`
- **Inline array** — `[110, 220, 330, 440]`
- **Instance output reference** — `{"op": "ref", "instance": "Osc1", "output": "out"}`.
  `output` is a port name or a positional index.
- **Binary operation** — `{"op": "mul", "args": [<expr>, <expr>]}`
- **Unary operation** — `{"op": "neg", "args": [<expr>]}`
- **Ternary** — `{"op": "select", "args": [<cond>, <then>, <else>]}` /
  `{"op": "clamp", "args": [<v>, <lo>, <hi>]}`
- **Sentinels** — `{"op": "sampleRate"}`, `{"op": "clock"}` (τ, the
  kernel's Q48.16 time coordinate — the IR's time leaf), `{"op":
  "sampleIndex"}` (the integer sample index, `⌊τ⌋ = clock >> 16`; a derived
  expression, so a builder that spells it is choosing the integer grid)
- **Param** — `{"op": "param", "name": "cutoff"}`. The session compile
  resolves the name to a `param:<name>` module slot.

Op names are **camelCase** on the wire, not snake_case. Available
scalar ops: `add`, `sub`, `mul`, `div`, `mod`, `floorDiv`, `neg`,
`abs`, `sqrt`, `ldexp`, `floatExponent`, `lt`, `lte`, `gt`, `gte`,
`eq`, `neq`, `and`, `or`, `bitAnd`, `bitOr`, `bitXor`, `lshift`,
`rshift`, `bitNot`, `not`, `clamp`, `select`, `index`, `arraySet`,
`toInt`, `toInt32`, `toBool`, `toFloat`, `round`, `floor`, `ceil`.
Alternate spellings—including `paramExpr`, `triggerParamExpr`, `trigger`,
`array`/`arrayLiteral` object forms, `sampleClock`/`sample_clock`,
`array_set`, and `sessionSlot`/`sessionArraySlot`—are retired and rejected.
There is no transcendental op. `Sin` and `Tanh` are `Tropical.Stdlib`
builder programs (`stdlibBuilders` in `lean/Tropical/EmitArrow/Stdlib.lean`,
booted directly by the engine); instantiate one and reference its output
via `ref`. There is no `cos`, `exp`, `log` or `pow`.

Arity is exact: binary ops require exactly 2 `args`, unary exactly 1,
ternary exactly 3. A wrong count is refused at the tool boundary with
`invalid_value`, not at the next compile.

### Common program types and their I/O

`stdlibBuilders` in `lean/Tropical/EmitArrow/Stdlib.lean` is the full
catalogue: 20 builder programs, plus the type families
(`PeriodicCatmullRom<K>`, `PeriodicBSpline<K>`, `SplineOscCatmullRom<K>`,
`SplineOscBSpline<K>`; `design/type-family.md`). `list_programs` prints
them with their ports and defaults. Ports are `float` unless marked; `clk`
is the Q48.16 clock word (int) and defaults to τ (`{"op": "clock"}`),
except on `ClockPhasor`, where it defaults to 0: wire it.

| Type | Inputs | Outputs |
|---|---|---|
| `Sin`, `Tanh` | `x` | `out` |
| `ClockPhasor` | `clk`, `freq`, `offset` | `phase` (in `[0, 1]`) |
| `FixedSinOsc` | `freq`, `clk`, `phase` | `sine` |
| `MorphOsc` | `freq`, `morph`, `clk`, `phase` | `out` |
| `VCA` | `audio`, `cv` | `out` |
| `SoftClip` | `input`, `drive` | `out` |
| `ScrubClock` | `tau_base`, `velocity` | `clk` (int) |
| `PeriodicCatmullRom8`, `PeriodicBSpline8` | `phase` (int, Q0.32), `c0` … `c7` | `out` |
| `PhaseClip` | `phase` (int, Q0.32), `width` | `phase` (int), `gate` |
| `ModalVoice` | `clk`, `f0` | `out` |
| `ReverseReverb` | `clk`, `f0`, `spacing`, `decay`, `amount` | `out` |
| `ThroughZeroFlanger` | `clk`, `f0`, `depth`, `rate` | `out` |

The rest: `FixedSin`, `FlangeSin`, `PluckedMorphOsc`, `ReversibleComb`,
`FixedSinOscQ15`, `SinOscQ15`.
