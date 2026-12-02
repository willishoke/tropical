# tropical

Tropical compiles an entire audio patch (oscillators, envelopes, filters,
reverbs, and the wiring between them) into one function of time:

```text
f(τ, params) → sample
```

τ is a time coordinate. `params` is a short list of numbers: the knob
settings, plus a few the host maintains so that turning a knob doesn't make
the sound jump (a phase offset for a retuned oscillator, a start time and
value for a knob that glides). The kernel itself keeps nothing between
samples: no previous samples, no buffers, no feedback. What state there is
changes only when a knob is written, and it sits in the parameter list.

## The idea

Ordinary audio code runs forward. Each sample depends on the ones before it:
an oscillator adds to its phase every sample, a filter remembers its last
outputs, a reverb keeps a delay line. To hear what a patch sounds like five
minutes in, you have to run it for five minutes, and the only way back is a
recording.

Tropical's language rules that out. It has no per-sample state: no registers,
no delay lines, no feedback. Every signal is written as a closed form of τ.
An oscillator's phase is its frequency times τ. Resonators and reverbs are
built from resonant modes whose response is solved analytically instead of
simulated one sample at a time. The compiler fuses the whole patch into one
kernel that can be evaluated at any τ, in any order.

## What that buys

- **Random access.** Any instant can be computed directly. Hour ten costs the
  same as second one. A scope is just another reader: it evaluates the
  kernel over whatever stretch of τ it wants to show.
- **Time is a control.** Scrubbing, reversing, or warping time just changes
  which τ you ask for. Played backward, you don't hear a recording of the
  past; you hear it computed again from the parameter list as it is now,
  including the values the host keeps for the last write of each knob.
- **Knob writes with a declared discipline.** Each knob is written raw,
  anchored, or glided, and the compiled plan says which. The host updates
  the parameter list accordingly, so a retune or a change of shape doesn't
  jump. Editing the patch's structure (adding a module, rewiring) recompiles
  it, and the new kernel picks up at the current τ, but the values the host
  kept start over, so anchored oscillators can jump. Live recompile is
  currently unsupported as a performance feature; structural edits are for
  authoring.
- **Any reader, any rate.** An audio callback, a scope, a video frame, or a
  control-rate process all evaluate the same function at their own times.
- **One plan, three backends.** The same compiled plan becomes native code
  through an LLVM JIT, WebAssembly for the browser, or a Metal kernel on Apple
  GPUs. The browser build matches the native one sample for sample.

## What it costs

Anything normally built from feedback, such as a recursive filter or a
delay-line model, has to be re-derived in closed form before it can exist
here.

## Status

Tropical is a research project, not a product. Its interfaces and formats
change often, and so do its central claims: the closed-form-only spec it
followed from mid-2026 was retired in December (see History). Expect
breaking changes, open proof obligations (the
[trust ledger](design/trust-boundary.md) lists them), and known defects
written down rather than fixed. Audio is the first application; nothing in
the compiler is specific to audio.

## History

Tropical began in 2021 as egress, a small C++ modular synth written in grad
school, and sat untouched until early 2026. Since then it has been rebuilt
several times: Python bindings over the C++ engine, then a TypeScript
compiler that took over most of what the C++ did, then a port to Lean, which
landed around the same time per-sample state was removed from the language.
Most of the work since has gone into modal synthesis in closed form, proofs
about the compiler, a Metal backend, and most recently
splines. In December the strict closed-form-only rule gave way to the
current [thesis](design/architecture.md#the-thesis): live knob writes need a
little state, and it is kept in named parameter slots.

## How it's built

The compiler is written in Lean 4. Patches are authored as Lean builders or
wired together as JSON over registered types, either directly or through an
MCP server. The compiler checks the graph, splits off work that depends only
on knob values, and emits LLVM IR (for the JIT and WebAssembly) or Metal
Shading Language. A C++ runtime hosts the native kernels.

Parts of the compiler carry machine-checked proofs in Lean. The
[trust ledger](design/trust-boundary.md) lists each claim the system rests
on and whether it is proved, tested, or still open.

[`design/architecture.md`](design/architecture.md) walks through the full
path from source to sound.

## Try it

You need LLVM 22 (`make build` needs at least 21, plus lld), CMake, Lean 4
(through elan), and Bun; see [`INSTALL.md`](INSTALL.md). Clone with submodules
(`git clone --recursive`).

Browser demo, built locally and served on port 8080:

```bash
make build
make lean
bun install
bun web/build.ts
bun web/dev.ts
```

Test suite:

```bash
make validate
```

If LLVM isn't at `/opt/homebrew/opt/llvm`, pass
`LLVM_DIR=/path/to/llvm/lib/cmake/llvm` to `make`. [`CLAUDE.md`](CLAUDE.md)
has the direct binary commands and the repository map.

## Read next

- [`design/architecture.md`](design/architecture.md): the thesis, and the
  compiler and runtime as they are on `main`.
- [`design/host-param-dispatch.md`](design/host-param-dispatch.md): how the
  host applies knob writes, and what state that keeps.
- [`design/trust-boundary.md`](design/trust-boundary.md): what is proved,
  what is tested, what is open.
- [`web/CLAUDE.md`](web/CLAUDE.md): the browser player.
- [`reversible/README.md`](reversible/README.md): the macOS control surface.

## License

MIT.
