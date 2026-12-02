# Installing tropical

## Homebrew (macOS)

> **Coming soon.** The Homebrew tap is not yet available.

```bash
brew install <tap>/tropical
```

Once installed, `libtropical.dylib` and the MCP server will be
available system-wide.

## From source

### Prerequisites

| Dependency | Version | macOS | Linux |
|-----------|---------|-------|-------|
| LLVM | 22 (CI); ≥ 21 for `make build` | `brew install llvm` | `llvm.sh 22` from [apt.llvm.org](https://apt.llvm.org/) |
| lld | matching LLVM | `brew install lld` | `apt install lld-22 liblld-22-dev libpolly-22-dev` |
| CMake | ≥ 3.20 | `brew install cmake` | `apt install cmake` |
| Lean 4 | via elan | `curl … elan … \| sh` (see [leanprover/elan](https://github.com/leanprover/elan)) | same |
| Bun | ≥ 1.3 | `brew install oven-sh/bun/bun` | `curl -fsSL https://bun.sh/install \| bash` |

The Lean toolchain (pinned in `lean/lean-toolchain`) is the production
compiler and MCP server — installing it via [elan](https://github.com/leanprover/elan)
is what `make lean` expects on `$HOME/.elan/bin`. Bun is only needed
for the surviving behavioral test suites, the `tsc --noEmit` type-check
of `web/`, and the web demo build; there is no TypeScript implementation
of the compiler and no koffi FFI subprocess.

`CMakeLists.txt` requires LLVM ≥ 19 (`getOrInsertDeclaration` API) for
the JIT-only core. `make build` also turns on `TROPICAL_WASM_EMIT`, the
in-process wasm emitter (`libtropical_wasm`, linked only by `diffcli`),
which needs LLVM ≥ 21 and lld. CI builds against LLVM 22. On macOS the
build expects LLVM at `/opt/homebrew/opt/llvm`; if yours is elsewhere,
set `LLVM_DIR`:

```bash
make build LLVM_DIR=/path/to/llvm/lib/cmake/llvm
```

### Build

```bash
git clone --recursive <repo> && cd tropical   # lib/json, lib/rtaudio are submodules
make build          # C++ core → build/libtropical.dylib (before make lean, which links it)
make lean           # Lean frontend + diffcli (the compiler + MCP server)
```

In an existing clone without the submodules, run `git submodule update
--init` first.

`make build` produces `build/libtropical.dylib` (macOS) or
`build/libtropical.so` (Linux). `make lean` builds the C shim and the
Lean tree, producing `lean/.lake/build/bin/frontend` (the whole stack:
compiler, session, runtime FFI, and MCP server) and
`lean/.lake/build/bin/diffcli`. Launch the MCP server with `make
mcp-lean`.

### Verifying the install

The full gate is `make validate` (it runs everything below in one go).
The individual checks:

```bash
cmake --build build -j4 && ctest --test-dir build         # C++ tests (JIT + C API, no audio device)
./lean/.lake/build/bin/tropicaltest                       # audio + wire/port goldens + native mode-equiv
TROPICAL_ENGINE_CMD="./lean/.lake/build/bin/frontend --rpc" bun test   # WASM≡JIT + MCP behavioral
bun run tsc --noEmit                                      # TypeScript type-check (web/)
```

`tropicaltest` is the Lean golden runner: it boots the `Tropical.Stdlib`
builder programs (`stdlibBuilders` in `lean/Tropical/EmitArrow/Stdlib.lean`
— 20 programs authored as arrow-combinator builders), checks the
per-program wire+port goldens (`tests/golden/stdlib/*.hash`, one hash per
program), checks the byte-for-byte audio goldens (`tests/golden/cf`) and
the frozen MSL text (`tests/golden/msl`), and
runs the native realization-variant equivalence (fused vs. per-instance
microkernel; flat vs. nested) directly through the engine.

The bun suites are the surviving cross-backend gate — `tests/web`
(the wasm32 kernel vs. the JIT, off the same Lean-emitted LLVM IR) and the MCP
protocol tests in `mcp/` — both run against the live Lean engine via
`TROPICAL_ENGINE_CMD`. There is no koffi FFI: the bun process talks to
the `frontend` binary over RPC, so `make build` and `make lean` must
come first.

### Web demo (optional)

The browser backend needs Bun plus the Lean `diffcli` (it precompiles
patches through the same engine that serves MCP, so run `make lean`
first). The build pipeline lives in `web/`:

```bash
bun web/build_patches.ts    # per web/patches/*.json: `diffcli compile-wasm` + `compile-kernel` → web/dist/patches/
bun web/build.ts            # full demo bundle (worklet + worker + main app + index.html → web/dist/)
bun web/dev.ts              # plain static server (no COOP/COEP needed)
```

The browser runs no compiler and no codegen: it fetches each patch's
precompiled `<slug>.wasm` and its `tropical_kernel_1` manifest, renders
in a Worker and plays through an AudioWorklet. See `web/CLAUDE.md` for
details.

### Platform notes

**macOS** — Primary platform. Audio output via CoreAudio. Tested on
Apple Silicon and Intel.

**Linux** — CI builds and tests on Ubuntu with LLVM 22 from
apt.llvm.org. `make build` as written does not configure there: it turns
on `TROPICAL_METAL`, which CMake refuses off Apple. CI calls CMake
directly (`.github/workflows/ci.yml`):

```bash
cmake -S . -B build -DLLVM_DIR=/usr/lib/llvm-22/lib/cmake/llvm \
  -DTROPICAL_BUILD_PYTHON=OFF -DTROPICAL_WASM_EMIT=ON
cmake --build build -j$(nproc)
make lean
export LD_LIBRARY_PATH=$PWD/build   # the Lean binaries' rpath is macOS-only
```

The make targets take `LLVM_DIR=/usr/lib/llvm-22/lib/cmake/llvm
EXTRA_CMAKE_ARGS=-DTROPICAL_METAL=OFF` instead (a later `-D` wins; CI
does not run this path). Audio output via ALSA (requires
`libasound2-dev` or equivalent). Less tested than macOS.

**Windows** — Not currently supported.
