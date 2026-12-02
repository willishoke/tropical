# benchmarks

Benchmarks, harnesses and LLVM spikes that inform the engine's architecture.
Two kinds live here. The standalone ones build their own kernels and don't link
the engine: `simd_time_partition.cpp` (this directory's `Makefile`, `make run`),
`gpu_time_partition/`, `metal_patch/` (its f64 reference comes from `diffcli`)
and `llvm/`. The rest drive the real compiler and runtime (`diffcli`,
`tropical_runtime_bench`, which CMake links against `tropical_core`, or the web
runtime) and need `make build && make lean`; `metal_live`'s smoke run is part of
`make validate` and CI.

Each `findings.md` is a dated record of one run, not a description of current
main; check its date and commit before citing it.

- **`simd_time_partition`** (below) — the grade-aware τ-unroll vs a recurrent-τ
  baseline, on CPU.
- **`gpu_time_partition/`** — the same time-partition axis taken to the GPU (Apple
  Silicon / Metal, UMA): is a per-block dispatch realtime-feasible? A hand-written
  stand-in kernel. See its `findings.md`.
- **`metal_patch/`** — historical (2026-07-03): a hand-written Metal kernel for
  one real patch (ModalHeavy64), run before `EmitMsl` existed. See its
  `findings.md`.
- **`current_baseline/`** — the compile/load/write/block baseline harness over a
  fixture matrix and the playground renderer graph. Its accepted row is from
  2026-07-28 (`b0c89b9`); see `findings.md` for what has changed since.
- **`metal_live/`** — Live-Metal qualification: the epoch render worker under a
  real DAC, against a dual-loaded JIT reference. See its `README.md` for the
  last qualified envelope and its date.
- **`oscillator_saturation/`** — the other end of the vocabulary from the modal
  work: plain `FixedSinOsc` voices swept by count until a backend spends half
  its realtime budget on one block, JIT vs Metal. Answers "how many oscillators
  before 50% saturation" and finds the crossover. See its `findings.md`.
- **`faust_comparison/`** — an external sanity check against Faust, compiled by
  the same LLVM the JIT uses. Three Faust variants separate "what a Faust user
  ships" from "the recurrence-vs-closed-form axis"; tropical loses the former
  by ~2.4x (its sine kernel; ~3x before the 2026-09-02 phase fix) and the
  latter goes tropical's way by ~20%. See its `findings.md`.
- **`modal_filter/`** — the composition benchmark: a modal source through a
  resonant lowpass, tropical vs Faust, as marginal cost, total cost and quality
  under a cutoff sweep. See its `findings.md`.
- **`spectral/`** — wasm size and real-time cost of the spectral family through
  the web runtime (`bun benchmarks/spectral/bench.ts`); results are in
  `design/spectral-family.md`, "Measured cost".
- **`llvm/`** — historical LLVM-level spikes from 2026-05 (active-set inlining,
  compile-time scaling, cross-module inlining). See `llvm/README.md` for the
  index.

`phaser_time_staging/` was removed with the absolute-time tile kernel in
`78430f9` (2026-10-28). Its decision record is
[`design/archive/absolute-time-phaser-coefficient-staging-decision-2026-08-18.md`](../design/archive/absolute-time-phaser-coefficient-staging-decision-2026-08-18.md);
`git show 78430f9^:benchmarks/phaser_time_staging/run.py` recovers the harness.

## simd_time_partition

For a closed-form-in-τ kernel, every output sample is an independent function of τ, so
`W` consecutive samples can be computed in `W` SIMD lanes at once. The kernel is the
reversible-synth shape — a modal voice through `K` future taps,
`out(τ) = Σ_k gᵏ·Σ_m A_m·sin(2π f_m (τ + kD))`. Three paths:

```
R  τ as a per-sample recurrence (∫velocity through a state slot) — one sample at a
   time, as a phase accumulator does.  ← the baseline
C  τ unrolled to a closed form (the grade-aware move), loop vectorizer left ON
B  τ unrolled + explicit SIMD: W τ's per step, lanes partition the time block
```

`R` is the baseline because a loop-carried recurrence is exactly what forbids the
compiler from vectorizing across time; Faust's idiomatic oscillators accumulate phase
this way. `C` and `B` both require the grade-aware `τ`-unroll first — that is the move
under test.

The engine does not run `R`. The runtime computes `τ` per frame in closed form from the
sample index (`clock_of_sample` in `engine/runtime/FlatRuntime.hpp`), the velocity
master clock is `origin + scaleClockQ(velocity, clock)` rather than an integral
(`engine/runtime/FlatRuntime.cpp`), and Metal takes the time axis as one thread per
frame (`engine/metal/MetalKernel.mm`). The results below were recorded on 2026-06-22.

```
make run        # builds float, double, and a single-oscillator (thin) variant
```

### Results — Apple M1 Pro (arm64 / NEON, 4-wide float), 2026-06-22

Rich kernel — 8 partials × 8 taps (64 sin/sample):

```
                                   float               double
  R  recurrent τ                 39.9 ms             83.9 ms
  C  τ-unroll, auto-vec ON         "   (1.01x)          "   (1.01x)
  B  τ-unroll, explicit SIMD     33.5 ms  (1.19x)     67.8 ms  (1.24x)
```

Single oscillator — 1 partial × 1 tap, where time is the *only* parallel axis:

```
  R  recurrent τ                  3.87 ms
  C  τ-unroll, auto-vec ON        0.63 ms  (6.12x)
  B  τ-unroll, explicit SIMD      0.71 ms  (5.42x)
```

`B` and `C` are bit-identical. The float recurrent-`τ` drifts **6.8** from the closed
form over the 1M-sample render (`drift` line); double drifts 2.6e-6.

### What this shows (the fair read)

1. **The recurrent baseline already vectorizes *within* a sample** — across the 8
   partials. So on a partial-rich kernel the SIMD lanes are spent regardless, and the
   `τ`-unroll stacks only ~1.2× on top by *also* using the time axis. On a lean kernel
   (one voice) the recurrent form leaves the width entirely unused **and** pays the
   per-sample state round-trip, so the unroll reclaims ~5–6×.
2. **The win is the `τ`-unroll, not the hand-written SIMD.** Once `τ` is a closed form
   the compiler takes the time axis on its own (`C`); on the lean kernel it even beats
   the explicit version (`B`). The grade analysis — which licenses replacing the
   `τ = ∫velocity` recurrence with the control-rate closed form — is the whole move.
   An engine that keeps `τ` recurrent (a phase-accumulator design such as idiomatic
   Faust) can't get any of this: there is no time axis for any backend to take.
3. **Accuracy, for free.** Phase accumulation in `float` decorrelates over a long
   render (drift 6.8 here); the closed form is exact at every sample. The closed form
   isn't just sometimes-faster — it's *correct* where the accumulator quietly isn't.

So the honest CPU read: grade-aware time-partition is a real but kernel-dependent win
(modest when partials soak the lanes, several-× when time is the only axis), plus a
real accuracy win. The dramatic parallelism — thousands of lanes, combinational
silicon — is the FPGA story this CPU bench structurally can't reach.
