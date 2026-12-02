# tropical vs Faust

An external sanity check: is tropical in the same order of magnitude as a
mature DSP compiler, on a workload both can express?

Faust is the right first comparison because it is also a compiler — a whole
graph lowered to a single sample loop, the same fusion philosophy as
tropical's kernel — rather than a runtime graph of precompiled UGens.
Comparing against an interpreter would conflate fusion with per-sample math.

## Run

```sh
make build && make lean          # tropical side
brew install faust               # comparison side

benchmarks/faust_comparison/run.sh \
    --counts 64,256,512,1024,1536,2048 --precision double
```

Flags: `--precision double|single` (double matches tropical's f64 JIT; Faust
users often ship float, which vectorises better), `--counts`, `--buffer`,
`--blocks`, `--warmup`, `--settle-seconds`, `--faust-timeout` (passed as
Faust's `-t`; default 1800, because Faust's own default of 120 s aborts a
2048-term expression), `--skip-tropical`.

## Method

Three Faust variants separate two axes that a naive comparison conflates —
see [`findings.md`](findings.md). Both sides are measured identically: same
block size, rate, warmup, an isolated process per point, median over N blocks,
and `saturation = median block wall / (buffer / rate)`, the same metric as
`../oscillator_saturation`. Faust is compiled by the same LLVM the tropical
JIT uses, so codegen quality is not a hidden variable.

`bench_arch.cpp` is a Faust architecture file that wraps the generated DSP in
the same block loop `tropical_runtime_bench` uses. `dsp/gen_dsp.py` emits the
variants at a given voice count.

## Caveat that governs the whole table

tropical's `FixedSin` is a fixed-point polynomial on a Q2.30 datapath (the
probe output below labels it Q31); Faust's `os.osc`
compiles to a **truncated** lookup in a 65536-entry table — one load, no
interpolation (read the emitted `compute`: the index is
`int(65536.0 * phase)`, clamped). The two sit in different accuracy classes:

```
  tropical Q31 polynomial   max |error| 3.83e-9   -168.3 dB   ~28 bits
  Faust F1 truncated table  max |error| 9.59e-5    -80.4 dB   ~13 bits
                                          25017x    88.0 dB
```

So "ns per voice" is not the whole story, and the headline loss is mostly the
price of that accuracy difference rather than a property of the architecture.
`findings.md` says which single row is actually about the design.
