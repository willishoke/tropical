/**
 * @tropical/runtime-wasm (in-repo for now) — the browser-side consumer of
 * tropical's wasm codegen. Depends only on the `tropical_kernel_1` contract
 * (design/typed-kernel.md); knows nothing of the compiler. Extract to its own package when
 * a second consumer appears (see design notes / CLAUDE.md).
 */
export type { KernelManifest, KernelPort, KernelElem, KernelRole, FloatFormat } from './manifest.js'
export {
  kernelFrames, kernelParams, kernelOutputChannelCount, kernelOutputWordScale,
  kernelOutputElemBytes, kernelFloatFormat, controlPort,
  encodeWord, wordValue, isWordPort, wordRangeError, binary32RangeError, paramRangeError,
  MAX_KERNEL_OUTPUT_CHANNELS, CLOCK_FRAC_BITS, TAU_ELEM,
} from './manifest.js'
export type { KernelLayout } from './layout.js'
export { computeLayout } from './layout.js'
export { WasmKernel, importedMemoryMinPages, FADE_FRAMES, tauOfFrame } from './kernel.js'
export { ParamWriter } from './params.js'
