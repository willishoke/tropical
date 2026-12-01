#include "runtime/FlatRuntime.hpp"
#include "runtime/NumericProgramParser.hpp"

#ifdef TROPICAL_METAL
#include "metal/MetalKernel.hpp"
#endif

#include <algorithm>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>

namespace tropical_runtime
{

namespace
{

uint64_t read_u64_limbs(
  const KernelState & state, const std::string & base,
  bool & complete)
{
  uint64_t value = 0;
  complete = true;
  for (uint32_t limb = 0; limb < 4; ++limb)
  {
    const std::string name =
      "param:" + base + "#u" + std::to_string(limb);
    auto it = std::find(
      state.slot_names.begin(), state.slot_names.end(), name);
    if (it == state.slot_names.end())
    {
      complete = false;
      return 0;
    }
    const std::size_t index =
      static_cast<std::size_t>(it - state.slot_names.begin());
    if (index >= state.slots.size())
    {
      complete = false;
      return 0;
    }
    const uint64_t part =
      static_cast<uint64_t>(state.slots[index]) & UINT64_C(0xffff);
    value |= part << (16 * limb);
  }
  return value;
}

void write_u64_limbs(
  KernelState & state, const std::string & base, uint64_t value)
{
  for (uint32_t limb = 0; limb < 4; ++limb)
  {
    const std::string name =
      "param:" + base + "#u" + std::to_string(limb);
    auto it = std::find(
      state.slot_names.begin(), state.slot_names.end(), name);
    if (it == state.slot_names.end()) return;
    const std::size_t index =
      static_cast<std::size_t>(it - state.slot_names.begin());
    if (index >= state.slots.size()) return;
    state.slots[index] =
      static_cast<double>((value >> (16 * limb)) & UINT64_C(0xffff));
  }
}

double signed_sample_delta(uint64_t now, uint64_t then)
{
  return now >= then
    ? static_cast<double>(now - then)
    : -static_cast<double>(then - now);
}

// A glide's value `elapsed` samples into its ramp, op for op as the kernel
// evaluates it: `v0 + (v1 − v0)·(s·s·(3 − 2s))`, `s = clamp(elapsed/dur, 0, 1)`,
// every product and sum rounded on its own. The kernel never fuses a multiply
// into an add (no `contract` flag, no `fmuladd`), and the default
// `-ffp-contract=on` would fuse `v0 + delta·smooth` and `3 − 2s` here, moving
// the re-anchored start an ulp off the kernel's ramp (caught by the web
// differential, tests/web/param_dispatch_conformance.test.ts).
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
double glide_value(double v0, double v1, double elapsed, double dur)
{
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const double r = elapsed / dur;
  const double s = r < 0.0 ? 0.0 : (r > 1.0 ? 1.0 : r);
  const double square = s * s;
  const double twice = 2.0 * s;
  const double shoulder = 3.0 - twice;
  const double smooth = square * shoulder;
  const double delta = v1 - v0;
  const double ramp = delta * smooth;
  return v0 + ramp;
}

// The kernel's f64 → i64 conversion (`llvm.fptosi.sat.i64.f64`): truncate
// toward zero, saturate, NaN → 0.
int64_t trunc_sat_i64(double x)
{
  if (std::isnan(x)) return 0;
  if (x >= 9223372036854775808.0) return std::numeric_limits<int64_t>::max();
  if (x < -9223372036854775808.0) return std::numeric_limits<int64_t>::min();
  return static_cast<int64_t>(x);
}

// The kernel's i64 multiply: it wraps modulo 2⁶⁴ (the emitted `mul` carries
// no `nsw`). Signed overflow is undefined in C++, so the product is taken on
// unsigned words and read back as the two's-complement i64 (defined since
// C++20).
int64_t wrapping_mul(int64_t a, int64_t b)
{
  return static_cast<int64_t>(static_cast<uint64_t>(a) * static_cast<uint64_t>(b));
}

int64_t wrapping_add(int64_t a, int64_t b)
{
  return static_cast<int64_t>(static_cast<uint64_t>(a) + static_cast<uint64_t>(b));
}

// `⌊scale · clk / 2³²⌋` mod 2⁶⁴, op for op as the kernel's `scaleClockQ`
// (lean/Tropical/EmitArrow/Numerics.lean): the clock split at bit 32 and
// its low word at bit 16, every product wrapping, every `>>` arithmetic.
int64_t scale_clock_q(int64_t scale, int64_t clk)
{
  const int64_t hi = clk >> 32;
  const int64_t lo = clk & INT64_C(0xffffffff);
  const int64_t lo_hi = lo >> 16;
  const int64_t lo_lo = lo & INT64_C(0xffff);
  const int64_t p_hi = wrapping_mul(scale, hi);
  const int64_t p_lo_lo = wrapping_mul(scale, lo_lo) >> 16;
  const int64_t p_lo = wrapping_add(wrapping_mul(scale, lo_hi), p_lo_lo) >> 16;
  return wrapping_add(p_hi, p_lo);
}

// The phasor's phase on ℤ/2³² before its offset, `⌊inc · clk / 2¹⁶⌋ mod
// 2³²`, op for op as the oscillators compute it (`FixedSinOsc`,
// `phasorPhaseSig`): both products wrap, the fraction's is shifted
// arithmetically, the sum is masked to its low word.
uint64_t phasor_phase_q32(int64_t inc, int64_t clk)
{
  const int64_t whole = wrapping_mul(inc, clk >> 16);
  const int64_t frac = wrapping_mul(inc, clk & INT64_C(0xffff)) >> 16;
  return static_cast<uint64_t>(wrapping_add(whole, frac)) & UINT64_C(0xffffffff);
}

std::shared_ptr<const ObservationProgramImage>
make_observation_program_image(
  const KernelState & state, uint64_t program_version)
{
  auto image = std::make_shared<ObservationProgramImage>();
  image->program_version = program_version;
  image->kernel = state.kernel;
  image->frames = state.frames;
  image->output_channel_count = state.output_channel_count;
  image->output_format = state.output_format;
  image->input_slots = state.input_slots;
  image->slot_names = state.slot_names;
  image->slot_formats = state.slot_formats;
  image->initial_slots = state.slots;
  image->slot_lookup.reserve(image->slot_names.size());
  for (uint32_t i = 0; i < image->slot_names.size(); ++i)
    image->slot_lookup.emplace(image->slot_names[i], i);
  image->channel_names = state.channel_names;
  for (uint32_t c = 0; c < image->channel_names.size(); ++c)
    if (!image->channel_names[c].empty())
      image->channel_lookup.emplace(image->channel_names[c], c);
  return image;
}

std::shared_ptr<const ObservationControlImage>
make_observation_control_image(
  const ObservationProgramImage & program,
  const KernelState & audio_state, uint64_t control_version,
  uint64_t effective_sample_index)
{
  auto image = std::make_shared<ObservationControlImage>();
  image->control_version = control_version;
  image->effective_sample_index = effective_sample_index;
  image->slots = program.initial_slots;
  for (std::size_t i = 0;
       i < audio_state.slot_names.size() && i < audio_state.slots.size(); ++i)
  {
    const auto found = program.slot_lookup.find(audio_state.slot_names[i]);
    // A typed param's cell is its word's bits: carry it only into a slot of
    // the same format.
    const tropical_port::Format audio_format =
      i < audio_state.slot_formats.size() ? audio_state.slot_formats[i]
                                          : tropical_port::Format{};
    const tropical_port::Format program_format =
      found != program.slot_lookup.end() && found->second < program.slot_formats.size()
        ? program.slot_formats[found->second] : tropical_port::Format{};
    if (found != program.slot_lookup.end()
        && found->second < image->slots.size()
        && audio_format.elem == program_format.elem
        && audio_format.frac_bits == program_format.frac_bits)
      image->slots[found->second] = audio_state.slots[i];
  }
  return image;
}

} // namespace

FlatRuntime::FlatRuntime(unsigned int buffer_length)
  : outputBuffer(buffer_length, 0.0),
    buffer_length_(buffer_length),
    interleaved_output_buffer_(
      static_cast<std::size_t>(buffer_length)
        * tropical_jit::kMaxOutputChannels,
      0.0)
{
  if (buffer_length == 0)
    throw std::invalid_argument(
      "FlatRuntime: device buffer length must be nonzero");
}

FlatRuntime::~FlatRuntime() = default;

void FlatRuntime::process_offline()
{
#ifdef TROPICAL_METAL
  if (metal_audio_enabled_.load(std::memory_order_acquire))
  {
    wait_for_next_metal_tile("offline render");
    const uint64_t starvation_before =
      metal_tiles_->starvation_count();
    const uint64_t tags_before =
      metal_tiles_->tag_mismatch_count();
    process();
    if (metal_tiles_->starvation_count() != starvation_before
        || metal_tiles_->tag_mismatch_count() != tags_before)
      throw std::runtime_error(
        "FlatRuntime: offline Metal tile changed before consumption");
    return;
  }
#endif
  process();
}

void FlatRuntime::prepare_realtime_start(unsigned int process_cycles)
{
#ifdef TROPICAL_METAL
  if (metal_audio_enabled_.load(std::memory_order_acquire))
  {
    wait_for_next_metal_tile("real-time start");
    return;
  }
#endif
  for (unsigned int i = 0; i < process_cycles; ++i)
    process();
}

#ifdef TROPICAL_METAL
void FlatRuntime::wait_for_next_metal_tile(const char * purpose)
{
  const auto deadline =
    std::chrono::steady_clock::now() + std::chrono::seconds(30);
  while (!metal_tiles_->next_callback_ready_for_offline())
  {
    if (metal_tiles_->active_faulted())
      throw std::runtime_error(
        std::string("FlatRuntime: Metal epoch is faulted before ")
        + purpose);
    if (std::chrono::steady_clock::now() >= deadline)
      throw std::runtime_error(
        std::string("FlatRuntime: timed out waiting for Metal tile before ")
        + purpose);
    std::this_thread::yield();
  }
}

uint32_t FlatRuntime::configure_metal_render_tile_frames(
  uint32_t device_frames)
{
  static constexpr uint32_t kDefaultMinimumFrames = 512;
  static constexpr uint32_t kSafeAllocationCeiling = 16384;
  uint64_t frames = std::max<uint32_t>(
    kDefaultMinimumFrames, device_frames);
  frames =
    ((frames + device_frames - 1) / device_frames) * device_frames;

  if (const char * raw = std::getenv(
        "TROPICAL_METAL_RENDER_TILE_FRAMES");
      raw && *raw)
  {
    errno = 0;
    char * end = nullptr;
    const unsigned long parsed = std::strtoul(raw, &end, 10);
    if (errno != 0 || end == raw || *end != '\0'
        || parsed > std::numeric_limits<uint32_t>::max())
      throw std::invalid_argument(
        "FlatRuntime: TROPICAL_METAL_RENDER_TILE_FRAMES must be an integer");
    frames = parsed;
  }

  if (frames == 0 || frames < device_frames
      || frames % device_frames != 0
      || frames > kSafeAllocationCeiling)
    throw std::invalid_argument(
      "FlatRuntime: TROPICAL_METAL_RENDER_TILE_FRAMES must be a nonzero "
      "multiple of the device buffer length in [Bdev,16384]");
  return static_cast<uint32_t>(frames);
}

tropical_metal::RenderEpochRequest
FlatRuntime::make_metal_epoch_request(
  KernelState & state, uint64_t epoch_id,
  tropical_metal::EpochTransitionKind transition,
  uint64_t source_origin, uint32_t generation) const
{
  tropical_metal::RenderEpochRequest request;
  request.epoch_id = epoch_id;
  request.kernel = state.metal;
  request.output_channels = state.output_channel_count;
  request.sample_rate = state.sample_rate;
  request.source_origin = source_origin;
  request.transition = transition;
  if (generation == UINT32_MAX)
    generation = std::atomic_ref(state.control_published_gen)
                   .load(std::memory_order_acquire);
  const auto & slots = state.slot_generations[generation];
  request.slots.reserve(slots.size());
  for (double value : slots)
    request.slots.push_back(static_cast<float>(value));
  std::size_t column_count = 0;
  for (const auto & column : state.coeff_generations[generation])
    column_count += column.size();
  request.columns.reserve(column_count);
  for (const auto & column : state.coeff_generations[generation])
    for (int64_t value : column)
      request.columns.push_back(
        static_cast<float>(std::bit_cast<double>(value)));
  return request;
}

tropical_metal::EpochScheduleResult
FlatRuntime::schedule_metal_epoch_locked(
  KernelState & state,
  tropical_metal::EpochTransitionKind transition,
  uint64_t requested_source, uint32_t generation)
{
  const uint64_t epoch_id = next_metal_epoch_id_++;
  const auto retarget_deadline = std::chrono::steady_clock::now()
    + std::chrono::nanoseconds(
        tropical_metal::kActivationRetargetTimeoutNs);
  uint32_t retargets = 0;
  for (;;)
  {
    const auto reservation =
      metal_worker_->reserve(transition, requested_source);
    auto request = make_metal_epoch_request(
      state, epoch_id, transition,
      reservation.effective_sample_index, generation);
    request.fixed_activation = true;
    request.activation_frame = reservation.activation_frame;
    request.reservation_device_frame = reservation.device_frame;
    request.enqueue_device_frame = metal_worker_->device_frame();
    auto result = metal_worker_->schedule(std::move(request));
    if (result.retargeted)
    {
      ++retargets;
      if (retargets >= tropical_metal::kActivationRetargetLimit
          || std::chrono::steady_clock::now() >= retarget_deadline)
      {
        result.retargeted = false;
        result.error =
          "MetalRenderWorker: fixed activation remained late after "
          + std::to_string(retargets) + " retargets";
        return result;
      }
      continue;
    }
    return result;
  }
}

tropical_metal::EpochScheduleResult
FlatRuntime::publish_metal_control_snapshot_locked(
  KernelState & state, uint32_t state_index)
{
  auto generation = reserve_control_generation(state, state_index);
  materialize_control_snapshot(state, generation.target);
  auto scheduled = schedule_metal_epoch_locked(
    state, tropical_metal::EpochTransitionKind::Continuous, 0,
    generation.target);
  if (scheduled.ok)
    commit_control_snapshot(
      state, state_index, generation, scheduled.effective_sample_index);
  else
    release_control_snapshot_reservation(state_index, generation);
  return scheduled;
}
#endif

void FlatRuntime::set_sample_index(uint64_t idx)
{
  std::lock_guard<std::mutex> lock(build_mutex_);
#ifdef TROPICAL_METAL
  const uint32_t state_index =
    active_state_.load(std::memory_order_acquire);
  KernelState & state = states_[state_index];
  if (state.metal)
  {
    (void)schedule_metal_epoch_locked(
      state, tropical_metal::EpochTransitionKind::ClockJump, idx);
    return;
  }
#endif
  sample_index_request_seq_.fetch_add(1, std::memory_order_acq_rel);
  requested_sample_index_.store(idx, std::memory_order_release);
  if (RuntimeOwnershipTestSeam * seam =
        ownership_test_seam_.load(std::memory_order_acquire);
      seam && seam->pause_after_clock_payload.load(std::memory_order_acquire))
  {
    seam->clock_payload_stored.store(true, std::memory_order_release);
    while (!seam->release_clock.load(std::memory_order_acquire))
      std::this_thread::yield();
  }
  sample_index_request_seq_.fetch_add(1, std::memory_order_release);
}

// Map a kernel manifest into a fresh KernelState — everything except the
// function handles, which load fills (via compile_ir_text) between this and
// publish_state. The nested plan's instruction graph is metadata-only;
// codegen is Lean's (EmitLlvm).
KernelState FlatRuntime::build_kernel_state(const tropical_plan7::ParsedKernel1 & kernel)
{
  const tropical_plan7::ParsedPlan7 & parsed = kernel.plan;
  KernelState new_state;
  new_state.sample_rate    = parsed.sample_rate;
  new_state.output_channel_count = parsed.output_channel_count;
  new_state.array_names    = parsed.array_slot_names;
  new_state.metal_sample_threadgroups = parsed.metal_sample_threadgroups;
  new_state.metal_threadgroup_scratch_bytes =
    parsed.metal_threadgroup_scratch_bytes;
  if (kernel.frames != buffer_length_)
    throw std::runtime_error(
      "FlatRuntime: artifact compiled for " + std::to_string(kernel.frames)
      + " frames per call; this runtime renders " + std::to_string(buffer_length_));
  new_state.frames = kernel.frames;
  new_state.channel_names = kernel.output_channels;
  new_state.tau.assign(kernel.frames, 0);
  new_state.argv.assign(kernel.input_names.size() + 1, nullptr);

  // Slot array
  new_state.slots.assign(parsed.slot_count, 0.0);
  new_state.slot_names = parsed.slot_names;
  new_state.slot_formats.assign(parsed.slot_count, {});
  for (std::size_t i = 0;
       i < parsed.slot_defaults.size() && i < new_state.slots.size();
       ++i)
  {
    new_state.slots[i] = parsed.slot_defaults[i];
  }

  // The output port: an i32 word or f32 output renders into its own buffer.
  new_state.output_format = kernel.output_format;
  if (kernel.output_format.is_word())
    new_state.out_words.assign(
      static_cast<std::size_t>(kernel.frames) * kernel.output_channel_count, 0);
  if (kernel.output_format.elem == tropical_port::Elem::F32)
    new_state.out_binary32.assign(
      static_cast<std::size_t>(kernel.frames) * kernel.output_channel_count, 0.0f);

  // The param inputs, in port order, resolved to their slots by name. The
  // manifest's inputs after tau ARE the `param:` slots in slot order, but
  // resolving by name keeps the binding honest if that ever changes.
  for (std::size_t j = 1; j < kernel.input_names.size(); ++j)
  {
    const auto it = std::find(
      new_state.slot_names.begin(), new_state.slot_names.end(),
      kernel.input_names[j]);
    if (it == new_state.slot_names.end())
      throw std::runtime_error(
        "FlatRuntime: kernel input '" + kernel.input_names[j]
        + "' names no slot of the nested plan");
    const uint32_t slot = static_cast<uint32_t>(it - new_state.slot_names.begin());
    new_state.input_slots.push_back(slot);
    // A typed param: its cell holds the word (the manifest's integer
    // default). A binary32 param: its cell holds the binary32 default.
    const tropical_port::Format f = kernel.input_formats[j];
    if (f.is_word())
    {
      new_state.slot_formats[slot] = f;
      new_state.slots[slot] = tropical_port::cell_of_word(kernel.input_default_words[j]);
    }
    else if (f.elem == tropical_port::Elem::F32)
    {
      new_state.slot_formats[slot] = f;
      new_state.slots[slot] = tropical_port::cell_of_binary32(
        static_cast<float>(kernel.input_default_values[j]));
    }
  }
  for (auto & generation : new_state.slot_generations)
    generation = new_state.slots;
  new_state.audio_slots = new_state.slots;

  // Host-contract dispatch table — swaps with the plan it describes, like
  // slot_names. Field-copied because the runtime keeps its own struct (the
  // header stays free of the parser header).
  new_state.param_disciplines.reserve(parsed.param_disciplines.size());
  for (const auto & d : parsed.param_disciplines)
    new_state.param_disciplines.push_back(
      { d.name, d.discipline, d.glide_dur_sec, d.companions, d.clock,
        d.clock_velocity_slot, d.clock_origin_slot });

  // Host-side scratch exists only for the Metal pre-pass; the JIT kernel
  // allocates its own. Sized anyway: it is tiny and keeps the load path
  // uniform.
  new_state.coeff_temps.assign(parsed.program.register_count, 0);

  const auto & sizes = parsed.program.array_slot_sizes;
  new_state.array_storage.resize(sizes.size());
  for (std::size_t i = 0; i < sizes.size(); ++i)
    new_state.array_storage[i].assign(static_cast<std::size_t>(sizes[i]), 0);
  new_state.array_ptrs.resize(new_state.array_storage.size());
  new_state.array_sizes.resize(new_state.array_storage.size());
  for (std::size_t i = 0; i < new_state.array_storage.size(); ++i)
  {
    new_state.array_ptrs[i]  = new_state.array_storage[i].data();
    new_state.array_sizes[i] = new_state.array_storage[i].size();
  }

  // BANKS-AS-DATA: generation-buffer the coefficient columns the plan
  // advertises (see the KernelState comment for the protocol). Three
  // generations per column, sized like the slot's base storage; the Metal
  // pre-pass's pointer view starts as a copy of the base view
  // (publish_control_snapshot repoints column entries to its target generation).
  for (uint32_t s : parsed.coeff_array_slots)
    if (s < new_state.array_storage.size())
      new_state.coeff_array_slots.push_back(s);
  if (!new_state.coeff_array_slots.empty())
  {
    for (auto & gen : new_state.coeff_generations)
    {
      gen.resize(new_state.coeff_array_slots.size());
      for (std::size_t j = 0; j < new_state.coeff_array_slots.size(); ++j)
        gen[j].assign(
          new_state.array_storage[new_state.coeff_array_slots[j]].size(), 0);
    }
    new_state.coeff_array_ptrs = new_state.array_ptrs;
  }

  return new_state;
}

// Atomic double-buffer flip (CF-only: no by-name state transfer — see below).
// Assumes new_state already carries a populated kernel handle.
PublishedGeneration FlatRuntime::publish_state(
  KernelState && new_state, const KernelState * observation_state)
{
  std::lock_guard<std::mutex> lock(build_mutex_);
#ifdef TROPICAL_METAL
  if (new_state.metal)
  {
    if (!metal_worker_)
    {
      metal_worker_ =
        std::make_unique<tropical_metal::MetalRenderWorker>(
          *metal_tiles_, tropical_metal::MetalRenderWorker::RenderFunction{},
          &realtime_running_);
    }
    const uint64_t epoch_id = next_metal_epoch_id_++;
    const auto transition =
      metal_runtime_loaded_.load(std::memory_order_acquire)
        ? tropical_metal::EpochTransitionKind::HotSwap
        : tropical_metal::EpochTransitionKind::Fresh;
    auto request = make_metal_epoch_request(
      new_state, epoch_id, transition,
      published_sample_index_.load(std::memory_order_acquire));
    const auto scheduled = metal_worker_->schedule(std::move(request));
    if (!scheduled.ok)
      throw std::runtime_error(
        "FlatRuntime: initial Metal epoch failed: " + scheduled.error);
  }
#endif
  const uint32_t active   = active_state_.load(std::memory_order_acquire);
  const uint32_t inactive = 1U - active;
  for (;;)
  {
    StorageOwner expected = StorageOwner::Free;
    if (state_owners_[inactive].compare_exchange_strong(
          expected, StorageOwner::Writer,
          std::memory_order_acquire, std::memory_order_relaxed))
      break;
    if (RuntimeOwnershipTestSeam * seam =
          ownership_test_seam_.load(std::memory_order_acquire))
      seam->writer_waiting_for_state.store(true, std::memory_order_release);
    std::this_thread::yield();
  }

  // CF-only: no by-name state transfer on hot-swap. Registers/arrays/slots
  // zero-init from the fresh kernel. The audio-owned clock is runtime-global,
  // so a state flip cannot repeat, skip, or race its sample position.

  // Build the read-side image before moving the state. It contains only
  // immutable metadata, JIT function pointers, and copied controls, so the
  // observer never points into either movable KernelState slot.
  const PublishedGeneration generation = {
    recompile_version_.load(std::memory_order_relaxed) + 1,
    next_observation_control_version_++,
  };
  const KernelState & observation_source = observation_state
    ? *observation_state : new_state;
  auto observation_program =
    make_observation_program_image(
      observation_source, generation.program_version);
  auto observation_controls = make_observation_control_image(
    *observation_program, new_state, generation.control_version,
    published_sample_index_.load(std::memory_order_acquire));
  auto observation_snapshot = std::make_shared<ObservationSnapshot>();
  observation_snapshot->program = std::move(observation_program);
  observation_snapshot->controls = std::move(observation_controls);

  states_[inactive] = std::move(new_state);
  state_owners_[inactive].store(
    StorageOwner::Free, std::memory_order_release);

  // A new Metal kernel is unprimed (and JIT/sync Metal has the same E=C
  // mapping). Publish the state and its initial generation through the same
  // word audio captures. Audio never waits: if it is between its two phase
  // increments this control thread simply retries.
  state_requires_reprime_[inactive].store(true, std::memory_order_relaxed);
  const uint64_t state_bits = static_cast<uint64_t>(inactive) << 2;
  const uint64_t gen_bits =
    std::atomic_ref(states_[inactive].control_published_gen)
      .load(std::memory_order_acquire);
  for (;;)
  {
    uint64_t expected =
      capture_boundary_word_.load(std::memory_order_acquire);
    if ((expected & kCapturePhaseBit_) != 0)
    {
      std::this_thread::yield();
      continue;
    }
    const uint64_t desired =
      (expected & ~(kCaptureStateMask_ | kCaptureGenerationMask_))
      | state_bits | gen_bits;
    if (capture_boundary_word_.compare_exchange_weak(
          expected, desired,
          std::memory_order_release, std::memory_order_acquire))
      break;
  }
  active_state_.store(inactive, std::memory_order_release);
  output_channel_count_.store(
    states_[inactive].output_channel_count, std::memory_order_release);
  recompile_version_.store(
    generation.program_version, std::memory_order_release);
  std::atomic_store_explicit(
    &observation_snapshot_,
    std::shared_ptr<const ObservationSnapshot>(
      std::move(observation_snapshot)),
    std::memory_order_release);
#ifdef TROPICAL_METAL
  const bool metal = static_cast<bool>(states_[inactive].metal);
  metal_runtime_loaded_.store(metal, std::memory_order_release);
  metal_audio_enabled_.store(metal, std::memory_order_release);
#endif
  return generation;
}

bool FlatRuntime::load(const std::string & ir_text,
                       const std::string & msl_source,
                       const std::string & stage0_ir,
                       const std::string & manifest_json)
{
  return load_generation(
    ir_text, msl_source, stage0_ir, manifest_json).program_version != 0;
}

PublishedGeneration FlatRuntime::load_generation(
  const std::string & ir_text, const std::string & msl_source,
  const std::string & stage0_ir, const std::string & manifest_json)
{
  return load_with_observation_generation(
    ir_text, msl_source, stage0_ir, manifest_json, {}, {});
}

PublishedGeneration
FlatRuntime::load_with_observation_generation(
  const std::string & audio_ir, const std::string & audio_msl_source,
  const std::string & audio_stage0_ir,
  const std::string & audio_manifest_json,
  const std::string & observation_ir,
  const std::string & observation_manifest_json)
{
  using json = nlohmann::json;
  auto compile_jit_state = [this](
      const std::string & kernel_ir,
      const std::string & stage0_ir,
      const std::string & manifest_text) {
    const json manifest = json::parse(manifest_text);
    auto parsed = tropical_plan7::parse_kernel1(manifest);
    KernelState state = build_kernel_state(parsed);

    auto kernel_result =
      tropical_jit::OrcJitEngine::instance().compile_ir_text(
        kernel_ir, false, "tropical_kernel_argv");
    if (!kernel_result)
    {
      std::string err;
      llvm::handleAllErrors(kernel_result.takeError(),
        [&err](const llvm::ErrorInfoBase & e) { err = e.message(); });
      throw std::runtime_error(
        "FlatRuntime: IR JIT compilation failed: " + err);
    }
    state.kernel = reinterpret_cast<tropical_jit::KernelArgvFn>(*kernel_result);

    if (!stage0_ir.empty())
    {
      // The pre-pass runs only on control lanes; O0 minimizes compile
      // latency for what may be a large uniform instruction block.
      auto stage0_result =
        tropical_jit::OrcJitEngine::instance().compile_ir_text(
          stage0_ir, true, "tropical_stage0");
      if (!stage0_result)
      {
        std::string err;
        llvm::handleAllErrors(stage0_result.takeError(),
          [&err](const llvm::ErrorInfoBase & e) { err = e.message(); });
        throw std::runtime_error(
          "FlatRuntime: stage-0 pre-pass IR JIT compilation failed: " + err);
      }
      state.stage0 = reinterpret_cast<tropical_jit::Stage0Fn>(*stage0_result);
    }

    // Both artifacts must be fully initialized before the single publication.
    publish_control_snapshot(state);
    return state;
  };

  const bool has_observation_artifact =
    !observation_ir.empty() || !observation_manifest_json.empty();
  if (has_observation_artifact
      && (observation_ir.empty() || observation_manifest_json.empty()))
    throw std::invalid_argument(
      "FlatRuntime: observation IR and manifest must be supplied together");

  KernelState new_state = compile_jit_state(
    audio_ir, audio_stage0_ir, audio_manifest_json);
  std::unique_ptr<KernelState> observation_state;
  if (has_observation_artifact)
    observation_state = std::make_unique<KernelState>(compile_jit_state(
      observation_ir, {}, observation_manifest_json));

  if (!audio_msl_source.empty())
  {
#ifdef TROPICAL_METAL
    if (!metal_queue_ready_.load(std::memory_order_acquire))
    {
      metal_render_tile_frames_ =
        configure_metal_render_tile_frames(buffer_length_);
      metal_tiles_ = std::make_unique<EpochTileQueue>(
        buffer_length_, metal_render_tile_frames_,
        new_state.output_channel_count);
      metal_tiles_->synchronize_audio_coordinates(
        published_device_frame_.load(std::memory_order_acquire),
        published_sample_index_.load(std::memory_order_acquire));
      metal_queue_ready_.store(true, std::memory_order_release);
    }
    else if (metal_tiles_->output_channels()
             != new_state.output_channel_count)
      throw std::runtime_error(
        "FlatRuntime: a Metal runtime cannot change output channel count "
        "after its tile queue is initialized");
    std::string err;
    std::size_t column_floats = 0;
    for (const auto & column :
         new_state.coeff_generations[
           std::atomic_ref(new_state.control_published_gen)
             .load(std::memory_order_relaxed)])
    {
      if (column.size() > std::numeric_limits<uint32_t>::max()
          || column_floats
               > std::numeric_limits<uint32_t>::max() - column.size())
        throw std::runtime_error(
          "FlatRuntime: aggregate Metal coefficient columns exceed uint32");
      column_floats += column.size();
    }
    new_state.metal = tropical_metal::create(
      audio_msl_source, metal_render_tile_frames_, new_state.frames,
      new_state.output_channel_count,
      static_cast<uint32_t>(new_state.slots.size()),
      static_cast<uint32_t>(column_floats), err,
      new_state.metal_sample_threadgroups
        ? tropical_metal::DispatchKind::SampleThreadgroups
        : tropical_metal::DispatchKind::SampleThreads,
      new_state.metal_threadgroup_scratch_bytes);
    if (!new_state.metal)
      throw std::runtime_error("FlatRuntime: " + err);
#else
    throw std::runtime_error(
      "FlatRuntime: MSL source supplied but the engine was built without TROPICAL_METAL");
#endif
  }

  return publish_state(
    std::move(new_state), observation_state.get());
}

FlatRuntime::ControlGenerationReservation
FlatRuntime::reserve_control_generation(
  KernelState & state, uint32_t state_index)
{
  const uint32_t pub = std::atomic_ref(state.control_published_gen)
                         .load(std::memory_order_acquire);
  if (state_index == UINT32_MAX)
  {
    uint32_t target = 0;
    while (target == pub) ++target;
    return {target, false};
  }

  // Control writers are serialized by build_mutex_. They may wait/yield off
  // the real-time thread until a non-published generation is free.
  for (;;)
  {
    const uint32_t published =
      std::atomic_ref(state.control_published_gen)
        .load(std::memory_order_acquire);
    for (uint32_t target = 0;
         target < control_generation_owners_[state_index].size();
         ++target)
    {
      if (target == published) continue;
      StorageOwner expected = StorageOwner::Free;
      if (control_generation_owners_[state_index][target]
            .compare_exchange_strong(
              expected, StorageOwner::Writer,
              std::memory_order_acquire, std::memory_order_relaxed))
        return {target, true};
    }
    std::this_thread::yield();
  }
}

void FlatRuntime::materialize_control_snapshot(
  KernelState & state, uint32_t target)
{
  if (state.stage0)
  {
    int64_t ** arrays = state.array_ptrs.data();
    if (!state.coeff_array_slots.empty())
    {
      for (std::size_t j = 0; j < state.coeff_array_slots.size(); ++j)
        state.coeff_array_ptrs[state.coeff_array_slots[j]] =
          state.coeff_generations[target][j].data();
      arrays = state.coeff_array_ptrs.data();
    }
    std::fill(state.coeff_temps.begin(), state.coeff_temps.end(), 0);
    state.stage0(
      state.slots.data(), arrays, state.array_sizes.data(),
      state.coeff_temps.data());
  }
  std::copy(state.slots.begin(), state.slots.end(),
            state.slot_generations[target].begin());
}

void FlatRuntime::release_control_snapshot_reservation(
  uint32_t state_index, ControlGenerationReservation reservation)
{
  if (reservation.owned)
    control_generation_owners_[state_index][reservation.target].store(
      StorageOwner::Free, std::memory_order_release);
}

void FlatRuntime::commit_control_snapshot(
  KernelState & state, uint32_t state_index,
  ControlGenerationReservation reservation,
  uint64_t effective_sample_index)
{
  if (state_index == UINT32_MAX)
  {
    std::atomic_ref(state.control_published_gen)
      .store(reservation.target, std::memory_order_release);
    return;
  }

  release_control_snapshot_reservation(state_index, reservation);
  for (;;)
  {
    uint64_t expected =
      capture_boundary_word_.load(std::memory_order_acquire);
    if ((expected & kCapturePhaseBit_) != 0)
    {
      std::this_thread::yield();
      continue;
    }
    const uint32_t captured_state =
      static_cast<uint32_t>((expected & kCaptureStateMask_) >> 2);
    if (captured_state != state_index)
    {
      // build_mutex_ excludes a state flip here; this is defensive.
      std::this_thread::yield();
      continue;
    }
    const uint64_t desired =
      (expected & ~kCaptureGenerationMask_) | reservation.target;
    if (capture_boundary_word_.compare_exchange_weak(
          expected, desired,
          std::memory_order_release, std::memory_order_acquire))
      break;
  }
  std::atomic_ref(state.control_published_gen)
    .store(reservation.target, std::memory_order_release);
  publish_observation_controls_locked(state, effective_sample_index);
}

void FlatRuntime::publish_observation_controls_locked(
  const KernelState & state, uint64_t effective_sample_index)
{
  const auto current = std::atomic_load_explicit(
    &observation_snapshot_, std::memory_order_acquire);
  if (!current || !current->program) return;
  if (effective_sample_index == UINT64_MAX)
    effective_sample_index =
      published_sample_index_.load(std::memory_order_acquire);
  auto next = std::make_shared<ObservationSnapshot>();
  next->program = current->program;
  next->controls = make_observation_control_image(
    *current->program, state, next_observation_control_version_++,
    effective_sample_index);
  std::atomic_store_explicit(
    &observation_snapshot_,
    std::shared_ptr<const ObservationSnapshot>(std::move(next)),
    std::memory_order_release);
}

ParamDispatchResult FlatRuntime::dispatch_param_sync(
  const std::string & name, double value)
{
  if (!std::isfinite(value))
  {
    const uint64_t observed =
      published_sample_index_.load(std::memory_order_acquire);
    return {
      false, "set_param: value must be finite", {},
      observed, observed
    };
  }

  std::lock_guard<std::mutex> lock(build_mutex_);
  const uint32_t state_idx = active_state_.load(std::memory_order_acquire);
  KernelState & state = states_[state_idx];
  const uint64_t observed_sample_index =
    published_sample_index_.load(std::memory_order_acquire);
  const std::vector<double> base_slots = state.slots;
  auto reservation = reserve_control_generation(state, state_idx);

#ifdef TROPICAL_METAL
  if (state.metal)
  {
    const uint64_t epoch_id = next_metal_epoch_id_++;
    const auto retarget_deadline = std::chrono::steady_clock::now()
      + std::chrono::nanoseconds(
          tropical_metal::kActivationRetargetTimeoutNs);
    uint32_t retargets = 0;
    for (;;)
    {
      const auto epoch = metal_worker_->reserve(
        tropical_metal::EpochTransitionKind::Continuous);
      state.slots = base_slots;
      auto result = dispatch_param_sync_locked(
        state, state_idx, name, value,
        epoch.effective_sample_index);
      result.observed_sample_index = observed_sample_index;
      result.effective_sample_index =
        epoch.effective_sample_index;
      if (!result.ok)
      {
        state.slots = base_slots;
        release_control_snapshot_reservation(
          state_idx, reservation);
        return result;
      }

      materialize_control_snapshot(state, reservation.target);
      auto request = make_metal_epoch_request(
        state, epoch_id,
        tropical_metal::EpochTransitionKind::Continuous,
        epoch.effective_sample_index, reservation.target);
      request.fixed_activation = true;
      request.activation_frame = epoch.activation_frame;
      request.reservation_device_frame = epoch.device_frame;
      request.enqueue_device_frame = metal_worker_->device_frame();
      const auto scheduled =
        metal_worker_->schedule(std::move(request));
      if (scheduled.retargeted)
      {
        ++retargets;
        if (retargets >= tropical_metal::kActivationRetargetLimit
            || std::chrono::steady_clock::now() >= retarget_deadline)
        {
          state.slots = base_slots;
          release_control_snapshot_reservation(
            state_idx, reservation);
          result.ok = false;
          result.error =
            "set_param: Metal activation remained late after "
            + std::to_string(retargets) + " retargets";
          return result;
        }
        continue;
      }
      if (!scheduled.ok)
      {
        state.slots = base_slots;
        release_control_snapshot_reservation(
          state_idx, reservation);
        result.ok = false;
        result.error =
          "set_param: Metal epoch preparation failed: "
          + scheduled.error;
        return result;
      }
      commit_control_snapshot(
        state, state_idx, reservation, result.effective_sample_index);
      // The UI sender coalesces pointer events while this request is in
      // flight. Returning at audible acknowledgement, rather than candidate
      // publication, keeps the next write out of the worker queue and makes it
      // carry the latest pointer value at one clean activation boundary.
      if (!metal_worker_->wait_for_activation_acknowledgement(epoch_id))
      {
        result.ok = false;
        result.error =
          "set_param: Metal activation acknowledgement timed out";
      }
      return result;
    }
  }
#endif

  for (;;)
  {
    // Read C/E and the reset/fresh qualifiers under the audio boundary's
    // seqlock. Any capture crossing this snapshot changes the word and makes
    // the eventual publication CAS lose.
    uint64_t boundary_word = 0;
    uint64_t effective_sample_index = 0;
    for (;;)
    {
      boundary_word =
        capture_boundary_word_.load(std::memory_order_acquire);
      if ((boundary_word & kCapturePhaseBit_) != 0)
      {
        std::this_thread::yield();
        continue;
      }
      const uint64_t next_capture =
        next_capture_sample_index_.load(std::memory_order_relaxed);
      const uint64_t steady_effective =
        next_capture_effective_sample_index_.load(
          std::memory_order_relaxed);
      const uint64_t request_seq =
        sample_index_request_seq_.load(std::memory_order_acquire);
      const uint64_t applied_request_seq =
        audio_applied_sample_index_seq_.load(std::memory_order_relaxed);
      if ((request_seq & 1U) == 0 && request_seq != applied_request_seq)
        effective_sample_index =
          requested_sample_index_.load(std::memory_order_acquire);
      else if (state_requires_reprime_[state_idx].load(
                 std::memory_order_relaxed))
        effective_sample_index = next_capture;
      else
        effective_sample_index = steady_effective;
      if (capture_boundary_word_.load(std::memory_order_acquire)
          == boundary_word)
        break;
    }

    state.slots = base_slots;
    auto result = dispatch_param_sync_locked(
      state, state_idx, name, value, effective_sample_index);
    result.observed_sample_index = observed_sample_index;
    result.effective_sample_index = effective_sample_index;
    if (!result.ok)
    {
      state.slots = base_slots;
      release_control_snapshot_reservation(state_idx, reservation);
      return result;
    }
    materialize_control_snapshot(state, reservation.target);
    if (RuntimeOwnershipTestSeam * seam =
          ownership_test_seam_.load(std::memory_order_acquire);
        seam
        && seam->pause_after_dispatch_materialization.load(
          std::memory_order_acquire))
    {
      seam->dispatch_materialized.store(true, std::memory_order_release);
      while (!seam->release_dispatch.load(std::memory_order_acquire))
        std::this_thread::yield();
    }

    // Make the completed target capturable, then atomically replace only the
    // generation bits in the exact stable boundary word sampled above.
    release_control_snapshot_reservation(state_idx, reservation);
    const uint64_t desired =
      (boundary_word & ~kCaptureGenerationMask_) | reservation.target;
    if (capture_boundary_word_.compare_exchange_strong(
          boundary_word, desired,
          std::memory_order_release, std::memory_order_acquire))
    {
      std::atomic_ref(state.control_published_gen)
        .store(reservation.target, std::memory_order_release);
      publish_observation_controls_locked(
        state, result.effective_sample_index);
      return result;
    }

    // Audio crossed the candidate boundary (or another boundary-qualified
    // state transition won). The unpublished target cannot be captured;
    // reacquire it, recompute temporal companions at the new E, and retry.
    for (;;)
    {
      StorageOwner expected = StorageOwner::Free;
      if (control_generation_owners_[state_idx][reservation.target]
            .compare_exchange_strong(
              expected, StorageOwner::Writer,
              std::memory_order_acquire, std::memory_order_relaxed))
        break;
      std::this_thread::yield();
    }
  }
}

ParamDispatchResult FlatRuntime::dispatch_param_sync_at_sample_index(
  const std::string & name, double value, uint64_t sample_index)
{
  if (!std::isfinite(value))
    return {
      false, "set_param: value must be finite", {},
      sample_index, sample_index
    };

  std::lock_guard<std::mutex> lock(build_mutex_);
  const uint32_t state_idx = active_state_.load(std::memory_order_acquire);
  KernelState & state = states_[state_idx];
  auto result = dispatch_param_sync_locked(
    state, state_idx, name, value, sample_index);
  result.observed_sample_index = sample_index;
  result.effective_sample_index = sample_index;
  if (result.ok)
    publish_control_snapshot(state, state_idx, sample_index);
  return result;
}

ParamDispatchResult FlatRuntime::dispatch_param_sync_locked(
  KernelState & state, uint32_t state_idx, const std::string & name,
  double value, uint64_t sample_index)
{
  auto slot_of = [&state](const std::string & slot_name) -> uint32_t {
    for (uint32_t i = 0; i < state.slot_names.size(); ++i)
      if (state.slot_names[i] == slot_name) return i;
    return UINT32_MAX;
  };
  auto read = [&state](uint32_t i) {
    return i < state.slots.size() ? state.slots[i] : 0.0;
  };
  auto write = [&state](uint32_t i, double v) {
    if (i < state.slots.size()) state.slots[i] = v;
  };
  const ParamDiscipline * pd = state.find_discipline(name);
  const std::string discipline = pd ? pd->discipline : std::string{"raw"};
  auto fail = [&](std::string error) {
    return ParamDispatchResult{
      false, std::move(error), discipline, sample_index, sample_index
    };
  };
  auto commit = [&]() {
    return ParamDispatchResult{
      true, {}, discipline, sample_index, sample_index
    };
  };
  auto unknown = [&]() {
    auto result = fail("set_param: unknown param '" + name + "'");
    result.unknown_param = true;
    return result;
  };
  const double now = static_cast<double>(sample_index);

  // An integer or binary32 param is written raw: every other discipline
  // reads the real value and keeps f64 companions (a start sample, a clock
  // origin, a 32-bit phase offset),
  // and the compiler refuses to attach one to a typed port, as its
  // base or as a companion (`FlatPlan.portError?`), or to any param of a
  // binary32 artifact (`Kernel.ofPlan`; the web `ParamWriter` likewise).
  // Refuse here too, over every slot the discipline would touch: the base,
  // the companions the manifest lists, and the ones each discipline implies
  // by name.
  if (discipline != "raw")
  {
    std::vector<std::string> touched{name};
    if (pd)
      touched.insert(touched.end(), pd->companions.begin(), pd->companions.end());
    if (discipline == "glide")
      for (const char * suffix : {"#v0", "#v1", "#t0"}) touched.push_back(name + suffix);
    else if (discipline == "anchor" || discipline == "anchor_clock")
      touched.push_back(name + "#phase");
    for (const auto & slot_name : touched)
    {
      const uint32_t si = slot_of("param:" + slot_name);
      if (si == UINT32_MAX) continue;
      if (const tropical_port::Format * f = state.slot_encoded_format(si))
        return fail("set_param: '" + name + "': discipline '" + discipline
          + "' is not defined on the " + (f->is_word() ? "integer" : "binary32")
          + " slot 'param:" + slot_name
          + "' (an " + (f->is_word() ? "integer" : "f32") + " param is written raw)");
    }
  }

  if (discipline == "glide")
  {
    const uint32_t v0i = slot_of("param:" + name + "#v0");
    const uint32_t v1i = slot_of("param:" + name + "#v1");
    const uint32_t t0i = slot_of("param:" + name + "#t0");
    if (v0i == UINT32_MAX)
      return fail("set_param: no glide slots for '" + name + "'");
    const double dur_sec = pd->glide_dur_sec > 0.0
      ? pd->glide_dur_sec : 0.01;
    const double dur = state.sample_rate * dur_sec;
    const double v0 = read(v0i);
    const double v1 = read(v1i);
    const double t0 = read(t0i);
    bool exact_t0_available = false;
    const uint64_t exact_t0 =
      read_u64_limbs(state, name + "#t0", exact_t0_available);
    const double elapsed = exact_t0_available
      ? signed_sample_delta(sample_index, exact_t0)
      : now - t0;
    write(v0i, glide_value(v0, v1, elapsed, dur));
    write(v1i, value);
    write(t0i, now);
    write_u64_limbs(state, name + "#t0", sample_index);
    return commit();
  }

  if (discipline == "anchor" || discipline == "anchor_clock")
  {
    const uint32_t fi = slot_of("param:" + name);
    if (fi == UINT32_MAX)
      return unknown();
    const uint32_t pi = slot_of("param:" + name + "#phase");
    if (pi == UINT32_MAX)
    {
      write(fi, value);
      return commit();
    }
    // The clock the phasor reads, at `now`, as the kernel computes it: the
    // sample clock, or (`clock` names a velocity param) the master clock
    // `trunc(tau_base·SR·2¹⁶) + scaleClockQ(trunc(velocity·2³²), now·2¹⁶)`.
    int64_t clk = tropical_clock::clock_of_sample(sample_index);
    if (discipline == "anchor_clock")
    {
      // The clock's slots come only from what the plan declares: `clock`
      // names a param carrying the velocity discipline, whose companion is
      // the origin. The parser resolved both slots at decode and refuses a
      // plan where they do not resolve, and every load decodes through it.
      const int64_t origin_q = trunc_sat_i64(
        (read(pd->clock_origin_slot) * state.sample_rate)
          * static_cast<double>(INT64_C(1) << tropical_clock::kClockFracBits));
      const int64_t velocity_q =
        trunc_sat_i64(read(pd->clock_velocity_slot) * 4294967296.0);
      clk = wrapping_add(origin_q, scale_clock_q(velocity_q, clk));
    }
    // Exact on ℤ/2³²: off₁ = off₀ + Φ(inc₀, C) − Φ(inc₁, C), with the
    // kernel's own truncating conversions. off₁ is a multiple of 2⁻³² in
    // [0, 1), which the f64 slot holds exactly.
    const int64_t inc0 =
      trunc_sat_i64((read(fi) * 4294967296.0) / state.sample_rate);
    const int64_t inc1 =
      trunc_sat_i64((value * 4294967296.0) / state.sample_rate);
    const uint64_t off0 =
      static_cast<uint64_t>(trunc_sat_i64(read(pi) * 4294967296.0));
    const uint64_t off1 = (off0 + phasor_phase_q32(inc0, clk)
      - phasor_phase_q32(inc1, clk)) & UINT64_C(0xffffffff);
    write(pi, static_cast<double>(off1) / 4294967296.0);
    write(fi, value);
    return commit();
  }

  if (discipline == "velocity")
  {
    const uint32_t vi = slot_of("param:" + name);
    if (vi == UINT32_MAX)
      return unknown();
    std::string tau;
    if (!pd->companions.empty()) tau = pd->companions.front();
    else
    {
      tau = name;
      const std::size_t pos = tau.find("velocity");
      if (pos != std::string::npos) tau.replace(pos, 8, "tau_base");
    }
    const uint32_t ti = slot_of("param:" + tau);
    if (ti == UINT32_MAX)
      return fail("set_param: no origin slot '" + tau + "'");
    write(ti, read(ti) + (read(vi) - value) * now / state.sample_rate);
    write(vi, value);
    return commit();
  }

  const uint32_t bi = slot_of("param:" + name);
  if (bi == UINT32_MAX)
    return unknown();
  // A typed param's value must fit its format; past the range the word would
  // saturate, so the write is refused (the Lean `set_param` refuses it first).
  if (const tropical_port::Format * f = state.slot_encoded_format(bi))
  {
    const std::string range = tropical_port::range_error(*f, value);
    if (!range.empty())
      return fail("set_param: param '" + name + "': " + range);
  }
  write(bi, state.control_cell(bi, value));
  return commit();
}

} // namespace tropical_runtime
