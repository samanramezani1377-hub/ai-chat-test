#include "gpu_sampling.h"

#include <array>
#include <limits>
#include <string>
#include <utility>

namespace ai_chat::gpu_engine {
namespace {
constexpr uint32_t kWorkgroupSize = 64;

const char* wgsl_source() {
    return R"(
struct Logits { values: array<f32> };
struct Result { token: atomic<u32> };
@group(0) @binding(0) var<storage, read> logits: Logits;
@group(0) @binding(1) var<storage, read_write> result: array<u32>;
var<workgroup> partial_values: array<f32, 64>;
var<workgroup> partial_ids: array<u32, 64>;
var<workgroup> partial_invalid: array<u32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) lane: u32) {
    var best_value = -3.402823466e+38;
    var best_id = 0xffffffffu;
    let count = arrayLength(&logits.values);
    var invalid = 0u;
    var index = lane;
    loop {
        if (index >= count) { break; }
        let value = logits.values[index];
        if (!isFinite(value)) { invalid = 1u; }
        if (value > best_value || (value == best_value && index < best_id)) {
            best_value = value;
            best_id = index;
        }
        index = index + 64u;
    }
    partial_values[lane] = best_value;
    partial_ids[lane] = best_id;
    partial_invalid[lane] = invalid;
    workgroupBarrier();
    var stride = 32u;
    loop {
        if (stride == 0u) { break; }
        if (lane < stride) {
            let other_value = partial_values[lane + stride];
            let other_id = partial_ids[lane + stride];
            partial_invalid[lane] = partial_invalid[lane] | partial_invalid[lane + stride];
            if (other_value > partial_values[lane] ||
                (other_value == partial_values[lane] && other_id < partial_ids[lane])) {
                partial_values[lane] = other_value;
                partial_ids[lane] = other_id;
            }
        }
        workgroupBarrier();
        stride = stride / 2u;
    }
    if (lane == 0u) { result[0] = select(partial_ids[0], 0xffffffffu, partial_invalid[0] != 0u); }
}
)";
}
const char* glsl_source() {
    return R"(#version 310 es
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
layout(std430, binding = 0) readonly buffer LogitsBuffer { float values[]; } logits;
layout(std430, binding = 1) writeonly buffer ResultBuffer { uint token_id[]; } result;
shared float partial_values[64];
shared uint partial_ids[64];
shared uint partial_invalid[64];
void main() {
    uint lane = gl_LocalInvocationID.x;
    float best_value = -3.402823466e+38;
    uint best_id = 0xffffffffu;
    uint invalid = 0u;
    uint count = uint(logits.values.length());
    for (uint index = lane; index < count; index += 64u) {
        float value = logits.values[index];
        if (isnan(value) || isinf(value)) invalid = 1u;
        if (value > best_value || (value == best_value && index < best_id)) {
            best_value = value;
            best_id = index;
        }
    }
    partial_values[lane] = best_value;
    partial_ids[lane] = best_id;
    partial_invalid[lane] = invalid;
    barrier();
    for (uint stride = 32u; stride > 0u; stride >>= 1u) {
        if (lane < stride) {
            float other_value = partial_values[lane + stride];
            uint other_id = partial_ids[lane + stride];
            partial_invalid[lane] |= partial_invalid[lane + stride];
            if (other_value > partial_values[lane] ||
                (other_value == partial_values[lane] && other_id < partial_ids[lane])) {
                partial_values[lane] = other_value;
                partial_ids[lane] = other_id;
            }
        }
        barrier();
    }
    if (lane == 0u) result.token_id[0] = partial_invalid[0] != 0u ? 0xffffffffu : partial_ids[0];
}
)";
}

Status run_dispatch(Backend& backend, const ComputeDispatch& dispatch) {
    std::unique_ptr<CommandBatch> commands;
    Status status = backend.begin_commands(commands);
    if (!status.ok()) return status;
    if (!commands) return {StatusCode::BackendFailure, "GPU sampler received an empty command batch"};
    status = commands->dispatch_compute(dispatch);
    if (!status.ok()) return status;
    status = backend.submit(std::move(commands));
    if (!status.ok()) return status;
    if (!backend.healthy()) return {StatusCode::DeviceLost, "GPU sampler backend became unhealthy"};
    return backend.synchronize();
}
} // namespace

Status GpuGreedySampler::initialize(Backend& backend) {
    ready_ = false;
    backend_ = nullptr;
    output_.reset();
    readback_bytes_ = 0;
    dispatch_count_ = 0;

    BufferDesc output_desc;
    output_desc.size_bytes = sizeof(uint32_t);
    output_desc.alignment = alignof(uint32_t);
    output_desc.memory = MemoryDomain::Device;
    output_desc.persistent = true;
    output_desc.label = "gpu-sampler-token-id";
    Status status = backend.allocate(output_desc, output_);
    if (!status.ok()) return status;
    if (!output_ || output_->size_bytes() < sizeof(uint32_t))
        return {StatusCode::BackendFailure, "GPU sampler output buffer is undersized"};

    const std::array<float, 11> test_logits = {
        -4.0f, 0.25f, 3.0f, 1.0f, 3.0f, -8.0f, 2.0f, 0.0f, -1.0f, 2.5f, -2.0f
    };
    BufferDesc input_desc;
    input_desc.size_bytes = test_logits.size() * sizeof(float);
    input_desc.alignment = alignof(float);
    input_desc.memory = MemoryDomain::Device;
    input_desc.persistent = false;
    input_desc.label = "gpu-sampler-self-test-input";
    std::shared_ptr<Buffer> input;
    status = backend.allocate(input_desc, input);
    if (!status.ok()) return status;
    status = backend.upload(input, 0, test_logits.data(), input_desc.size_bytes);
    if (!status.ok()) return status;

    backend_ = &backend;
    uint32_t actual = UINT32_MAX;
    status = dispatch(input, 0, static_cast<uint32_t>(test_logits.size()), actual);
    if (!status.ok()) {
        backend_ = nullptr;
        output_.reset();
        return status;
    }
    // Ties resolve to the lowest token ID, matching std::max_element.
    if (actual != 2u) {
        backend_ = nullptr;
        output_.reset();
        return {StatusCode::NumericalFailure, "GPU greedy sampler failed deterministic self-test"};
    }
    ready_ = true;
    return Status::success();
}

Status GpuGreedySampler::dispatch(const std::shared_ptr<Buffer>& logits,
                                  uint64_t logits_offset_bytes,
                                  uint32_t vocabulary_size,
                                  uint32_t& token_id) {
    if (!backend_ || !output_ || !logits || vocabulary_size == 0)
        return {StatusCode::NotReady, "GPU sampler is not initialized or received invalid logits"};
    const uint64_t bytes = static_cast<uint64_t>(vocabulary_size) * sizeof(float);
    if (logits_offset_bytes > logits->size_bytes() ||
        bytes > logits->size_bytes() - logits_offset_bytes)
        return {StatusCode::InvalidArgument, "GPU sampler logits range exceeds its backing buffer"};

    ComputeDispatch dispatch;
    dispatch.label = "generic-gpu-greedy-sampler";
    dispatch.kernel_id = backend_->kind() == BackendKind::DawnWebGpu
        ? "dawn-gpu-greedy-sampler-f32-v1" : "gles-gpu-greedy-sampler-f32-v1";
    dispatch.backend = backend_->kind();
    dispatch.validation = KernelValidation::Validated;
    dispatch.entry_point = "main";
    if (backend_->kind() == BackendKind::DawnWebGpu) dispatch.wgsl_source = wgsl_source();
    else if (backend_->kind() == BackendKind::OpenGles) dispatch.glsl_source = glsl_source();
    else return {StatusCode::Unsupported, "GPU sampler does not recognize the active backend"};
    dispatch.bindings = {
        {0, logits, logits_offset_bytes, bytes},
        {1, output_, 0, sizeof(uint32_t)}
    };
    dispatch.workgroups_x = 1;
    dispatch.workgroups_y = 1;
    dispatch.workgroups_z = 1;
    dispatch.workgroup_size_x = kWorkgroupSize;
    dispatch.workgroup_size_y = 1;
    dispatch.workgroup_size_z = 1;

    Status status = run_dispatch(*backend_, dispatch);
    if (!status.ok()) return status;
    status = backend_->readback(output_, 0, &token_id, sizeof(token_id));
    if (!status.ok()) return status;
    ++dispatch_count_;
    readback_bytes_ += sizeof(token_id);
    if (token_id == UINT32_MAX)
        return {StatusCode::NumericalFailure, "GPU sampler detected non-finite logits"};
    if (token_id >= vocabulary_size)
        return {StatusCode::NumericalFailure, "GPU sampler returned a token outside the vocabulary"};
    return Status::success();
}

Status GpuGreedySampler::sample(const std::shared_ptr<Buffer>& logits,
                                uint64_t logits_offset_bytes,
                                uint32_t vocabulary_size,
                                int32_t& token_id) {
    token_id = -1;
    if (!ready_) return {StatusCode::NotReady, "GPU sampler has not passed backend self-test"};
    uint32_t selected = UINT32_MAX;
    Status status = dispatch(logits, logits_offset_bytes, vocabulary_size, selected);
    if (!status.ok()) return status;
    if (selected > static_cast<uint32_t>(std::numeric_limits<int32_t>::max()))
        return {StatusCode::InvalidArgument, "GPU sampler token ID exceeds int32 range"};
    token_id = static_cast<int32_t>(selected);
    return Status::success();
}

} // namespace ai_chat::gpu_engine
