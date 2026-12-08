#pragma once

#include "gpu_engine.h"

namespace ai_chat::gpu_engine {

// Backend-independent greedy token selection over an F32 logits row.
// The only device-to-host transfer is the selected uint32 token ID.
class GpuGreedySampler {
public:
    GpuGreedySampler() = default;
    GpuGreedySampler(const GpuGreedySampler&) = delete;
    GpuGreedySampler& operator=(const GpuGreedySampler&) = delete;

    Status initialize(Backend& backend);
    Status sample(const std::shared_ptr<Buffer>& logits,
                  uint64_t logits_offset_bytes,
                  uint32_t vocabulary_size,
                  int32_t& token_id);
    bool ready() const noexcept { return ready_; }
    uint64_t readback_bytes() const noexcept { return readback_bytes_; }
    uint64_t dispatch_count() const noexcept { return dispatch_count_; }

private:
    Status dispatch(const std::shared_ptr<Buffer>& logits,
                    uint64_t logits_offset_bytes,
                    uint32_t vocabulary_size,
                    uint32_t& token_id);

    Backend* backend_ = nullptr;
    std::shared_ptr<Buffer> output_;
    bool ready_ = false;
    uint64_t readback_bytes_ = 0;
    uint64_t dispatch_count_ = 0;
};

} // namespace ai_chat::gpu_engine
