# Harden and instrument recurrent/hybrid state-cache allocation in the pinned llama.cpp build.
# This module is deliberately model-family agnostic: it preserves the upstream per-layer
# backend placement selected by offload_kqv and never forces recurrent models to CPU.
if (NOT DEFINED llama_cpp_SOURCE_DIR)
    message(FATAL_ERROR "llama_cpp_SOURCE_DIR is required")
endif()

set(_memory_file "${llama_cpp_SOURCE_DIR}/src/llama-memory-recurrent.cpp")
if (NOT EXISTS "${_memory_file}")
    message(FATAL_ERROR "AI Chat recurrent memory patch: pinned source is missing: ${_memory_file}")
endif()

file(READ "${_memory_file}" _memory)
if (NOT _memory MATCHES "AI_CHAT_RECURRENT_MEMORY_ALLOCATION_V2")
    # Timing support is used only for bounded constructor/allocation diagnostics.
    if (NOT _memory MATCHES "#include <chrono>")
        string(REPLACE "#include <cassert>" "#include <cassert>\n#include <chrono>" _memory "${_memory}")
    endif()

    ai_chat_replace_once(_memory
        "    const int32_t n_layer = hparams.n_layer();"
        "    const int32_t n_layer = hparams.n_layer();\n    const auto ai_chat_memory_started = std::chrono::steady_clock::now();\n    LLAMA_LOG_INFO(\"AI_CHAT_RECURRENT_MEMORY_BEGIN layers=%d cells=%u seqMax=%u rollbackSeq=%u offload=%d typeR=%s typeS=%s\\n\", n_layer, mem_size, n_seq_max, n_rs_seq, offload ? 1 : 0, ggml_type_name(type_r), ggml_type_name(type_s));"
        "record recurrent memory constructor inputs")

    ai_chat_replace_once(_memory
        "    std::map<ggml_backend_buffer_type_t, ggml_context_ptr, ggml_backend_buft_comparator> ctx_map;"
        "    std::map<ggml_backend_buffer_type_t, ggml_context_ptr, ggml_backend_buft_comparator> ctx_map;\n    std::map<ggml_backend_buffer_type_t, size_t, ggml_backend_buft_comparator> ai_chat_bytes_by_buft;\n    std::map<ggml_backend_buffer_type_t, size_t, ggml_backend_buft_comparator> ai_chat_tensors_by_buft;"
        "track expected cache bytes by actual buffer type")

    ai_chat_replace_once(_memory
        "            ggml_context * ctx = ggml_init(params);"
        "            LLAMA_LOG_INFO(\"AI_CHAT_RECURRENT_CONTEXT_CREATE_BEGIN buft=%s metadataBytes=%zu\\n\", ggml_backend_buft_name(buft), params.mem_size);\n            ggml_context * ctx = ggml_init(params);"
        "trace recurrent metadata context creation")

    ai_chat_replace_once(_memory
        "            ctx_map.emplace(buft, ctx);"
        "            LLAMA_LOG_INFO(\"AI_CHAT_RECURRENT_CONTEXT_CREATE_END buft=%s success=1\\n\", ggml_backend_buft_name(buft));\n            ctx_map.emplace(buft, ctx);"
        "trace recurrent metadata context success")

    ai_chat_replace_once(_memory
        "        LLAMA_LOG_DEBUG(\"%s, layer %3d: dev = %s\\n\", __func__, i, dev_name);"
        "        LLAMA_LOG_DEBUG(\"%s, layer %3d: dev = %s\\n\", __func__, i, dev_name);\n        LLAMA_LOG_INFO(\"AI_CHAT_RECURRENT_LAYER_PLACEMENT layer=%d device=%s buft=%s offload=%d\\n\", i, dev_name, ggml_backend_buft_name(buft), offload ? 1 : 0);"
        "trace the exact backend chosen for every recurrent layer")

    ai_chat_replace_once(_memory
        "        ggml_format_name(s, \"cache_s_l%d\", i);"
        "        ggml_format_name(s, \"cache_s_l%d\", i);\n        ai_chat_bytes_by_buft[buft] += ggml_nbytes(r) + ggml_nbytes(s);\n        ai_chat_tensors_by_buft[buft] += 2;"
        "account recurrent R and S tensor bytes before backend allocation")

    ai_chat_replace_once(_memory
        "            ggml_format_name(p, \"cache_ple_r_l%d\", i);"
        "            ggml_format_name(p, \"cache_ple_r_l%d\", i);\n            ai_chat_bytes_by_buft[buft] += ggml_nbytes(p);\n            ai_chat_tensors_by_buft[buft] += 1;"
        "account optional PLE recurrent tensor bytes")

    ai_chat_replace_once(_memory
[=[    for (auto & [buft, ctx] : ctx_map) {
        ggml_backend_buffer_t buf = ctxs_bufs.emplace(std::move(ctx), buft, "rs cache");]=]
[=[    for (auto & [buft, ctx] : ctx_map) {
        const size_t ai_chat_expected_bytes = ai_chat_bytes_by_buft[buft];
        const size_t ai_chat_tensor_count = ai_chat_tensors_by_buft[buft];
        const auto ai_chat_alloc_started = std::chrono::steady_clock::now();
        LLAMA_LOG_INFO("AI_CHAT_RECURRENT_BUFFER_ALLOC_BEGIN buft=%s tensors=%zu expectedBytes=%zu\\n", ggml_backend_buft_name(buft), ai_chat_tensor_count, ai_chat_expected_bytes);
        ggml_backend_buffer_t buf = nullptr;
        try {
            buf = ctxs_bufs.emplace(std::move(ctx), buft, "rs cache");
        } catch (const std::exception & error) {
            LLAMA_LOG_ERROR("AI_CHAT_RECURRENT_BUFFER_ALLOC_FAILED buft=%s expectedBytes=%zu error=%s\\n", ggml_backend_buft_name(buft), ai_chat_expected_bytes, error.what());
            throw;
        }
        LLAMA_LOG_INFO("AI_CHAT_RECURRENT_BUFFER_ALLOCATED buft=%s actualBytes=%zu expectedBytes=%zu tensors=%zu elapsedMs=%.3f\\n", ggml_backend_buft_name(buft), ggml_backend_buffer_get_size(buf), ai_chat_expected_bytes, ai_chat_tensor_count, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ai_chat_alloc_started).count());]=]
        "instrument llama.cpp b11960 recurrent buffer collection allocation")

    ai_chat_replace_once(_memory
            "        if (!buf) {\\n            throw std::runtime_error(\\\"failed to allocate buffer for rs cache\\\");\\n        }\\n        ggml_backend_buffer_clear(buf, 0);"
            "        if (!buf) {\\n            LLAMA_LOG_ERROR(\\\"AI_CHAT_RECURRENT_BUFFER_ALLOC_FAILED buft=%s tensors=%zu expectedBytes=%zu elapsedMs=%.3f\\\\n\\\", ggml_backend_buft_name(buft), ai_chat_tensor_count, ai_chat_expected_bytes, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ai_chat_alloc_started).count());\\n            throw std::runtime_error(\\\"failed to allocate buffer for rs cache\\\");\\n        }\\n        LLAMA_LOG_INFO(\\\"AI_CHAT_RECURRENT_BUFFER_ALLOCATED buft=%s actualBytes=%zu expectedBytes=%zu tensors=%zu elapsedMs=%.3f\\\\n\\\", ggml_backend_buft_name(buft), ggml_backend_buffer_get_size(buf), ai_chat_expected_bytes, ai_chat_tensor_count, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ai_chat_alloc_started).count());\\n        LLAMA_LOG_INFO(\\\"AI_CHAT_RECURRENT_BUFFER_CLEAR_BEGIN buft=%s bytes=%zu\\\\n\\\", ggml_backend_buft_name(buft), ggml_backend_buffer_get_size(buf));\\n        ggml_backend_buffer_clear(buf, 0);\\n        LLAMA_LOG_INFO(\\\"AI_CHAT_RECURRENT_BUFFER_CLEAR_END buft=%s success=1\\\\n\\\", ggml_backend_buft_name(buft));"
            "report legacy allocation failure and isolate buffer clear")
    else()
        ai_chat_replace_once(_memory
            "    for (auto & [buft, ctx] : ctx_map) {\\n        ggml_backend_buffer_t buf = ctxs_bufs.emplace(std::move(ctx), buft, \\\"rs cache\\\");"
            "    for (auto & [buft, ctx] : ctx_map) {\\n        const size_t ai_chat_expected_bytes = ai_chat_bytes_by_buft[buft];\\n        const size_t ai_chat_tensor_count = ai_chat_tensors_by_buft[buft];\\n        const auto ai_chat_alloc_started = std::chrono::steady_clock::now();\\n        LLAMA_LOG_INFO(\\\"AI_CHAT_RECURRENT_BUFFER_ALLOC_BEGIN buft=%s tensors=%zu expectedBytes=%zu\\\\n\\\", ggml_backend_buft_name(buft), ai_chat_tensor_count, ai_chat_expected_bytes);\\n        ggml_backend_buffer_t buf = nullptr;\\n        try {\\n            buf = ctxs_bufs.emplace(std::move(ctx), buft, \\\"rs cache\\\");\\n        } catch (const std::exception & error) {\\n            LLAMA_LOG_ERROR(\\\"AI_CHAT_RECURRENT_BUFFER_ALLOC_FAILED buft=%s expectedBytes=%zu error=%s\\\\n\\\", ggml_backend_buft_name(buft), ai_chat_expected_bytes, error.what());\\n            throw;\\n        }\\n        LLAMA_LOG_INFO(\\\"AI_CHAT_RECURRENT_BUFFER_ALLOCATED buft=%s actualBytes=%zu expectedBytes=%zu tensors=%zu elapsedMs=%.3f\\\\n\\\", ggml_backend_buft_name(buft), ggml_backend_buffer_get_size(buf), ai_chat_expected_bytes, ai_chat_tensor_count, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ai_chat_alloc_started).count());"
            "instrument llama.cpp b11960 recurrent buffer collection allocation")
    endif()

    ai_chat_replace_once(_memory
        "    }\n\n    if (is_empty()) {"
        "    }\n    LLAMA_LOG_INFO(\"AI_CHAT_RECURRENT_MEMORY_READY buffers=%zu elapsedMs=%.3f\\n\", ctxs_bufs.size(), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ai_chat_memory_started).count());\n\n    if (is_empty()) {"
        "record successful recurrent memory initialization")

    string(APPEND _memory "\n// AI_CHAT_RECURRENT_MEMORY_ALLOCATION_V2\n")
    file(WRITE "${_memory_file}" "${_memory}")
endif()

# Guard the row-count arithmetic and tensor handles before allocating recurrent state.
# These checks are architecture-neutral and preserve the original per-layer buft selection.
if (NOT _memory MATCHES "AI_CHAT_RECURRENT_MEMORY_ALLOCATION_V3") 
    ai_chat_replace_once(_memory
        "        const uint32_t n_rows = mem_size * (1 + n_rs_seq);"
        "        const uint64_t ai_chat_rows_wide = static_cast<uint64_t>(mem_size) * (1ULL + static_cast<uint64_t>(n_rs_seq));\n        if (ai_chat_rows_wide > std::numeric_limits<uint32_t>::max()) {\n            LLAMA_LOG_ERROR(\\"AI_CHAT_RECURRENT_MEMORY_INVALID rows=%llu maxRows=%u\\n\\", static_cast<unsigned long long>(ai_chat_rows_wide), std::numeric_limits<uint32_t>::max());\n            throw std::runtime_error(\\"recurrent state row count overflow\\");\n        }\n        const uint32_t n_rows = static_cast<uint32_t>(ai_chat_rows_wide);"
        "reject recurrent row-count overflow before tensor creation")
    ai_chat_replace_once(_memory
        "        ggml_tensor * s = ggml_new_tensor_2d(ctx, type_s, hparams.n_embd_s(), n_rows);\n        ggml_format_name(r, \"cache_r_l%d\", i);"
        "        ggml_tensor * s = ggml_new_tensor_2d(ctx, type_s, hparams.n_embd_s(), n_rows);\n        if (r == nullptr || s == nullptr) {\n            LLAMA_LOG_ERROR(\"AI_CHAT_RECURRENT_TENSOR_CREATE_FAILED layer=%d buft=%s rows=%u\\n\", i, ggml_backend_buft_name(buft), n_rows);\n            throw std::runtime_error(\"failed to create recurrent state tensors\");\n        }\n        ggml_format_name(r, \"cache_r_l%d\", i);"
        "check recurrent R/S tensor handles before naming or accounting")
    ai_chat_replace_once(_memory
        "            ggml_tensor * p = ggml_new_tensor_2d(ctx, type_r, hparams.ple_conv_state(), n_rows);\n            ggml_format_name(p, \"cache_ple_r_l%d\", i);"
        "            ggml_tensor * p = ggml_new_tensor_2d(ctx, type_r, hparams.ple_conv_state(), n_rows);\n            if (p == nullptr) {\n                LLAMA_LOG_ERROR(\"AI_CHAT_RECURRENT_PLE_TENSOR_CREATE_FAILED layer=%d buft=%s rows=%u\\n\", i, ggml_backend_buft_name(buft), n_rows);\n                throw std::runtime_error(\"failed to create recurrent PLE state tensor\");\n            }\n            ggml_format_name(p, \"cache_ple_r_l%d\", i);"
        "check optional PLE state tensor handle")
    ai_chat_replace_once(_memory
        "            ggml_context * ctx = ggml_init(params);\n            if (!ctx) {\n                return nullptr;\n            }"
        "            ggml_context * ctx = ggml_init(params);\n            if (!ctx) {\n                LLAMA_LOG_ERROR(\\"AI_CHAT_RECURRENT_CONTEXT_CREATE_FAILED buft=%s metadataBytes=%zu\\n\\", ggml_backend_buft_name(buft), params.mem_size);\n                return nullptr;\n            }"
        "report recurrent metadata context allocation failure")
    string(APPEND _memory "\n// AI_CHAT_RECURRENT_MEMORY_ALLOCATION_V3\n")
    file(WRITE "${_memory_file}" "${_memory}")
endif()

message(STATUS "AI Chat: recurrent/hybrid state-cache allocation tracing enabled")
