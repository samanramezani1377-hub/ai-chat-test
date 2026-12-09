# Instrument graph planning, backend splitting, and allocator reservation as separate stages.
# The trace is intentionally independent of model architecture and quantization.
if (NOT DEFINED llama_cpp_SOURCE_DIR)
    message(FATAL_ERROR "llama_cpp_SOURCE_DIR is required")
endif()

set(_backend_file "${llama_cpp_SOURCE_DIR}/ggml/src/ggml-backend.cpp")
set(_webgpu_file "${llama_cpp_SOURCE_DIR}/ggml/src/ggml-webgpu/ggml-webgpu.cpp")
if (NOT EXISTS "${_backend_file}" OR NOT EXISTS "${_webgpu_file}")
    message(FATAL_ERROR "AI Chat graph diagnostics: pinned GGML source files are missing")
endif()

file(READ "${_backend_file}" _backend)
if (NOT _backend MATCHES "AI_CHAT_GRAPH_RESERVE_DIAGNOSTICS_V3")
    if (NOT _backend MATCHES "#include <chrono>")
        string(REPLACE "#include <algorithm>" "#include <algorithm>\n#include <chrono>" _backend "${_backend}")
    endif()
    if (NOT _backend MATCHES "#include <stdexcept>")
        string(REPLACE "#include <chrono>" "#include <chrono>\n#include <stdexcept>" _backend "${_backend}")
    endif()

    # Replace the complete function body by locating stable function boundaries.
    # This upgrades the previous V1 patch even when FetchContent reuses its source tree.
    set(_reserve_start_anchor "bool ggml_backend_sched_reserve(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph) {")
    set(_reserve_end_anchor "\nbool ggml_backend_sched_alloc_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {")
    string(FIND "${_backend}" "${_reserve_start_anchor}" _reserve_start)
    string(FIND "${_backend}" "${_reserve_end_anchor}" _reserve_end)
    if (_reserve_start LESS 0 OR _reserve_end LESS 0 OR _reserve_end LESS _reserve_start)
        message(FATAL_ERROR "AI Chat graph diagnostics: scheduler reserve function boundaries not found")
    endif()
    math(EXPR _reserve_length "${_reserve_end} - ${_reserve_start}")
    string(SUBSTRING "${_backend}" 0 ${_reserve_start} _backend_before_reserve)
    string(SUBSTRING "${_backend}" ${_reserve_end} -1 _backend_after_reserve)
    set(_reserve_replacement [=[
bool ggml_backend_sched_reserve(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph) {
    GGML_ASSERT(sched);
    GGML_ASSERT((int)sched->hash_set.size >= measure_graph->n_nodes + measure_graph->n_leafs);

    // AI_CHAT_GRAPH_RESERVE_DIAGNOSTICS_V3
    const auto ai_chat_reserve_started = std::chrono::steady_clock::now();
    GGML_LOG_INFO("AI_CHAT_GRAPH_RESERVE_BEGIN inputNodes=%d inputLeafs=%d backends=%d\n",
        measure_graph->n_nodes, measure_graph->n_leafs, sched->n_backends);

    GGML_LOG_INFO("AI_CHAT_GRAPH_SYNC_BEGIN backends=%d\n", sched->n_backends);
    ggml_backend_sched_synchronize(sched);
    GGML_LOG_INFO("AI_CHAT_GRAPH_SYNC_END success=1\n");

    GGML_LOG_INFO("AI_CHAT_GRAPH_SPLIT_BEGIN inputNodes=%d inputLeafs=%d\n",
        measure_graph->n_nodes, measure_graph->n_leafs);
    try {
        ggml_backend_sched_split_graph(sched, measure_graph);
    } catch (const std::exception & err) {
        GGML_LOG_ERROR("AI_CHAT_GRAPH_SPLIT_FAILED stage=reserve reason=%s\n", err.what());
        return false;
    }
    GGML_LOG_INFO("AI_CHAT_GRAPH_SPLIT_END nodes=%d leafs=%d backends=%d splits=%d\n",
        sched->graph.n_nodes, sched->graph.n_leafs, sched->n_backends, sched->n_splits);

    const auto ai_chat_alloc_started = std::chrono::steady_clock::now();
    GGML_LOG_INFO("AI_CHAT_GRAPH_ALLOCATOR_RESERVE_BEGIN nodes=%d leafs=%d backends=%d splits=%d\n",
        sched->graph.n_nodes, sched->graph.n_leafs, sched->n_backends, sched->n_splits);
    const bool ai_chat_reserve_ok = ggml_gallocr_reserve_n(
        sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids);
    const double ai_chat_alloc_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - ai_chat_alloc_started).count();
    GGML_LOG_INFO("AI_CHAT_GRAPH_ALLOCATOR_RESERVE_END success=%d elapsedMs=%.3f\n",
        ai_chat_reserve_ok ? 1 : 0, ai_chat_alloc_ms);

    for (int ai_chat_backend_index = 0; ai_chat_backend_index < sched->n_backends; ++ai_chat_backend_index) {
        ggml_backend_t ai_chat_backend = sched->backends[ai_chat_backend_index];
        GGML_LOG_INFO("AI_CHAT_GRAPH_BACKEND_RESERVATION backend=%s buft=%s bytes=%zu success=%d\n",
            ggml_backend_name(ai_chat_backend), ggml_backend_buft_name(sched->bufts[ai_chat_backend_index]),
            ggml_backend_sched_get_buffer_size(sched, ai_chat_backend), ai_chat_reserve_ok ? 1 : 0);
    }

    if (!ai_chat_reserve_ok) {
        GGML_LOG_ERROR("AI_CHAT_GRAPH_RESERVE_FAILED stage=allocator nodes=%d leafs=%d backends=%d splits=%d elapsedMs=%.3f\n",
            sched->graph.n_nodes, sched->graph.n_leafs, sched->n_backends, sched->n_splits,
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ai_chat_reserve_started).count());
        return false;
    }

    ggml_backend_sched_reset(sched);
    GGML_LOG_INFO("AI_CHAT_GRAPH_RESERVE_END success=1 elapsedMs=%.3f\n",
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ai_chat_reserve_started).count());
    return true;
}
]=])
    set(_backend "${_backend_before_reserve}${_reserve_replacement}${_backend_after_reserve}")

    # Give graph-split context creation its own pre-abort checkpoint.
    if (NOT _backend MATCHES "AI_CHAT_GRAPH_SPLIT_INTERNAL_BEGIN")
    ai_chat_replace_once(_backend
        "void ggml_backend_sched_split_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {"
        "void ggml_backend_sched_split_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {\n    GGML_LOG_INFO(\"AI_CHAT_GRAPH_SPLIT_INTERNAL_BEGIN nodes=%d leafs=%d\\n\", graph->n_nodes, graph->n_leafs);"
        "record entry to backend graph splitting")
    endif()




    file(WRITE "${_backend_file}" "${_backend}")
endif()

# Upgrade cached FetchContent trees as well as clean builds. These safeguards use
# independent markers so later revisions are not skipped by the reservation V2 marker.
file(READ "${_backend_file}" _backend)
if (NOT _backend MATCHES "#include <stdexcept>")
    if (NOT _backend MATCHES "#include <chrono>")
        string(REPLACE "#include <algorithm>" "#include <algorithm>\n#include <chrono>" _backend "${_backend}")
    endif()
    string(REPLACE "#include <chrono>" "#include <chrono>\n#include <stdexcept>" _backend "${_backend}")
    file(WRITE "${_backend_file}" "${_backend}")
endif()

if (NOT _backend MATCHES "AI_CHAT_GRAPH_RUNTIME_SPLIT_GUARD_V1")
    if (NOT _backend MATCHES "AI_CHAT_GRAPH_SPLIT_FAILED stage=runtime")
        ai_chat_replace_once(_backend
        "    ggml_backend_sched_split_graph(sched, graph);\n\n    if (!ggml_backend_sched_alloc_splits(sched)) {"
        "    try {\n        ggml_backend_sched_split_graph(sched, graph);\n    } catch (const std::exception & err) {\n        GGML_LOG_ERROR(\"AI_CHAT_GRAPH_SPLIT_FAILED stage=runtime reason=%s\\n\", err.what());\n        return false;\n    }\n\n    if (!ggml_backend_sched_alloc_splits(sched)) {"
        "return a recoverable graph allocation failure instead of propagating exceptions during inference")
    endif()
    string(APPEND _backend "\n// AI_CHAT_GRAPH_RUNTIME_SPLIT_GUARD_V1\n")
    file(WRITE "${_backend_file}" "${_backend}")
endif()

# Add phase-level and last-node diagnostics inside the pinned scheduler split routine.
# These markers are deliberately emitted before potentially aborting GGML operations.
file(READ "${_backend_file}" _backend)
if (NOT _backend MATCHES "AI_CHAT_GRAPH_SPLIT_PHASE_TRACE_V1")
    ai_chat_replace_once(_backend
        "    // pass 1: assign backends to ops with pre-allocated inputs"
        "    GGML_LOG_INFO(\"AI_CHAT_GRAPH_SPLIT_PASS1_BEGIN nodes=%d leafs=%d\\n\", graph->n_nodes, graph->n_leafs);\n    // pass 1: assign backends to ops with pre-allocated inputs"
        "mark scheduler split pass 1 begin")
    ai_chat_replace_once(_backend
        "    // pass 2: expand current backend assignments"
        "    GGML_LOG_INFO(\"AI_CHAT_GRAPH_SPLIT_PASS1_END\\n\");\n    GGML_LOG_INFO(\"AI_CHAT_GRAPH_SPLIT_PASS2_BEGIN\\n\");\n    // pass 2: expand current backend assignments"
        "mark scheduler split pass 1 end and pass 2 begin")
    ai_chat_replace_once(_backend
        "    // pass 3: upgrade nodes to higher prio backends with compatible buffer types"
        "    GGML_LOG_INFO(\"AI_CHAT_GRAPH_SPLIT_PASS2_END\\n\");\n    GGML_LOG_INFO(\"AI_CHAT_GRAPH_SPLIT_PASS3_BEGIN\\n\");\n    // pass 3: upgrade nodes to higher prio backends with compatible buffer types"
        "mark scheduler split pass 2 end and pass 3 begin")
    ai_chat_replace_once(_backend
        "        int * node_backend_id = &tensor_backend_id(node);\n        if (*node_backend_id == -1) {\n            // unassigned node: find the backend with the most supported inputs"
        "        int * node_backend_id = &tensor_backend_id(node);\n        GGML_LOG_INFO(\"AI_CHAT_GRAPH_SPLIT_PASS3_NODE index=%d op=%d name=%s backend=%d\\n\", i, (int) node->op, node->name, *node_backend_id);\n        if (*node_backend_id == -1) {\n            // unassigned node: find the backend with the most supported inputs"
        "record the exact node before pass 3 backend capability checks")
    ai_chat_replace_once(_backend
        "    // pass 4: assign backends to remaining src from dst and view_src"
        "    GGML_LOG_INFO(\"AI_CHAT_GRAPH_SPLIT_PASS3_END\\n\");\n    GGML_LOG_INFO(\"AI_CHAT_GRAPH_SPLIT_PASS4_BEGIN\\n\");\n    // pass 4: assign backends to remaining src from dst and view_src"
        "mark scheduler split pass 3 end and pass 4 begin")
    ai_chat_replace_once(_backend
        "        GGML_ASSERT(*cur_backend_id != -1);"
        "        if (*cur_backend_id == -1) {\n            GGML_LOG_ERROR(\"AI_CHAT_GRAPH_SPLIT_PASS4_UNASSIGNED_NODE index=%d op=%d name=%s\\n\", i, (int) node->op, node->name);\n        }\n        GGML_ASSERT(*cur_backend_id != -1);"
        "identify an unassigned node before pass 4 assertion")
    ai_chat_replace_once(_backend
        "    // pass 5: split graph, find tensors that need to be copied"
        "    GGML_LOG_INFO(\"AI_CHAT_GRAPH_SPLIT_PASS4_END\\n\");\n    GGML_LOG_INFO(\"AI_CHAT_GRAPH_SPLIT_PASS5_BEGIN\\n\");\n    // pass 5: split graph, find tensors that need to be copied"
        "mark scheduler split pass 4 end and pass 5 begin")
    ai_chat_replace_once(_backend
        "            const int node_backend_id = tensor_backend_id(node);\n\n            GGML_ASSERT(node_backend_id != -1);"
        "            const int node_backend_id = tensor_backend_id(node);\n            GGML_LOG_INFO(\"AI_CHAT_GRAPH_SPLIT_PASS5_NODE index=%d op=%d name=%s backend=%d splits=%d\\n\", i, (int) node->op, node->name, node_backend_id, i_split + 1);\n\n            GGML_ASSERT(node_backend_id != -1);"
        "record the exact node before pass 5 split and copy handling")
    ai_chat_replace_once(_backend
        "    // pass 6: collect all input tensors into graph_inputs"
        "    GGML_LOG_INFO(\"AI_CHAT_GRAPH_SPLIT_PASS5_END splits=%d copies=%d\\n\", sched->n_splits, sched->n_copies);\n    GGML_LOG_INFO(\"AI_CHAT_GRAPH_SPLIT_PASS6_BEGIN\\n\");\n    // pass 6: collect all input tensors into graph_inputs"
        "mark scheduler split pass 5 end and pass 6 begin")
    ai_chat_replace_once(_backend
        "    // swap node_backend_ids and leaf _backend_ids with prevs"
        "    GGML_LOG_INFO(\"AI_CHAT_GRAPH_SPLIT_PASS6_END graphInputs=%d\\n\", sched->n_graph_inputs);\n    // swap node_backend_ids and leaf _backend_ids with prevs"
        "mark scheduler split pass 6 end")
    ai_chat_replace_once(_backend
        "    // optimize the split graphs and collect the allocation dependencies added by the backends"
        "    GGML_LOG_INFO(\"AI_CHAT_GRAPH_SPLIT_FINALIZE_BEGIN splits=%d graphInputs=%d\\n\", sched->n_splits, sched->n_graph_inputs);\n    // optimize the split graphs and collect the allocation dependencies added by the backends"
        "mark split graph finalization begin")
    ai_chat_replace_once(_backend
        "        sched->splits[i].graph.uid = ggml_graph_next_uid();\n    }\n}"
        "        sched->splits[i].graph.uid = ggml_graph_next_uid();\n    }\n    GGML_LOG_INFO(\"AI_CHAT_GRAPH_SPLIT_FINALIZE_END graphNodes=%d graphLeafs=%d splits=%d graphSize=%d\\n\", sched->graph.n_nodes, sched->graph.n_leafs, sched->n_splits, sched->graph_size);\n}"
        "mark split graph finalization completion")
    string(APPEND _backend "\n// AI_CHAT_GRAPH_SPLIT_PHASE_TRACE_V1\n")
    file(WRITE "${_backend_file}" "${_backend}")
endif()


# Pass 1 previously had only boundary markers. Trace each leaf/node and the
# backend lookup so a fatal assertion can be tied to the exact tensor.
file(READ "${_backend_file}" _backend)
if (NOT _backend MATCHES "AI_CHAT_GRAPH_SPLIT_PASS1_TENSOR_TRACE_V1")
    ai_chat_replace_once(_backend
        "    // pass 1: assign backends to ops with pre-allocated inputs"
        "    // pass 1: assign backends to ops with pre-allocated inputs\n    GGML_LOG_INFO(\"AI_CHAT_GRAPH_SPLIT_PASS1_LEAF_LOOP_BEGIN count=%d backends=%d\\n\", graph->n_leafs, sched->n_backends);"
        "mark pass 1 leaf assignment loop")
    ai_chat_replace_once(_backend
        "        struct ggml_tensor * leaf = graph->leafs[i];\n        int * leaf_backend_id = &tensor_backend_id(leaf);"
        "        struct ggml_tensor * leaf = graph->leafs[i];\n        int * leaf_backend_id = &tensor_backend_id(leaf);\n        GGML_LOG_INFO(\"AI_CHAT_GRAPH_SPLIT_PASS1_LEAF index=%d name=%s op=%d existingBackend=%d\\n\", i, leaf->name, (int) leaf->op, *leaf_backend_id);"
        "trace leaf before backend assignment")
    ai_chat_replace_once(_backend
        "            *leaf_backend_id = ggml_backend_sched_backend_id_from_cur(sched, leaf);"
        "            *leaf_backend_id = ggml_backend_sched_backend_id_from_cur(sched, leaf);\n            GGML_LOG_INFO(\"AI_CHAT_GRAPH_SPLIT_PASS1_LEAF_ASSIGNED index=%d backend=%d\\n\", i, *leaf_backend_id);"
        "trace leaf backend lookup result")
    ai_chat_replace_once(_backend
        "    for (int i = 0; i < graph->n_nodes; i++) {\n        struct ggml_tensor * node = graph->nodes[i];\n        int * node_backend_id = &tensor_backend_id(node);"
        "    GGML_LOG_INFO(\"AI_CHAT_GRAPH_SPLIT_PASS1_NODE_LOOP_BEGIN count=%d\\n\", graph->n_nodes);\n    for (int i = 0; i < graph->n_nodes; i++) {\n        struct ggml_tensor * node = graph->nodes[i];\n        int * node_backend_id = &tensor_backend_id(node);\n        GGML_LOG_INFO(\"AI_CHAT_GRAPH_SPLIT_PASS1_NODE index=%d name=%s op=%d existingBackend=%d\\n\", i, node->name, (int) node->op, *node_backend_id);"
        "trace node before backend assignment")
    ai_chat_replace_once(_backend
        "            *node_backend_id = ggml_backend_sched_backend_id_from_cur(sched, node);"
        "            *node_backend_id = ggml_backend_sched_backend_id_from_cur(sched, node);\n            GGML_LOG_INFO(\"AI_CHAT_GRAPH_SPLIT_PASS1_NODE_ASSIGNED index=%d backend=%d\\n\", i, *node_backend_id);"
        "trace node backend lookup result")
    string(APPEND _backend "\n// AI_CHAT_GRAPH_SPLIT_PASS1_TENSOR_TRACE_V1\n")
    file(WRITE "${_backend_file}" "${_backend}")
endif()

if (NOT _backend MATCHES "AI_CHAT_GRAPH_SPLIT_CONTEXT_FAILURE_V1")
    if (_backend MATCHES "AI_CHAT_GRAPH_SPLIT_CONTEXT_CREATE_BEGIN")
        if (NOT _backend MATCHES "throw std::runtime_error")
            ai_chat_replace_once(_backend
            "        GGML_ABORT(\"%s: failed to initialize context\\n\", __func__);"
            "        throw std::runtime_error(\"failed to initialize backend scheduler graph context\");"
            "convert cached scheduler context abort to recoverable exception")
        endif()
    else()
        ai_chat_replace_once(_backend
            "    sched->ctx = ggml_init(params);\n    if (sched->ctx == NULL) {\n        GGML_ABORT(\"%s: failed to initialize context\\n\", __func__);\n    }"
            "    GGML_LOG_INFO(\"AI_CHAT_GRAPH_SPLIT_CONTEXT_CREATE_BEGIN bytes=%zu\\n\", sched->context_buffer_size);\n    sched->ctx = ggml_init(params);\n    if (sched->ctx == NULL) {\n        GGML_LOG_ERROR(\"AI_CHAT_GRAPH_SPLIT_CONTEXT_CREATE_FAILED bytes=%zu\\n\", sched->context_buffer_size);\n        throw std::runtime_error(\"failed to initialize backend scheduler graph context\");\n    }\n    GGML_LOG_INFO(\"AI_CHAT_GRAPH_SPLIT_CONTEXT_CREATE_END success=1\\n\");"
            "trace and recover scheduler context allocation failure")
    endif()
    string(APPEND _backend "\n// AI_CHAT_GRAPH_SPLIT_CONTEXT_FAILURE_V1\n")
    file(WRITE "${_backend_file}" "${_backend}")
endif()

# Dawn buffer allocation checkpoint. BEGIN is emitted before entering Dawn, so it
# remains useful even if the driver aborts inside CreateBuffer.
file(READ "${_webgpu_file}" _webgpu)
if (NOT _webgpu MATCHES "AI_CHAT_WEBGPU_BUFFER_DIAGNOSTICS_V2")
    set(_buffer_anchor [=[
    ggml_webgpu_create_buffer(ctx->webgpu_global_ctx->device, buf, ROUNDUP_POW2(size, WEBGPU_STORAGE_BUF_BINDING_MULT),
                              wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc | wgpu::BufferUsage::CopyDst,
                              buf_name.c_str());
]=])
    set(_buffer_replacement [=[
    // AI_CHAT_WEBGPU_BUFFER_DIAGNOSTICS_V2
    const size_t ai_chat_aligned_size = ROUNDUP_POW2(size, WEBGPU_STORAGE_BUF_BINDING_MULT);
    GGML_LOG_INFO("AI_CHAT_WEBGPU_BUFFER_BEGIN id=%d name=%s device=%s requestedBytes=%zu alignedBytes=%zu maxBufferBytes=%llu maxStorageBindingBytes=%llu\n",
        buffer_id, buf_name.c_str(), ctx->device_name.c_str(), size, ai_chat_aligned_size,
        static_cast<unsigned long long>(ctx->webgpu_global_ctx->capabilities.limits.maxBufferSize),
        static_cast<unsigned long long>(ctx->webgpu_global_ctx->capabilities.limits.maxStorageBufferBindingSize));
    ggml_webgpu_create_buffer(ctx->webgpu_global_ctx->device, buf, ai_chat_aligned_size,
                              wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc | wgpu::BufferUsage::CopyDst,
                              buf_name.c_str());
    GGML_LOG_INFO("AI_CHAT_WEBGPU_BUFFER_RETURNED id=%d name=%s success=%d requestedBytes=%zu alignedBytes=%zu\n",
        buffer_id, buf_name.c_str(), buf != nullptr ? 1 : 0, size, ai_chat_aligned_size);
]=])
    if (_webgpu MATCHES "AI_CHAT_WEBGPU_BUFFER_DIAGNOSTICS_V1")
        set(_legacy_buffer_block [=[
    // AI_CHAT_WEBGPU_BUFFER_DIAGNOSTICS_V1
    const size_t ai_chat_aligned_size = ROUNDUP_POW2(size, WEBGPU_STORAGE_BUF_BINDING_MULT);
    GGML_LOG_INFO("AI_CHAT_WEBGPU_BUFFER_BEGIN id=%d name=%s device=%s requestedBytes=%zu alignedBytes=%zu maxStorageBindingBytes=%zu\n",
        buffer_id, buf_name.c_str(), ctx->device_name.c_str(), size, ai_chat_aligned_size,
        ctx->webgpu_global_ctx->capabilities.limits.maxStorageBufferBindingSize);
    ggml_webgpu_create_buffer(ctx->webgpu_global_ctx->device, buf, ai_chat_aligned_size,
                              wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc | wgpu::BufferUsage::CopyDst,
                              buf_name.c_str());
    GGML_LOG_INFO("AI_CHAT_WEBGPU_BUFFER_RETURNED id=%d name=%s requestedBytes=%zu alignedBytes=%zu\n",
        buffer_id, buf_name.c_str(), size, ai_chat_aligned_size);
]=])
        string(FIND "${_webgpu}" "${_legacy_buffer_block}" _legacy_buffer_pos)
        if (_legacy_buffer_pos LESS 0)
            message(FATAL_ERROR "AI Chat graph diagnostics: legacy WebGPU buffer block is incomplete")
        endif()
        string(REPLACE "${_legacy_buffer_block}" "${_buffer_replacement}" _webgpu "${_webgpu}")
    else()
        string(FIND "${_webgpu}" "${_buffer_anchor}" _buffer_pos)
        if (_buffer_pos LESS 0)
            message(FATAL_ERROR "AI Chat graph diagnostics: WebGPU buffer allocation anchor not found in pinned source")
        endif()
        string(REPLACE "${_buffer_anchor}" "${_buffer_replacement}" _webgpu "${_webgpu}")
    endif()
    file(WRITE "${_webgpu_file}" "${_webgpu}")
endif()

message(STATUS "AI Chat: staged graph split/reservation and WebGPU buffer diagnostics enabled")


# GGML scheduler leaves have GGML_OP_NONE and are data tensors, not executable
# operations. Assign their owning backend by buffer type alone. Requiring
# supports_op(leaf) incorrectly rejects GPU-resident weights (e.g. WebGPU),
# then the pre-allocation guard aborts before the real consuming op can be
# scheduled/copied to a backend that supports it.
file(READ "${_backend_file}" _backend)
if (NOT _backend MATCHES "AI_CHAT_GRAPH_SPLIT_OP_NONE_BUFFER_FIX_V1")
    set(_leaf_buffer_anchor [=[
        if (ggml_backend_supports_buft(sched->backends[i], buffer->buft) &&
            ggml_backend_supports_op(sched->backends[i], op)) {
]=])
    set(_leaf_buffer_replacement [=[
        if (ggml_backend_supports_buft(sched->backends[i], buffer->buft) &&
            (op->op == GGML_OP_NONE || ggml_backend_supports_op(sched->backends[i], op))) {
]=])
    string(FIND "${_backend}" "${_leaf_buffer_anchor}" _leaf_buffer_pos)
    if (_leaf_buffer_pos LESS 0)
        message(FATAL_ERROR "AI Chat graph diagnostics: scheduler buffer/backend selection anchor not found")
    endif()
    string(REPLACE "${_leaf_buffer_anchor}" "${_leaf_buffer_replacement}" _backend "${_backend}")
    string(APPEND _backend "\n// AI_CHAT_GRAPH_SPLIT_OP_NONE_BUFFER_FIX_V1\n")
    file(WRITE "${_backend_file}" "${_backend}")
endif()

# Capture the exact pre-allocated tensor buffer/backend compatibility matrix
# immediately before the upstream scheduler aborts on an unsupported buffer.
file(READ "${_backend_file}" _backend)
if (NOT _backend MATCHES "AI_CHAT_GRAPH_SPLIT_BUFFER_COMPAT_DIAGNOSTICS_V1")
    set(_buffer_abort_anchor [=[
        GGML_ABORT("pre-allocated tensor (%s) in a buffer (%s) that cannot run the operation (%s)", tensor->name, ggml_backend_buffer_name(buffer), ggml_op_name(tensor->op));
]=])
    set(_buffer_abort_replacement [=[
        // AI_CHAT_GRAPH_SPLIT_BUFFER_COMPAT_DIAGNOSTICS_V1
        GGML_LOG_ERROR("AI_CHAT_GRAPH_SPLIT_BUFFER_INCOMPATIBLE tensor=%s op=%s opId=%d buffer=%s buft=%s usage=%d bytes=%zu viewSrc=%s backends=%d\n",
            tensor->name, ggml_op_name(tensor->op), (int) tensor->op,
            ggml_backend_buffer_name(buffer),
            ggml_backend_buft_name(ggml_backend_buffer_get_type(buffer)),
            (int) ggml_backend_buffer_get_usage(buffer),
            ggml_backend_buffer_get_size(buffer),
            tensor->view_src != NULL ? tensor->view_src->name : "<none>",
            sched->n_backends);
        for (int ai_chat_b = 0; ai_chat_b < sched->n_backends; ++ai_chat_b) {
            const bool ai_chat_supports_buft =
                ggml_backend_supports_buft(sched->backends[ai_chat_b], buffer->buft);
            const bool ai_chat_supports_op =
                ggml_backend_supports_op(sched->backends[ai_chat_b], tensor);
            GGML_LOG_ERROR("AI_CHAT_GRAPH_SPLIT_BUFFER_BACKEND index=%d name=%s buftSupported=%d opSupported=%d priority=%s\n",
                ai_chat_b, ggml_backend_name(sched->backends[ai_chat_b]),
                ai_chat_supports_buft ? 1 : 0, ai_chat_supports_op ? 1 : 0,
                ai_chat_b == sched->n_backends - 1 ? "last" : "higher");
        }
        for (int ai_chat_src_i = 0; ai_chat_src_i < GGML_MAX_SRC; ++ai_chat_src_i) {
            const struct ggml_tensor * ai_chat_src = tensor->src[ai_chat_src_i];
            if (ai_chat_src == NULL) {
                continue;
            }
            ggml_backend_buffer_t ai_chat_src_buffer =
                ai_chat_src->view_src ? ai_chat_src->view_src->buffer : ai_chat_src->buffer;
            GGML_LOG_ERROR("AI_CHAT_GRAPH_SPLIT_BUFFER_SOURCE index=%d name=%s op=%s buffer=%s buft=%s bytes=%zu\n",
                ai_chat_src_i, ai_chat_src->name, ggml_op_name(ai_chat_src->op),
                ai_chat_src_buffer != NULL ? ggml_backend_buffer_name(ai_chat_src_buffer) : "<none>",
                ai_chat_src_buffer != NULL ? ggml_backend_buft_name(ggml_backend_buffer_get_type(ai_chat_src_buffer)) : "<none>",
                ggml_nbytes(ai_chat_src));
        }
        GGML_ABORT("pre-allocated tensor (%s) in a buffer (%s) that cannot run the operation (%s)", tensor->name, ggml_backend_buffer_name(buffer), ggml_op_name(tensor->op));
]=])
    string(FIND "${_backend}" "${_buffer_abort_anchor}" _buffer_abort_pos)
    if (_buffer_abort_pos LESS 0)
        message(FATAL_ERROR "AI Chat graph diagnostics: pre-allocated tensor abort anchor not found in pinned ggml-backend.cpp")
    endif()
    string(REPLACE "${_buffer_abort_anchor}" "${_buffer_abort_replacement}" _backend "${_backend}")
    string(APPEND _backend "\n// AI_CHAT_GRAPH_SPLIT_BUFFER_COMPAT_DIAGNOSTICS_V1\n")
    file(WRITE "${_backend_file}" "${_backend}")
endif()
