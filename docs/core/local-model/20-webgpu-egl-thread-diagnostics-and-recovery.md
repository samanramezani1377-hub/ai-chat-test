# Dawn EGL thread ownership and WebGPU device-loss recovery

## Evidence

The LFM3 1.7B Q4_0 CPU run completed successfully. The earlier WebGPU run
loaded the same GGUF and placed model tensors in WebGPU buffers, but failed
during the first prefill graph with a Device lost report and
eglMakeCurrent failed with EGL_BAD_ACCESS.

This is consistent with an EGL context/thread lifecycle failure, but the
error alone does not identify which thread owns the context.

## Changes

- Patch the exact Dawn revision fetched from the AndroidX AAR.
- Instrument the real ContextEGL make-current path, scoped lock acquisition,
  legacy DeprecatedMakeCurrent path, context creation/destruction, and CheckEGL
  error reporting. Record Linux TID and current/requested EGL handles.
- Enable Dawn's GLMakeCurrentDuringUseOnly behavior for this Android build:
  the EGL context is released/restored after each scoped use so a later GGML
  worker thread can acquire it. This is the first behavior-level correction
  for the observed EGL_BAD_ACCESS.
- Record native init, model-load and generation thread IDs.
- Detect terminal Dawn/GGML Device lost reports.
- If device loss happens before any token step is committed, discard the
  failed GPU context, reload the same model on CPU and replay the full prompt
  once. Existing CPU inference settings remain unchanged.
- Do not retry after partial output has been emitted, avoiding duplicated
  streamed text.
- Skip llama_synchronize during teardown of a context already marked lost.

## Limits

This patch does not claim to have fixed the underlying EGL owner conflict.
The instrumentation covers Dawn's actual ContextEGL and CheckEGL paths.
Legacy DeprecatedMakeCurrent calls are logged separately because they bypass
the scoped context migration policy. CPU retry is correctness recovery, not
GPU acceleration.

## Device acceptance

1. Build the Android arm64 APK using the pinned AndroidX AAR metadata.
2. Run LFM3 1.7B Q4_0 with GPU Layers -1 and Context 8192.
3. Open the in-app **عیب‌یابی** screen and copy the **گزارش کامل**. The
   dedicated **لاگ داخلی EGL / WebGPU** section is included automatically;
   no ADB, terminal, or external log viewer is needed.
4. Correlate CONTEXT_CREATED, BIND_BEGIN, BIND_RESULT, SCOPE_LOCK,
   CONTEXT_DESTROY, AI_CHAT_WEBGPU_GRAPH_THREAD and EGL_BAD_ACCESS. Compare
   Linux TIDs and EGL handles to identify whether the same context is bound
   concurrently or moved between worker threads without release.
5. Confirm either successful GPU prefill/decode, or a logged CPU recovery
   followed by a successful CPU retry. Compare output with the CPU baseline.


## In-app EGL diagnostics (no ADB required)

Dawn EGL events are sent through the exported `ai_chat_dawn_egl_trace`
bridge into the app-private native trace file. The Diagnostics screen reads
the dedicated `AI_CHAT_DAWN_EGL_*` records and shows the latest 120 entries
under **لاگ داخلی EGL / WebGPU**. Both the full Runtime Diagnostic Report and
the error report include this section, so copying the report is sufficient
for diagnosis. No external `adb logcat` command or developer tooling is
required from the device user.
