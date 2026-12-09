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
- Instrument EGL context creation, make-current and destruction in Dawn
  UtilsEGL.cpp. Record Linux TID, requested/current EGL handles and the last
  owner TID observed by this translation unit.
- Preserve EGL return values. The diagnostic wrappers do not consume EGL
  errors, leaving that to Dawn's existing CheckEGL implementation.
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
The owner map only sees calls made through Dawn UtilsEGL.cpp; contexts made
current elsewhere will appear as unknown. CPU retry is correctness recovery,
not GPU acceleration.

## Device acceptance

1. Build the Android arm64 APK using the pinned AndroidX AAR metadata.
2. Run LFM3 1.7B Q4_0 with GPU Layers -1 and Context 8192.
3. Capture AIChatDawnEGL logcat entries and the native trace.
4. Correlate CREATE_CONTEXT, MAKE_CURRENT, DESTROY_CONTEXT,
   AI_CHAT_WEBGPU_GRAPH_THREAD and EGL_BAD_ACCESS. A recorded owner TID
   different from the current TID is evidence of a cross-thread conflict
   among the instrumented Dawn call sites.
5. Confirm either successful GPU prefill/decode, or a logged CPU recovery
   followed by a successful CPU retry. Compare output with the CPU baseline.
6. Only after the owner conflict is identified should a behavior-changing
   Dawn threading fix be selected.
