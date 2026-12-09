# Instrument the exact Dawn EGL implementation used by the pinned AndroidX AAR.
# Diagnostics only: preserve EGL return values and leave EGL error consumption to Dawn.
if (NOT DEFINED ${ai_chat_dawn_SOURCE_DIR} OR NOT IS_DIRECTORY "${ai_chat_dawn_SOURCE_DIR}")
    message(FATAL_ERROR "AI Chat Dawn EGL diagnostics: Dawn source directory is unavailable")
endif()
set(_ai_chat_dawn_egl_file "${ai_chat_dawn_SOURCE_DIR}/src/dawn/native/opengl/UtilsEGL.cpp")
if (NOT EXISTS "${_ai_chat_dawn_egl_file}")
    message(FATAL_ERROR "AI Chat Dawn EGL diagnostics: pinned Dawn UtilsEGL.cpp is missing")
endif()
file(READ "${_ai_chat_dawn_egl_file}" _ai_chat_dawn_egl)
if (NOT _ai_chat_dawn_egl MATCHES "AI_CHAT_DAWN_EGL_THREAD_DIAGNOSTICS_V1")
    foreach(_required_symbol IN ITEMS "eglMakeCurrent(" "eglCreateContext(" "eglDestroyContext(" "namespace dawn")
        string(FIND "${_ai_chat_dawn_egl}" "${_required_symbol}" _symbol_pos)
        if (_symbol_pos EQUAL -1)
            message(FATAL_ERROR "AI Chat Dawn EGL diagnostics: expected anchor '${_required_symbol}' is missing")
        endif()
    endforeach()
    string(REPLACE "eglMakeCurrent(" "ai_chat_trace_egl_make_current(" _ai_chat_dawn_egl "${_ai_chat_dawn_egl}")
    string(REPLACE "eglCreateContext(" "ai_chat_trace_egl_create_context(" _ai_chat_dawn_egl "${_ai_chat_dawn_egl}")
    string(REPLACE "eglDestroyContext(" "ai_chat_trace_egl_destroy_context(" _ai_chat_dawn_egl "${_ai_chat_dawn_egl}")
    string(FIND "${_ai_chat_dawn_egl}" "namespace dawn" _ai_chat_namespace_pos)
    string(SUBSTRING "${_ai_chat_dawn_egl}" 0 _ai_chat_namespace_pos _ai_chat_dawn_egl_before)
    string(SUBSTRING "${_ai_chat_dawn_egl}" _ai_chat_namespace_pos -1 _ai_chat_dawn_egl_after)
    set(_ai_chat_dawn_egl_helpers [=[
#include <android/log.h>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <sys/syscall.h>
#include <unistd.h>
namespace {
std::mutex g_ai_chat_egl_owner_mutex;
std::unordered_map<uintptr_t, long> g_ai_chat_egl_context_owners;
template <typename T>
static unsigned long long ai_chat_egl_handle(T handle) {
    return static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(handle));
}
static EGLContext ai_chat_trace_egl_create_context(EGLDisplay display, EGLConfig config, EGLContext share_context, const EGLint * attributes) {
    const long tid = static_cast<long>(syscall(SYS_gettid));
    EGLContext context = ::eglCreateContext(display, config, share_context, attributes);
    __android_log_print(ANDROID_LOG_WARN, "AIChatDawnEGL",
        "AI_CHAT_DAWN_EGL_CREATE_CONTEXT tid=%ld display=%llx shareContext=%llx createdContext=%llx success=%d",
        tid, ai_chat_egl_handle(display), ai_chat_egl_handle(share_context), ai_chat_egl_handle(context), context != EGL_NO_CONTEXT ? 1 : 0);
    return context;
}
static EGLBoolean ai_chat_trace_egl_make_current(EGLDisplay display, EGLSurface draw, EGLSurface read, EGLContext context) {
    const long tid = static_cast<long>(syscall(SYS_gettid));
    const EGLDisplay prior_display = eglGetCurrentDisplay();
    const EGLContext prior_context = eglGetCurrentContext();
    const EGLSurface prior_draw = eglGetCurrentSurface(EGL_DRAW);
    const EGLSurface prior_read = eglGetCurrentSurface(EGL_READ);
    const uintptr_t requested_key = reinterpret_cast<uintptr_t>(context);
    const uintptr_t prior_key = reinterpret_cast<uintptr_t>(prior_context);
    long recorded_owner_tid = -1;
    {
        std::lock_guard<std::mutex> lock(g_ai_chat_egl_owner_mutex);
        const auto owner = g_ai_chat_egl_context_owners.find(requested_key);
        if (requested_key != 0 && owner != g_ai_chat_egl_context_owners.end()) recorded_owner_tid = owner->second;
    }
    const bool ownership_conflict = recorded_owner_tid >= 0 && recorded_owner_tid != tid;
    const EGLBoolean result = ::eglMakeCurrent(display, draw, read, context);
    const EGLContext current_after = eglGetCurrentContext();
    if (result == EGL_TRUE) {
        std::lock_guard<std::mutex> lock(g_ai_chat_egl_owner_mutex);
        if (prior_key != 0 && prior_key != requested_key) {
            const auto prior_owner = g_ai_chat_egl_context_owners.find(prior_key);
            if (prior_owner != g_ai_chat_egl_context_owners.end() && prior_owner->second == tid) g_ai_chat_egl_context_owners.erase(prior_owner);
        }
        if (requested_key != 0) g_ai_chat_egl_context_owners[requested_key] = tid;
        else if (prior_key != 0) {
            const auto prior_owner = g_ai_chat_egl_context_owners.find(prior_key);
            if (prior_owner != g_ai_chat_egl_context_owners.end() && prior_owner->second == tid) g_ai_chat_egl_context_owners.erase(prior_owner);
        }
    }
    __android_log_print(ANDROID_LOG_WARN, "AIChatDawnEGL",
        "AI_CHAT_DAWN_EGL_MAKE_CURRENT tid=%ld display=%llx requestedContext=%llx draw=%llx read=%llx priorDisplay=%llx priorContext=%llx priorDraw=%llx priorRead=%llx recordedOwnerTid=%ld ownershipConflict=%d result=%d currentAfter=%llx",
        tid, ai_chat_egl_handle(display), ai_chat_egl_handle(context), ai_chat_egl_handle(draw), ai_chat_egl_handle(read),
        ai_chat_egl_handle(prior_display), ai_chat_egl_handle(prior_context), ai_chat_egl_handle(prior_draw), ai_chat_egl_handle(prior_read),
        recorded_owner_tid, ownership_conflict ? 1 : 0, result == EGL_TRUE ? 1 : 0, ai_chat_egl_handle(current_after));
    return result;
}
static EGLBoolean ai_chat_trace_egl_destroy_context(EGLDisplay display, EGLContext context) {
    const long tid = static_cast<long>(syscall(SYS_gettid));
    const EGLBoolean result = ::eglDestroyContext(display, context);
    if (result == EGL_TRUE) {
        std::lock_guard<std::mutex> lock(g_ai_chat_egl_owner_mutex);
        g_ai_chat_egl_context_owners.erase(reinterpret_cast<uintptr_t>(context));
    }
    __android_log_print(ANDROID_LOG_WARN, "AIChatDawnEGL",
        "AI_CHAT_DAWN_EGL_DESTROY_CONTEXT tid=%ld display=%llx context=%llx success=%d",
        tid, ai_chat_egl_handle(display), ai_chat_egl_handle(context), result == EGL_TRUE ? 1 : 0);
    return result;
}
}  // namespace
// AI_CHAT_DAWN_EGL_THREAD_DIAGNOSTICS_V1
]=])
    string(APPEND "${_ai_chat_dawn_egl_before}" "${_ai_chat_dawn_egl_helpers}")
    set(_ai_chat_dawn_egl "${_ai_chat_dawn_egl_before}${_ai_chat_dawn_egl_after}")
    file(WRITE "${_ai_chat_dawn_egl_file}" "${_ai_chat_dawn_egl}")
endif()
file(READ "${_ai_chat_dawn_egl_file}" _ai_chat_dawn_egl_verify)
foreach(_required_marker IN ITEMS "AI_CHAT_DAWN_EGL_THREAD_DIAGNOSTICS_V1" "ai_chat_trace_egl_make_current(" "AI_CHAT_DAWN_EGL_MAKE_CURRENT" "recorded_owner_tid" "eglGetCurrentContext()")
    string(FIND "${_ai_chat_dawn_egl_verify}" "${_required_marker}" _marker_pos)
    if (_marker_pos EQUAL -1)
        message(FATAL_ERROR "AI Chat Dawn EGL diagnostics incomplete: '${_required_marker}'")
    endif()
endforeach()
message(STATUS "AI Chat: Dawn EGL context/thread ownership diagnostics enabled")
