# Patch the exact Dawn source revision extracted from the AndroidX WebGPU AAR.
# EGL ownership is diagnosed at the actual ContextEGL bind path and at CheckEGL.
# Sources: src/dawn/native/opengl/UtilsEGL.cpp, src/dawn/native/opengl/ContextEGL.cpp,
# and src/dawn/native/opengl/PhysicalDeviceGL.cpp.
if (NOT DEFINED ai_chat_dawn_SOURCE_DIR OR NOT IS_DIRECTORY "${ai_chat_dawn_SOURCE_DIR}")
    message(FATAL_ERROR "AI Chat Dawn EGL diagnostics: Dawn source directory is unavailable")
endif()
set(_ai_chat_dawn_opengl_dir "${ai_chat_dawn_SOURCE_DIR}/src/dawn/native/opengl")
set(_ai_chat_dawn_utils "${_ai_chat_dawn_opengl_dir}/UtilsEGL.cpp")
set(_ai_chat_dawn_context "${_ai_chat_dawn_opengl_dir}/ContextEGL.cpp")
set(_ai_chat_dawn_physical "${_ai_chat_dawn_opengl_dir}/PhysicalDeviceGL.cpp")
foreach(_file IN ITEMS "${_ai_chat_dawn_utils}" "${_ai_chat_dawn_context}" "${_ai_chat_dawn_physical}")
    if (NOT EXISTS "${_file}")
        message(FATAL_ERROR "AI Chat Dawn EGL diagnostics: expected source is missing: ${_file}")
    endif()
endforeach()

file(READ "${_ai_chat_dawn_utils}" _utils_source)
if (NOT _utils_source MATCHES "AI_CHAT_DAWN_EGL_ERROR_V2")
    set(_utils_include "#include \"src/dawn/native/opengl/UtilsEGL.h\"")
    string(FIND "${_utils_source}" "${_utils_include}" _utils_include_pos)
    if (_utils_include_pos EQUAL -1)
        message(FATAL_ERROR "AI Chat Dawn EGL diagnostics: UtilsEGL include anchor missing")
    endif()
    string(REPLACE "${_utils_include}" "${_utils_include}\n#include <cstdarg>\n#include <cstdio>\n#include <sys/syscall.h>\n#include <unistd.h>\nextern \"C\" void ai_chat_dawn_egl_trace(const char *message);\nstatic void AIChatDawnEglLog(const char *format, ...) {\n    char message[768];\n    va_list args;\n    va_start(args, format);\n    std::vsnprintf(message, sizeof(message), format, args);\n    va_end(args);\n    ai_chat_dawn_egl_trace(message);\n}\n#define __android_log_print(priority, tag, ...) AIChatDawnEglLog(__VA_ARGS__)\n#include <sys/syscall.h>\n#include <unistd.h>" _utils_source "${_utils_source}")
    set(_error_anchor "    EGLint error = egl.GetError();")
    string(FIND "${_utils_source}" "${_error_anchor}" _error_pos)
    if (_error_pos EQUAL -1)
        message(FATAL_ERROR "AI Chat Dawn EGL diagnostics: CheckEGL error anchor missing")
    endif()
    set(_error_instrumented [=[
    EGLint error = egl.GetError();
    __android_log_print(ANDROID_LOG_ERROR, "AIChatDawnEGL",
        "AI_CHAT_DAWN_EGL_ERROR tid=%ld operation=%s error=%s code=%d currentContext=%p currentDisplay=%p drawSurface=%p readSurface=%p",
        static_cast<long>(syscall(SYS_gettid)), context, EGLErrorAsString(error), error,
        egl.GetCurrentContext(), egl.GetCurrentDisplay(),
        egl.GetCurrentSurface(EGL_DRAW), egl.GetCurrentSurface(EGL_READ));
    // AI_CHAT_DAWN_EGL_ERROR_V2
]=])
    string(REPLACE "${_error_anchor}" "${_error_instrumented}" _utils_source "${_utils_source}")
    file(WRITE "${_ai_chat_dawn_utils}" "${_utils_source}")
endif()

file(READ "${_ai_chat_dawn_context}" _context_source)
if (NOT _context_source MATCHES "AI_CHAT_DAWN_EGL_CONTEXT_TRACE_V3")
    set(_context_include "#include \"src/dawn/native/opengl/ContextEGL.h\"")
    string(FIND "${_context_source}" "${_context_include}" _context_include_pos)
    if (_context_include_pos EQUAL -1)
        message(FATAL_ERROR "AI Chat Dawn EGL diagnostics: ContextEGL include anchor missing")
    endif()
    string(REPLACE "${_context_include}" "${_context_include}\n#include <cstdarg>\n#include <cstdio>\n#include <sys/syscall.h>\n#include <unistd.h>\nextern \"C\" void ai_chat_dawn_egl_trace(const char *message);\nstatic void AIChatDawnEglLog(const char *format, ...) {\n    char message[768];\n    va_list args;\n    va_start(args, format);\n    std::vsnprintf(message, sizeof(message), format, args);\n    va_end(args);\n    ai_chat_dawn_egl_trace(message);\n}\n#define __android_log_print(priority, tag, ...) AIChatDawnEglLog(__VA_ARGS__)\n#include <sys/syscall.h>\n#include <unistd.h>" _context_source "${_context_source}")

    set(_bind_anchor "EGLBoolean success = display->egl->MakeCurrent(display->GetDisplay(), state.drawSurface,")
    string(FIND "${_context_source}" "${_bind_anchor}" _bind_pos)
    if (_bind_pos EQUAL -1)
        message(FATAL_ERROR "AI Chat Dawn EGL diagnostics: MakeContextCurrent bind anchor missing")
    endif()
    set(_bind_instrumented [=[
        __android_log_print(ANDROID_LOG_WARN, "AIChatDawnEGL",
            "AI_CHAT_DAWN_EGL_BIND_BEGIN tid=%ld display=%p requestedContext=%p drawSurface=%p readSurface=%p priorContext=%p priorDraw=%p priorRead=%p",
            static_cast<long>(syscall(SYS_gettid)), display->GetDisplay(), state.context,
            state.drawSurface, state.readSurface, display->egl->GetCurrentContext(),
            display->egl->GetCurrentSurface(EGL_DRAW), display->egl->GetCurrentSurface(EGL_READ));
        EGLBoolean success = display->egl->MakeCurrent(display->GetDisplay(), state.drawSurface,
]=])
    string(REPLACE "${_bind_anchor}" "${_bind_instrumented}" _context_source "${_context_source}")

    set(_bind_end_anchor "state.readSurface, state.context);")
    string(FIND "${_context_source}" "${_bind_end_anchor}" _bind_end_pos)
    if (_bind_end_pos EQUAL -1)
        message(FATAL_ERROR "AI Chat Dawn EGL diagnostics: MakeContextCurrent bind end anchor missing")
    endif()
    set(_bind_end_instrumented [=[
state.readSurface, state.context);
        // eglGetError must be read immediately after a failed eglMakeCurrent;
        // later EGL calls may consume or replace the thread-local error.
        EGLint bindError = EGL_SUCCESS;
        if (success != EGL_TRUE) {
            bindError = display->egl->GetError();
        }
        __android_log_print(ANDROID_LOG_WARN, "AIChatDawnEGL",
            "AI_CHAT_DAWN_EGL_BIND_RESULT_V2 tid=%ld requestedContext=%p success=%d eglError=%d currentAfter=%p",
            static_cast<long>(syscall(SYS_gettid)), state.context,
            success == EGL_TRUE ? 1 : 0, bindError, display->egl->GetCurrentContext());
]=])
    string(REPLACE "${_bind_end_anchor}" "${_bind_end_instrumented}" _context_source "${_context_source}")

    set(_scope_lock_anchor "    mLock = std::unique_lock<std::mutex>(mContext->mExclusiveMakeCurrentMutex);")
    string(FIND "${_context_source}" "${_scope_lock_anchor}" _scope_lock_pos)
    if (_scope_lock_pos EQUAL -1)
        message(FATAL_ERROR "AI Chat Dawn EGL diagnostics: ScopedMakeCurrent lock anchor missing")
    endif()
    set(_scope_lock_instrumented [=[
    mLock = std::unique_lock<std::mutex>(mContext->mExclusiveMakeCurrentMutex);
    __android_log_print(ANDROID_LOG_WARN, "AIChatDawnEGL",
        "AI_CHAT_DAWN_EGL_SCOPE_LOCK tid=%ld eglContext=%p bindContextOnlyDuringUse=%d priorContext=%p",
        static_cast<long>(syscall(SYS_gettid)), mContext->mState.context,
        mContext->mBindContextOnlyDuringUse ? 1 : 0,
        mContext->mDisplay->egl->GetCurrentContext());
]=])
    string(REPLACE "${_scope_lock_anchor}" "${_scope_lock_instrumented}" _context_source "${_context_source}")

    set(_deprecated_anchor "void ContextEGL::DeprecatedMakeCurrent() {")
    string(FIND "${_context_source}" "${_deprecated_anchor}" _deprecated_pos)
    if (_deprecated_pos EQUAL -1)
        message(FATAL_ERROR "AI Chat Dawn EGL diagnostics: DeprecatedMakeCurrent anchor missing")
    endif()
    string(REPLACE "${_deprecated_anchor}" "${_deprecated_anchor}\n    __android_log_print(ANDROID_LOG_WARN, \"AIChatDawnEGL\", \"AI_CHAT_DAWN_EGL_DEPRECATED_MAKE_CURRENT tid=%ld contextObject=%p eglContext=%p\", static_cast<long>(syscall(SYS_gettid)), static_cast<void*>(this), mState.context);" _context_source "${_context_source}")

    set(_create_anchor "    DAWN_TRY(CheckEGL(egl, mState.context != EGL_NO_CONTEXT, \"eglCreateContext\"));")
    string(FIND "${_context_source}" "${_create_anchor}" _create_pos)
    if (_create_pos EQUAL -1)
        message(FATAL_ERROR "AI Chat Dawn EGL diagnostics: EGL context creation anchor missing")
    endif()
    string(REPLACE "${_create_anchor}" "    __android_log_print(ANDROID_LOG_WARN, \"AIChatDawnEGL\", \"AI_CHAT_DAWN_EGL_CONTEXT_CREATED tid=%ld context=%p display=%p\", static_cast<long>(syscall(SYS_gettid)), mState.context, mDisplay->GetDisplay());\n${_create_anchor}" _context_source "${_context_source}")

    set(_destroy_anchor "        mDisplay->egl->DestroyContext(mDisplay->GetDisplay(), mState.context);")
    string(FIND "${_context_source}" "${_destroy_anchor}" _destroy_pos)
    if (_destroy_pos EQUAL -1)
        message(FATAL_ERROR "AI Chat Dawn EGL diagnostics: EGL context destruction anchor missing")
    endif()
    string(REPLACE "${_destroy_anchor}" "        __android_log_print(ANDROID_LOG_WARN, \"AIChatDawnEGL\", \"AI_CHAT_DAWN_EGL_CONTEXT_DESTROY tid=%ld context=%p display=%p\", static_cast<long>(syscall(SYS_gettid)), mState.context, mDisplay->GetDisplay());\n${_destroy_anchor}" _context_source "${_context_source}")

    string(APPEND _context_source "\n// AI_CHAT_DAWN_EGL_CONTEXT_TRACE_V3\n")
    file(WRITE "${_ai_chat_dawn_context}" "${_context_source}")
endif()

file(READ "${_ai_chat_dawn_physical}" _physical_source)
# The temporary PhysicalDevice context is scoped by construction, but the
# actual Device context is controlled by a device-stage Dawn toggle. Verify both
# source paths: a comment on the temporary context alone is not sufficient.
if (NOT _physical_source MATCHES "bindContextOnlyDuringUse\\*/ true")
    message(FATAL_ERROR "AI Chat Dawn EGL diagnostics: temporary PhysicalDevice context must be scoped")
endif()
string(FIND "${_physical_source}" "bindContextOnlyDuringUse = deviceToggles.IsEnabled(Toggle::GLAllowContextOnMultiThreads)" _device_context_toggle_pos)
if (_device_context_toggle_pos EQUAL -1)
    message(FATAL_ERROR "AI Chat Dawn EGL diagnostics: actual Device context must honor GLAllowContextOnMultiThreads")
endif()

foreach(_pair IN ITEMS
        "${_ai_chat_dawn_utils}|AI_CHAT_DAWN_EGL_ERROR_V2"
        "${_ai_chat_dawn_context}|AI_CHAT_DAWN_EGL_CONTEXT_TRACE_V2"
        )
    string(REPLACE "|" ";" _parts "${_pair}")
    list(GET _parts 0 _path)
    list(GET _parts 1 _marker)
    file(READ "${_path}" _verify)
    string(FIND "${_verify}" "${_marker}" _marker_pos)
    if (_marker_pos EQUAL -1)
        message(FATAL_ERROR "AI Chat Dawn EGL patch verification failed for ${_path}")
    endif()
endforeach()
message(STATUS "AI Chat: Dawn EGL thread tracing and scoped Android context policy verified")
