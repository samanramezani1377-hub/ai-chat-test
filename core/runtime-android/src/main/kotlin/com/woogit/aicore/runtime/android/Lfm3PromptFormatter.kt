package com.woogit.aicore.runtime.android

import com.woogit.aicore.domain.ChatMessage

/**
 * LFM3's official text chat template.
 *
 * LFM3 uses the LFM tokenizer BOS token and ChatML role markers. The assistant
 * generation prefix is an explicit thinking block, not the Qwen channel syntax.
 * Tool results are carried in the model's <tool_response> wrapper.
 */
internal object Lfm3PromptFormatter {
    private const val BOS = "<|startoftext|>"
    private const val IM_START = "<|im_start|>"
    private const val IM_END = "<|im_end|>"
    private const val THINK_START = "<think>"
    private const val THINK_END = "</think>"

    /**
     * Exact stable prefix used by format(): BOS plus only the first global system
     * message. Session-specific SYSTEM messages remain in the variable prompt suffix.
     */
    fun formatSystemPrefix(messages: List<ChatMessage>): String {
        val system = messages.firstOrNull()
            ?.takeIf { it.role == ChatMessage.Role.SYSTEM }
            ?: return ""
        if (system.content.isEmpty()) return BOS
        return buildString {
            append(BOS)
            append(IM_START).append("system\n")
            append(system.content)
            append(IM_END).append('\n')
        }
    }

    fun format(messages: List<ChatMessage>, enableThinking: Boolean = true): String {
        require(messages.isNotEmpty()) { "Conversation must contain at least one message" }

        return buildString {
            append(BOS)
            val firstIsSystem = messages.firstOrNull()?.role == ChatMessage.Role.SYSTEM
            val startIndex = if (firstIsSystem) 1 else 0

            if (firstIsSystem) {
                val system = messages.first()
                if (system.content.isNotEmpty()) {
                    append(IM_START).append("system\n")
                    append(system.content)
                    append(IM_END).append('\n')
                }
            }

            for (index in startIndex until messages.size) {
                val message = messages[index]
                when (message.role) {
                    ChatMessage.Role.SYSTEM -> {
                        append(IM_START).append("system\n")
                        append(message.content)
                        append(IM_END).append('\n')
                    }
                    ChatMessage.Role.USER -> {
                        append(IM_START).append("user\n")
                        append(message.content)
                        append(IM_END).append('\n')
                    }
                    ChatMessage.Role.TOOL -> {
                        append(IM_START).append("tool\n")
                        append("<tool_response>\n")
                        append(message.content)
                        append("\n</tool_response>")
                        append(IM_END).append('\n')
                    }
                    ChatMessage.Role.ASSISTANT -> {
                        append(IM_START).append("assistant\n")
                        appendAssistantMessage(message.content, enableThinking)
                        append(IM_END).append('\n')
                    }
                }
            }

            append(IM_START).append("assistant\n")
            if (enableThinking) {
                append(THINK_START)
            } else {
                append(THINK_START).append(THINK_END)
            }
        }
    }

    private fun StringBuilder.appendAssistantMessage(content: String, enableThinking: Boolean) {
        if (enableThinking) {
            if (content.contains(THINK_END)) {
                append(content)
            } else {
                // The official template emits an empty thinking block when no
                // reasoning field is supplied, then the assistant's visible content.
                append(THINK_START).append(THINK_END)
                append(content)
            }
            return
        }

        val finalContent = if (content.contains(THINK_END)) {
            content.substringAfterLast(THINK_END).trimStart()
        } else if (content.contains(THINK_START)) {
            content.substringBefore(THINK_START).trimEnd()
        } else {
            content
        }
        append(THINK_START).append(THINK_END)
        append(finalContent)
    }
}
