package com.woogit.aicore.runtime.android

import com.woogit.aicore.domain.ChatMessage
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class Lfm3PromptFormatterTest {
    @Test
    fun formatsBosSystemConversationAndThinkingGenerationPrefix() {
        val messages = listOf(
            ChatMessage(ChatMessage.Role.SYSTEM, "You are helpful."),
            ChatMessage(ChatMessage.Role.USER, "سلام"),
            ChatMessage(ChatMessage.Role.ASSISTANT, "سلام!"),
            ChatMessage(ChatMessage.Role.USER, "حالت چطوره؟"),
        )

        assertEquals(
            "<|startoftext|><|im_start|>system\nYou are helpful.<|im_end|>\n" +
                "<|im_start|>user\nسلام<|im_end|>\n" +
                "<|im_start|>assistant\n<think></think>سلام!<|im_end|>\n" +
                "<|im_start|>user\nحالت چطوره؟<|im_end|>\n" +
                "<|im_start|>assistant\n<think>",
            Lfm3PromptFormatter.format(messages),
        )
    }

    @Test
    fun noThinkingModeClosesThinkingBlockForGeneration() {
        val prompt = Lfm3PromptFormatter.format(
            listOf(ChatMessage(ChatMessage.Role.USER, "سلام")),
            enableThinking = false,
        )

        assertTrue(prompt.endsWith("<|im_start|>assistant\n<think></think>"))
    }

    @Test
    fun noThinkingModeRemovesHistoricalReasoning() {
        val prompt = Lfm3PromptFormatter.format(
            listOf(
                ChatMessage(ChatMessage.Role.USER, "سوال قبلی"),
                ChatMessage(ChatMessage.Role.ASSISTANT, "<think>private reasoning</think>پاسخ"),
                ChatMessage(ChatMessage.Role.USER, "سوال جدید"),
            ),
            enableThinking = false,
        )

        assertFalse(prompt.contains("private reasoning"))
        assertTrue(prompt.contains("<think></think>پاسخ"))
    }

    @Test
    fun formatsToolResponsesWithOfficialWrapper() {
        val prompt = Lfm3PromptFormatter.format(
            listOf(ChatMessage(ChatMessage.Role.TOOL, "tool-result")),
        )

        assertTrue(prompt.contains("<|im_start|>tool\n<tool_response>\ntool-result\n</tool_response><|im_end|>"))
    }

    @Test
    fun systemPrefixContainsBosAndOnlyTheGlobalSystemMessage() {
        val messages = listOf(
            ChatMessage(ChatMessage.Role.SYSTEM, "Global instructions"),
            ChatMessage(ChatMessage.Role.SYSTEM, "Session-specific summary"),
            ChatMessage(ChatMessage.Role.USER, "Hello"),
        )
        val prefix = Lfm3PromptFormatter.formatSystemPrefix(messages)

        assertEquals(
            "<|startoftext|><|im_start|>system\nGlobal instructions<|im_end|>\n",
            prefix,
        )
        assertFalse(prefix.contains("Session-specific"))
        assertTrue(Lfm3PromptFormatter.format(messages).startsWith(prefix))
    }
}
