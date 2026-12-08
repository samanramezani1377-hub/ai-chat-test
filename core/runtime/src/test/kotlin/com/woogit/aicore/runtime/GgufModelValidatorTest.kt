package com.woogit.aicore.runtime

import com.woogit.aicore.domain.ModelError
import com.woogit.aicore.domain.ModelFormat
import com.woogit.aicore.domain.ModelInspection
import com.woogit.aicore.domain.ModelMetadata
import com.woogit.aicore.domain.ModelResult
import com.woogit.aicore.domain.Quantization
import com.woogit.aicore.domain.ValidationStatus
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertIs

class GgufModelValidatorTest {
    @Test
    fun `accepts LFM3 QAD Q4_0 GGUF`() = kotlinx.coroutines.runBlocking {
        val inspection = ModelInspection(
            format = ModelFormat.GGUF,
            version = 3,
            metadata = ModelMetadata(
                architecture = "lfm3",
                name = "LFM3-1.7B-QAD-Q4_0"
            ),
            quantization = Quantization.Q4_0,
            sizeBytes = 1_049_615_680L,
            tensorCount = 1
        )

        val result = GgufModelValidator().validate(inspection)

        assertEquals(ValidationStatus.VALID, assertIs<ModelResult.Success<ValidationStatus>>(result).value)
    }

    @Test
    fun `does not accept unrelated unsupported quantization for LFM3`() = kotlinx.coroutines.runBlocking {
        val inspection = ModelInspection(
            format = ModelFormat.GGUF,
            version = 3,
            metadata = ModelMetadata(architecture = "lfm3", name = "LFM3-test"),
            quantization = Quantization.Q4_1,
            sizeBytes = 1_000_000L,
            tensorCount = 1
        )

        val result = GgufModelValidator().validate(inspection)

        assertIs<ModelResult.Failure>(result).also {
            assertIs<ModelError.UnsupportedQuantization>(it.error)
        }
    }
}
