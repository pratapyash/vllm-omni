# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Text Thinker -> Qwen3-Omni Talker pipeline topologies (frozen).

Stage 0: a Thinker from another family -- audio in, text out
Stage 1: the Qwen3-Omni Talker -- the reply's text embeddings -> RVQ codec codes
Stage 2: the Qwen3-Omni Code2Wav -- RVQ codes -> audio waveform

One pipeline per Thinker family; they differ only in stage 0. Stages 1 and 2
are Qwen3-Omni's own stage definitions, so their MRv2 capabilities and the
Talker's preemption policy follow upstream. The stage-0 async-chunk
processor (stage_input_processors/text_thinker_talker.py) re-tokenizes the
reply with the Qwen BPE and sends rows of the Qwen3-Omni Thinker's embedding
table, so the Talker speaks the reply only (no user turn).

Deploy contract (see the bundled text_thinker_talker_*.yaml):
  * async_chunk: true. Stage 0 has no full-payload builder.
  * stages 1 and 2 set model to a Qwen3-Omni checkpoint, and the stage-0
    connector extra sets talker_model to the same checkpoint (the handoff
    reads its tokenizer, config and Thinker embedding table).
  * stages 1 and 2 set hf_overrides.async_chunk_prewarm_prompt_len: 9, the
    Talker prompt the handoff produces (3 header rows, 4 tts_pad, tts_bos,
    the first reply token).
"""

from dataclasses import replace

from vllm_omni.config.stage_config import (
    PipelineConfig,
    StageExecutionType,
    StagePipelineConfig,
)
from vllm_omni.model_executor.models.qwen2_5_omni.pipeline import QWEN2_5_OMNI_PIPELINE
from vllm_omni.model_executor.models.qwen3_omni.pipeline import QWEN3_OMNI_PIPELINE
from vllm_omni.model_executor.models.qwen3_tts.pipeline import QWEN3_TTS_PIPELINE

_PROC = "vllm_omni.model_executor.stage_input_processors.text_thinker_talker"
_QWEN3_OMNI_ARCH = "Qwen3OmniMoeForConditionalGeneration"

# The Qwen3-Omni Talker and Code2Wav, with their own MRv2 flags. Stage 1
# drops the sync token-only input builder: it reads Qwen3-Omni Thinker ids,
# which this stage 0 does not produce.
_TALKER_STAGE = replace(
    QWEN3_OMNI_PIPELINE.get_stage(1),
    model_arch=_QWEN3_OMNI_ARCH,
    sync_process_input_func=None,
)
_CODE2WAV_STAGE = replace(QWEN3_OMNI_PIPELINE.get_stage(2), model_arch=_QWEN3_OMNI_ARCH)


def _text_thinker_stage(model_arch: str, processor: str, *, multimodal: bool = True) -> StagePipelineConfig:
    """Stage 0 for a plain vLLM model class with text output. multimodal is
    False for a Thinker that reads text only (no audio in its prompt)."""
    return StagePipelineConfig(
        stage_id=0,
        model_stage="text_thinker",
        execution_type=StageExecutionType.LLM_AR,
        input_sources=(),
        final_output=True,
        final_output_type="text",
        owns_tokenizer=True,
        requires_multimodal_data=multimodal,
        engine_output_type="text",
        model_arch=model_arch,
        supports_native_mrv2_data_plane=True,
        sampling_constraints={"detokenize": True},
        async_chunk_process_next_stage_input_func=f"{_PROC}.{processor}",
    )


def _pipeline(family: str, model_arch: str, thinker: StagePipelineConfig) -> PipelineConfig:
    return PipelineConfig(
        model_type=f"text_thinker_talker_{family}",
        model_arch=model_arch,
        default_deploy_config_name=f"text_thinker_talker_{family}.yaml",
        stages=(thinker, _TALKER_STAGE, _CODE2WAV_STAGE),
    )


# Qwen2.5-Omni's own Thinker stage. The class selects its Thinker by
# model_stage "thinker"; the latent output it publishes is not read.
TEXT_THINKER_TALKER_QWEN2_5_OMNI_PIPELINE = _pipeline(
    "qwen2_5_omni",
    QWEN2_5_OMNI_PIPELINE.model_arch,
    replace(
        QWEN2_5_OMNI_PIPELINE.get_stage(0),
        model_arch=QWEN2_5_OMNI_PIPELINE.model_arch,
        custom_process_next_stage_input_func=None,
        async_chunk_process_next_stage_input_func=f"{_PROC}.qwen2_5_omni_thinker2talker_async_chunk",
    ),
)

TEXT_THINKER_TALKER_VOXTRAL_PIPELINE = _pipeline(
    "voxtral",
    "VoxtralForConditionalGeneration",
    _text_thinker_stage("VoxtralForConditionalGeneration", "voxtral_thinker2talker_async_chunk"),
)

TEXT_THINKER_TALKER_GEMMA4_PIPELINE = _pipeline(
    "gemma4",
    "Gemma4ForConditionalGeneration",
    _text_thinker_stage("Gemma4ForConditionalGeneration", "gemma4_thinker2talker_async_chunk"),
)

# Qwen3.5 (e.g. Qwen/Qwen3.5-9B) as a text-only Thinker: the turn arrives as a
# transcript, so stage 0 takes no audio. The checkpoint's class is the
# multimodal wrapper; the deploy yaml sets every limit_mm_per_prompt to 0.
TEXT_THINKER_TALKER_QWEN3_5_PIPELINE = _pipeline(
    "qwen3_5",
    "Qwen3_5ForConditionalGeneration",
    _text_thinker_stage("Qwen3_5ForConditionalGeneration", "qwen3_5_thinker2talker_async_chunk", multimodal=False),
)


# ----- Qwen3.5 -> Qwen3-TTS ----------------------------------------------------
#
# Stage 1 is the Qwen3-TTS talker (CustomVoice) and stage 2 its Code2Wav. The
# stage-0 processor sends the Qwen3-TTS talker the reply's text ids as they
# arrive (input_stream); the talker embeds them itself, so no table is read
# in stage 0. Stage 1 is named "talker" so a voice adapter keyed talker.*
# routes to it (vllm_omni.lora.stage_routing).
#
# Deploy contract (see the bundled text_thinker_qwen3_tts_qwen3_5.yaml):
#   * async_chunk: true; stages 1 and 2 set model to a Qwen3-TTS CustomVoice
#     checkpoint and the stage-0 connector extra sets talker_model to it.
#   * stage 1 sets hf_overrides.async_chunk_prewarm_prompt_len to the talker
#     prompt with a language and no instruct (10 rows); a request with an
#     instruct gets a placeholder sized from its own prompt.
#   * a reply with nothing to speak samples only the codec EOS until it stops
#     (min_tokens steps), so no frame is decoded.
# The Qwen3-TTS pipeline names its talker class at the pipeline level, so
# the stage carries it here (this pipeline's default is the stage-0 class).
_QWEN3_TTS_TALKER_STAGE = replace(
    QWEN3_TTS_PIPELINE.get_stage(0),
    model_arch=QWEN3_TTS_PIPELINE.model_arch,
    stage_id=1,
    model_stage="talker",
    input_sources=(0,),
    owns_tokenizer=False,
    prompt_transform_func=None,
)
_QWEN3_TTS_CODE2WAV_STAGE = replace(QWEN3_TTS_PIPELINE.get_stage(1), stage_id=2, input_sources=(1,))

TEXT_THINKER_QWEN3_TTS_QWEN3_5_PIPELINE = PipelineConfig(
    model_type="text_thinker_qwen3_tts_qwen3_5",
    model_arch="Qwen3_5ForConditionalGeneration",
    default_deploy_config_name="text_thinker_qwen3_tts_qwen3_5.yaml",
    stages=(
        _text_thinker_stage(
            "Qwen3_5ForConditionalGeneration", "qwen3_5_thinker2qwen3_tts_async_chunk", multimodal=False
        ),
        _QWEN3_TTS_TALKER_STAGE,
        _QWEN3_TTS_CODE2WAV_STAGE,
    ),
)
