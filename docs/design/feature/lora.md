# LoRA

vLLM-Omni has two LoRA paths, one per stage execution type:

- **LLM stages** (AR and generation) use vLLM's LoRA. Each stage owns its own
  `LoRAConfig`, and the stage's vLLM engine loads and applies adapters.
- **Diffusion stages** use the diffusion LoRA manager. Its options live on the
  diffusion config, and its usage is described in the
  [Diffusion LoRA guide](../../user_guide/diffusion/lora.md).

The two paths share the `LoRARequest` request type and the `max_cpu_loras`
option name, but no config object and no adapter cache. This page describes
how LoRA options reach each stage and which stage a request-level adapter is
applied to. User-facing configuration is in
[Stage configs](../../configuration/stage_configs.md#vllm-lora-on-llm-stages).

## Supported scope and boundaries

| | LLM stages (vLLM LoRA) | Diffusion stages (diffusion LoRA manager) |
| --- | --- | --- |
| Which models | The model class the stage loads must implement vLLM's `SupportsLoRA`; vLLM checks this when the stage engine starts. Examples: BAGEL stage 0 (`OmniBagelForConditionalGeneration`, run on GPU in [#8196](https://github.com/vllm-project/vllm-omni/pull/8196)), the HunyuanImage-3 AR stage, and the thinker and talker stages of the Qwen2.5-Omni, Qwen3-Omni and text-thinker-talker pipelines (`Qwen2_5OmniForConditionalGeneration` / `Qwen3OmniMoeForConditionalGeneration`; see [Qwen-Omni thinker and talker stages](#qwen-omni-thinker-and-talker-stages)). Code2wav stages do not. | Pipelines listed in the [Diffusion LoRA guide](../../user_guide/diffusion/lora.md) |
| Enabled by | `enable_lora` on that stage (stage-scoped key in multi-stage pipelines) | `lora_path` / `lora_backend` on the diffusion config |
| Adapters per request | One per LLM stage: `lora_request` reaches every stage its adapter has weights for, `stage_lora_requests` names a stage's adapter explicitly | One (PEFT backend); the distill backend fuses its weights once at initialization |
| Limits | vLLM's `LoRAConfig` options of that stage (`max_loras`, `max_lora_rank`, `max_cpu_loras`, target modules) | `max_cpu_loras` of the diffusion config |
| Runtime adapter management | `AsyncOmni.add_lora` / `remove_lora` / `list_loras` / `pin_lora`, sent to the stages that serve the adapter (or one named `stage_id`) | The same calls; the diffusion worker implements `add_lora`, `remove_lora`, `list_loras` and `pin_lora` |

## LLM stages: one `LoRAConfig` per stage

`OmniStageLoRAConfig` inherits `vllm.config.LoRAConfig` and is a field of the
structured stage config (`BaseVllmOmniStageConfig.lora_config`). It follows the
same reuse rules as the other inherited concern configs; see
[vLLM-Omni config](../module/vllm_omni_config.md#current-structured-stage-reuse-behavior).

- **Built only when enabled.** As with `VllmConfig.lora_config`, a stage
  carries `lora_config` only when its resolved options set `enable_lora`.
  Other LoRA options on a stage without `enable_lora` have no effect.
- **Validated at construction.** The upstream `LoRAConfig` validation runs when
  the stage config is built. `OmniStageLoRAConfig` adds one check,
  `max_cpu_loras >= max_loras` when `max_cpu_loras` is positive, and leaves
  platform-dependent checks to the engine process.
- **Projected back to engine args.** When the stage engine args are built,
  a stage with `lora_config` gets `enable_lora=True` plus the `LoRAConfig`
  fields that were set explicitly, through the generated projection map. The one name difference,
  `target_modules` to `lora_target_modules`, is in that map. A stage without
  `lora_config` gets the same engine args as before LoRA was typed.

### Where options may be set

vLLM LoRA is configured per LLM engine, so the scope of an option matters:

| Pipeline | Global option (`--enable-lora`, `Omni(enable_lora=True)`) | Stage-scoped option (deploy YAML stage entry, `--stage-overrides`, `stage_N_*`) |
| --- | --- | --- |
| Single stage | Applies to that stage | Applies to that stage |
| Multi-stage | Rejected, with an error that lists the LLM stage ids | Applies only to that stage |

Multi-stage pipelines reject global vLLM LoRA options because broadcasting them
would also enable LoRA on downstream LLM stages such as a talker or codec
stage, each of which takes its own adapter per request (next section) and its
own LoRA memory. The headless / stage-based CLI follows the same rule, since every
process resolves the whole pipeline.

`max_cpu_loras` is the one name both paths use. A global `max_cpu_loras` on a
pipeline that has a diffusion stage keeps its diffusion meaning: it sizes only
the diffusion LoRA cache and is not rejected. An LLM stage's value must then be
set with a stage-scoped key.

Diffusion stages do not accept `enable_lora` and select no vLLM LoRA fields.

## Request-level adapters

Each LLM stage is a vLLM engine with its own LoRA slots, and a request selects
adapters the way it does with vLLM: by `LoRARequest` (or, on the OpenAI
server, by the adapter's served model name). The adapter's weight names say
which stages it is for (`vllm_omni/lora/stage_routing.py`):

- `AsyncOmni.generate(..., lora_request=adapter)` reaches every stage the
  request runs whose `model_stage` names a top-level module of the adapter's
  weights: `thinker.*` weights the thinker stage (both stages of a
  prefill-decode split), `talker.*` weights the talker. An adapter trained on
  the full checkpoint therefore applies on each of its stages, and a talker
  voice adapter applies on the talker only, with the thinker serving the base
  model. Each stage loads only its own part (`lora_skip_prefixes`).
- An adapter with no stage-prefixed weights (a plain language-model adapter
  with `model.*` keys) reaches the entry stage, which is the single-engine
  behaviour, and every running stage of the same name (the decode stage of a
  prefill-decode split). So does one whose weights cannot be read where the
  request is submitted (a tensorizer adapter, a path only the stage hosts can
  see), with a warning once per adapter: name its stages with
  `stage_lora_requests`. A hub repo id is read from the local HF cache and
  never downloaded on the request path: until a stage has downloaded it, it
  routes like an unreadable adapter.
- An adapter for stages the request does not run (a talker adapter on a
  text-only request) is not attached anywhere.
- When some of the adapter's stages lack `enable_lora`, that part is not
  applied and a warning is logged; when all of them lack it, the request is
  rejected.

`AsyncOmni.generate(..., stage_lora_requests={1: voice_adapter})` names a
stage's adapter by stage id and overrides the routed one for that stage. This
combines separately trained adapters in one request, for example an RL adapter
on the thinker and a voice adapter on the talker. The engine rejects, before
stage 0 runs, an entry for a stage before the entry stage, a stage id that does
not exist, a stage without `enable_lora`, or a value that is not a
`LoRARequest`. The orchestrator attaches a stage's adapter to every request it
builds for that stage: a token handoff, a processed handoff, the prefill-decode
decode request and the async-chunk placeholder created at admission. A
downstream stage's adapter is therefore fixed for the life of the request.

The offline `Omni.generate(prompts, ..., lora_request=..., stage_lora_requests=...)`
takes the same arguments; `lora_request` is one adapter for every prompt or a
list with one per prompt, as with vLLM's `LLM.generate`.

`AsyncOmni.add_lora(adapter)` loads an adapter into the stages a request would
route it to; `remove_lora`, `list_loras` and `pin_lora` reach every LLM stage
with `enable_lora` (`pin_lora` the stages that have the adapter loaded). Each
takes an optional `stage_id` to address one stage. LLM stages without LoRA are
not called; diffusion stages keep receiving every call. The OpenAI server's
`--lora-modules` and `/v1/load_lora_adapter` go through these calls, so a
served adapter name reaches the stages its weights are for.

### Qwen-Omni thinker and talker stages

The thinker and talker stages wrap only their language model
(`get_mm_mapping`): modules the stage also calls outside its main forward
(the talker preprocess projections, the code predictor, first-frame decode,
the audio and vision towers) stay unwrapped, because vLLM sets one adapter
mapping per step for the main forward. Code2wav stages reject a LoRA config.

| Stage | Served | Not served |
| --- | --- | --- |
| Qwen3-Omni thinker | attention q/k/v/o, routed experts (fused 3-D PEFT `target_parameters`, or per-expert with the mixed format), router `mlp.gate`, `lm_head`, `embed_tokens` | audio and vision towers, vision merger |
| Qwen3-Omni talker (also the talker of the text-thinker-talker pipelines) | attention q/k/v/o, routed experts, router, shared expert gate/up/down, `shared_expert_gate` | `codec_embedding`, `codec_head`, `text_projection`, `hidden_projection`; `code_predictor.*` keys are skipped |
| Qwen2.5-Omni thinker | attention q/k/v/o, MLP gate/up/down | towers, connector |
| Qwen2.5-Omni talker | attention q/k/v/o, MLP gate/up/down | `thinker_to_talker_proj`, `embed_tokens`, the codec head |

Adapter keys are the checkpoint names under PEFT's `base_model.model.` prefix
(`thinker.model.layers.N.*`, `talker.model.layers.N.*`). An adapter trained on
the full checkpoint may carry several stages' keys: each stage skips the
others' (`lora_skip_prefixes`). Keys for the thinker's audio and vision
towers load and are not applied; `code_predictor.*` keys (which standard
all-linear targets also match) are skipped at load. An adapter that names a
not-served module of a stage's language model fails at load, and so does one
that names `talker.codec_head` or `talker.{text,hidden}_projection`: skipping
them would drop trained deltas without a word. A full-checkpoint adapter can
therefore go to both stages only when its `target_modules` leave those out
(a PEFT `all-linear` adapter does not).

A thinker `embed_tokens` adapter is not supported on requests that continue
to the talker: the talker receives the delta on prompt-token embeddings only
(MRv2) or on prompt and generated tokens but not tts BOS/EOS/PAD (V1), so
neither matches the merged checkpoint. Use `embed_tokens` adapters on
text-only requests. (On the main forward it applies as usual; the sampled-token
embeddings, the tts BOS/EOS/PAD embeddings and the speculative payload handed
on are base embeddings, because their rows are not the forward batch's token
rows.)

### Text-thinker-talker pipelines

In `text_thinker_talker_{qwen3_5,voxtral,gemma4}` stage 0 is a plain vLLM
model class (`Qwen3_5ForConditionalGeneration`, `VoxtralForConditionalGeneration`,
`Gemma4ForConditionalGeneration`) with `model_stage` `text_thinker`, and
stage 1 is the Qwen3-Omni talker above. `text_thinker_talker_qwen2_5_omni`
uses the Qwen2.5-Omni thinker stage (`model_stage` `thinker`). Each stage
takes its own LoRA options in the deploy YAML:

```yaml
stages:
  - stage_id: 0
    enable_lora: true
    max_lora_rank: 32
    max_loras: 2
  - stage_id: 1
    enable_lora: true
    max_lora_rank: 8   # a talker voice adapter is rank 4
    max_loras: 1
```

- Stage 0 serves what vLLM's class serves: an adapter on that checkpoint's
  names (`model.language_model.layers.N.*` for Qwen3.5, including the
  linear-attention `in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a` and
  `out_proj`) carries no stage prefix, so it reaches stage 0.
- A talker voice adapter (`talker.*` keys) reaches stage 1, as in the
  Qwen3-Omni pipeline.
- One request with both: `lora_request=thinker_adapter,
  stage_lora_requests={1: voice_adapter}` (or the voice adapter as
  `lora_request` and `{0: thinker_adapter}`).
- A Qwen3-Omni `thinker.*` adapter is rejected when the request is
  submitted (or by `add_lora`): the talker stage's checkpoint has a
  `thinker` module, no stage of this pipeline serves it, and stage 0's
  checkpoint has no such module, so the adapter would apply nothing. The
  check reads each stage's checkpoint names from its safetensors index
  (local directory or the local HF cache, never a download); when they cannot
  be read, the adapter goes to stage 0 as before.
- An adapter file that holds unprefixed weights beside `talker.*` weights
  applies only its talker part, with a warning: save the thinker part as its
  own adapter.

#### Trained talker voices

A trained Qwen3-Omni talker voice is an attention LoRA (rank 4 on q/k/v/o of
all 20 talker layers) plus one 1024-dim speaker row per voice in
`talker.model.codec_embedding`. The voice trainer saves the LoRA as
`adapter/adapters.pt`, a list of unnamed (A, B) pairs, layer-major in q, k, v,
o order; merged checkpoints hold `W + (lora_alpha / lora_rank) * B @ A`.
`tools/convert_qwen3_omni_talker_voice_adapter.py` (or
`vllm_omni.model_executor.models.qwen3_omni.talker_voice_adapter.convert_talker_voice_adapter`)
writes the pairs as a PEFT adapter keyed `talker.model.layers.N.self_attn.<proj>`.
Served per request, it leaves the base checkpoint's preset voices intact for
requests without it. The speaker rows are not a LoRA: each voice owns a free row
of the codec table (2304-3071), so the rows of every voice are written into the
checkpoint once, before the engine starts, and a request selects one by speaker
name.

#### Qwen3-TTS talker voices

In `text_thinker_qwen3_tts_qwen3_5`, stage 1 is the Qwen3-TTS talker
(`model_stage` `talker`). It serves LoRA on its backbone (vLLM's `Qwen3Model`:
attention `qkv_proj` / `o_proj`, MLP `gate_up_proj` / `down_proj`); the codec
embedding and head, the text embedding and projection, the speaker encoder and
the code predictor are plain modules or run outside the main forward, so they
are not served. `code_predictor.*` keys are skipped at load; an adapter that
names another of them fails at load.

A trained Qwen3-TTS CustomVoice voice is an attention LoRA plus one codec row per
voice in `talker.model.codec_embedding`, at a row no preset reads. The trainer's
`adapter.pt` (`meta` with rank and alpha, `names` relative to the talker, and
parallel `A` / `B` lists) converts with
`vllm_omni.model_executor.models.qwen3_tts.voice_adapter.convert_qwen3_tts_voice_adapter`
to a PEFT adapter keyed `talker.model.layers.N.self_attn.<proj>`. The rows and
their names in `talker_config.spk_id` are written into the checkpoint before the
engine starts; a request selects its voice by `speaker` and sends the adapter as
`stage_lora_requests={1: voice_adapter}`. Requests without it run the base
weights, so the checkpoint's stock voices are unchanged.

```yaml
stages:
  - stage_id: 1
    enable_lora: true
    max_lora_rank: 8   # vLLM's smallest rank above 1; serves the rank-4 voice
    max_loras: 1
```

`max_loras` counts the LoRAs of running requests that a stage has parked while
they wait for their next chunk (async_chunk), so a waiting request whose
adapter has no free slot waits for a later step.
vLLM's `Qwen3MoeMLP` calls its gate through an `expert_gate` alias of
`shared_expert_gate`, and vLLM's MoE runner (`mlp.experts`) computes router
logits through its own reference to `mlp.gate`, which vLLM 0.34's LoRA manager
leaves unwrapped once it has wrapped the experts. The Qwen3-Omni wrapper points
both at the wrapped layers when the LoRA manager attaches; without that, adapters
on `shared_expert_gate` and on the router load and never apply.

Fused 3-D expert adapters (PEFT `target_parameters`) serve on the default
expert wrapper. With `enable_mixed_moe_lora_format: true` on a stage, which
serves per-expert 2-D adapters, a 3-D adapter's `LoRARequest` must set
`is_3d_lora_weight=True`; vLLM 0.34 otherwise fails the stage engine on the
first request that uses it.

## Diffusion stages

Diffusion LoRA options are fields of `OmniDiffusionConfig`: `lora_path`,
`lora_scale`, `lora_backend` (`peft` or `distill`) and `max_cpu_loras`. The
PEFT backend caches adapters and activates one per request from the request's
`LoRARequest`; the distill backend fuses weights once at initialization. See
the [Diffusion LoRA guide](../../user_guide/diffusion/lora.md) for formats,
supported pipelines and checkpoint name mapping
([#8001](https://github.com/vllm-project/vllm-omni/issues/8001)).

## Not supported

- Per-stage adapters on duplex sessions (stage routing reaches the turn-based
  orchestrator only).
- Selecting several adapters per stage in an OpenAI request: `model` names one
  served adapter (which may span stages); combining separately trained
  adapters is an `AsyncOmni` / `Omni` call with `stage_lora_requests`.
- A LoRA on the Qwen3-Omni talker's `codec_head` or `codec_embedding` (plain
  modules the talker also calls outside its main forward).
- Changing a downstream stage's adapter during a request.
- Per-stage adapters after a yield stage: a request that re-enters the
  pipeline at a stage which then yields (`NextStageInputMessage`) starts a new
  request state without `stage_lora_requests`, so stages after the receiving
  stage serve base. No pipeline today has two LoRA stages after a yield stage.
- Enabling vLLM LoRA on several LLM stages of a multi-stage pipeline with a
  single global option.
- Sharing an adapter cache between an LLM stage and a diffusion stage.
- LoRA on an LLM stage whose model class does not implement `SupportsLoRA`.
- Applying a request's adapter to its CFG companion requests.
- Stacking several adapters in one diffusion request (proposed in
  [#9058](https://github.com/vllm-project/vllm-omni/pull/9058)).
