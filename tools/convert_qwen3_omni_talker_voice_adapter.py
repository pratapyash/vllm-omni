# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Convert a trained Qwen3-Omni Talker voice (adapter/adapters.pt) to a PEFT adapter."""

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="voice checkpoint folder, or its adapters.pt")
    parser.add_argument("destination", type=Path, help="folder for adapter_config.json and adapter_model.safetensors")
    arguments = parser.parse_args()

    from vllm_omni.model_executor.models.qwen3_omni.talker_voice_adapter import convert_talker_voice_adapter

    print(convert_talker_voice_adapter(arguments.source, arguments.destination))


if __name__ == "__main__":
    main()
