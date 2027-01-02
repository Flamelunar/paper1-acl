# allenai/Olmo-3-7B-Instruct / P3 / sft-grpo

Final LoRA adapter trained on the CToMPersu train split. Load this single adapter
on the unmodified [allenai/Olmo-3-7B-Instruct](https://huggingface.co/allenai/Olmo-3-7B-Instruct) backbone with PEFT.
For the GRPO stage do not stack the SFT adapter. No optimizer or dialogue records
are included. The base model is provided under Apache License 2.0 (see LICENSE).
These are separately trained adapter parameters. The published configuration
uses the upstream model ID instead of the training machine's directory.
The safetensors file is byte-identical to the final training output.

See release/q35/README.md and release/q35/run.json in the tagged repository
for the environment, companion weights, file checksums and reproduction commands.
