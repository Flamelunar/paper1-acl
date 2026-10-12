# Validated BF16 acceleration

Remote artifacts: /app/hzj/liujianjian/ljj-1-paper/acceleration_validation
Experiment outputs remain in AAAI_single_step_priority_v11_20261007_eval169. Previously completed/excluded records are preserved; generation and evaluation resume from them.

Selected backend: qwen35_fla_decode_conv_native_prefill_v1.
- PyTorch 2.6.0+cu118 and Transformers 5.12.1 unchanged.
- flash-linear-attention/fla-core 0.3.2, causal-conv1d 1.5.2, einops 0.8.1 installed as an isolated overlay.
- causal-conv1d compiled locally for A100 SM80 and the server's glibc; upstream prebuilt wheel failed glibc validation and was not used.
- Qwen3.5 decode uses FLA; convolution uses compiled CUDA; prefill and normalization retain native Torch implementations to avoid prompt-length-dependent autotuning overhead.
- Packages and Triton compilation cache run from local /tmp storage. The durable wheel bundle and source/build records reside under the remote artifact directory. prepare_runtime.py validates hashes and restores packages if local files are removed.
- Both fixed Qwen3.5 model variants (qwen3_5 and qwen3_5_text) are supported. Qwen3-14B remains on its original HF path.
- All model weights, prompts, sampling settings, and BF16 precision are retained. Kernel arithmetic may change sampled outputs; the experiment's runtime_acceleration_amendment.json records the transition and each subsequent request contains kernel_backend and runtime_acceleration metadata.

Benchmark: four actual Persuader prompts, greedy and sampled decoding, same seeds and token limits, eight calls per backend on physical GPU1. Existing GRPO training continued, so these measurements include resource contention. Native baseline measured mean 3.607s and 3.830s in two runs; selected backend measured 3.284s with 8/8 schema-valid outputs. Measured latency reduction: 9.0–14.2%, limited to this sample and the Qwen3.5 model calls. This is not an estimate of whole-dialogue speedup.

Full FLA measured 3.007s after warmup, but incurred high variable-length prefill warmup/autotuning costs. The selected hybrid warmed in 3.394s and avoids this cost.

The original environment has not been upgraded. Existing GRPO-only training jobs and unrelated GPU4 workloads are untouched. The shared model service was restarted with the overlay; fixed-model request smoke checks passed for Persuader, Persuadee and Qwen3 judge. Generation/judging supervisors were resumed on GPUs0/1.

Restart the accelerated service only when port18389 is free: launch_accelerated_service.sh. The original implementation remains scripts/shared_fixed_service.py in the experiment project.

Evidence: baseline_benchmark.json, baseline_repeat_benchmark.json, accelerated_benchmark.json, hybrid_benchmark.json, stable_benchmark.json, benchmark_comparison.json, runtime_bundle_manifest.json, and experiment runtime_acceleration_amendment.json.
