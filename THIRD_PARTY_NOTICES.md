# Third-party notices

Original Async MoE code is covered by the [MIT license](LICENSE).
Existing notices and applicable terms for derived files remain in effect.

## DeepEP and DeepJIT

The native transport contains modified host and device code derived from
[DeepEP](https://github.com/deepseek-ai/DeepEP/tree/091d508330867de3e77c00c2c1afda14bb6e1219).
Changes include independent source signals, row mappings, lane storage, grouped
returns and Python bindings. The build uses its corresponding
[DeepJIT](https://github.com/deepseek-ai/DeepJIT/tree/18fe520b0473fc45d32d2f0e86923da707de19ab)
submodule. Both upstream trees are obtained separately by the preparation tool.

- DeepEP, Copyright (c) 2025 DeepSeek. [MIT license](licenses/DeepEP.txt).
- DeepJIT, Copyright (c) 2026 DeepSeek. [MIT license](licenses/DeepJIT.txt).

## SGLang and vLLM

The SGLang hooks, adapted activation code and compatibility headers under
`integrations/sglang` include modifications to SGLang. Copyright 2023–2026
SGLang Team. The pinned target is
[SGLang v0.5.23](https://github.com/sgl-project/sglang/tree/297e54fd105e974cdf401e5b4d20253a22c16f90).
The adapter changes the eager prefill path, dispatch and return handling,
expert loading and optional attention metadata. The upstream fused MoE
layer also credits the contributors to the vLLM project. That attribution
is retained when applying the hooks. The relevant license is
[Apache License 2.0](licenses/Apache-2.0.txt).

## DeepGEMM

The integrated path calls DeepGEMM through SGLang. The FP8 activation code
references its scaling conventions. Copyright (c) 2025 DeepSeek.
[MIT license](licenses/DeepGEMM.txt).

## Runtime inputs

The distribution contains no model checkpoint, tokenizer, CUDA toolkit,
NCCL library, serving image, or workload trace. Users supply compatible
dependencies and model files separately.
