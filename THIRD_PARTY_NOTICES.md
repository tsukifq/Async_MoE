# Third-party notices

## SGLang developer skills

The upstream files listed in `.agents/skills/UPSTREAM.sha256` are copied from
the SGLang project at commit
`5c03069d4bce87c97b257ad05f9d497729a47c4f`.

SGLang is Copyright 2023-2026 SGLang Team and is distributed under the Apache
License 2.0. The upstream license for the pinned revision is available at
<https://github.com/sgl-project/sglang/blob/5c03069d4bce87c97b257ad05f9d497729a47c4f/LICENSE>.

The Async_MoE project license does not replace the license or notices attached
to these vendored upstream files.

## SGLang KV-event router code

The Rust gateway implementation retained in `third_party/sglang/` ports the KV-event wire, discovery,
subscriber, hash-tree, and test code from SGLang's official experimental Rust
router into the current `sgl-model-gateway`, then adds Async_MoE DP-rank policy
integration. The source and target are both based on SGLang commit
`fdebc938f7f4d16fe6b9f55dcd9a767cf0899ea1`.

The ported files retain their SPDX Apache-2.0 notices. SGLang is Copyright
2023-2026 SGLang Team and distributed under the Apache License 2.0.

## Preble algorithm reference

The `preble_e2_prefill` policy is an independent Rust implementation of the
routing-only, prefill-only portion of Algorithm 2 in *Preble: Efficient
Distributed Prompt Scheduling for LLM Serving* (ICLR 2025). No source code
from the reference implementation was copied. The paper is available from
<https://proceedings.iclr.cc/paper_files/paper/2025/file/5bc342f48de8264779952fac378f96dc-Paper-Conference.pdf>
and its Apache-2.0 reference implementation is at
<https://github.com/WukLab/preble>.

## DualMap algorithm reference

The `dualmap` policy is an independent Rust implementation of the
routing-only entrance scheduler described in the DualMap paper. No source
code from the reference implementation was copied. The paper is available at
<https://arxiv.org/abs/2602.06502> and the Apache-2.0 reference implementation
is at <https://github.com/ASISys/DualMap>.
