# Vendored SGLang skills

These repository-scoped skills are vendored from the official
[`sgl-project/sglang`](https://github.com/sgl-project/sglang) repository so
Async_MoE development follows the same runtime, testing, CI, and profiling
conventions as upstream.

## Provenance

- Repository: `https://github.com/sgl-project/sglang.git`
- Upstream ref: `5c03069d4bce87c97b257ad05f9d497729a47c4f`
- Upstream path: `.claude/skills/`
- Imported: 2026-08-22 UTC
- Import method: Codex `skill-installer`, with the upstream ref pinned

The 24 upstream files covered by `UPSTREAM.sha256` are unmodified. This
README and the checksum manifest are Async_MoE metadata and are not upstream
files.

## Included skills

| Skill | Purpose |
|---|---|
| `sglang-runtime-context` | Runtime configuration, process-global state, resources, and per-forward state |
| `env-var-conventions` | Definition and lifecycle of SGLang-owned environment variables |
| `write-sglang-test` | Unit, integration, GPU, and CI test authoring |
| `ci-workflow-guide` | CI stages, registration, gating, and failure diagnosis; required by `write-sglang-test` |
| `debug-distributed-hang` | TP/PP/DP/EP divergence and collective-hang diagnosis |
| `generate-profile` | End-to-end SGLang profile capture workflow |
| `llm-torch-profiler-analysis` | Torch trace analysis, kernel triage, fusion, and overlap opportunities |

Codex discovers these directories automatically when launched anywhere under
the repository. Skill additions may require a new Codex turn or restart before
they appear in the available-skill catalog.

## Async_MoE safety and compatibility boundary

- These skills describe the pinned upstream skill revision, while the
  current component checkout is locked by
  the parent Git submodule pointers. Confirm every referenced source
  path and API against the implementation checkout before changing runtime
  code.
- Run source-oriented skills from the root of an SGLang source checkout; the
  current source checkout is `third_party/sglang/`.
- Never use the broad `pkill -9` examples in `generate-profile` on the shared
  host. Track and terminate only the exact PID or container started by the
  current experiment.
- The profiler host scripts contain upstream-specific paths and container
  names such as `/data/bbuf` and `sglang_bbuf`. Treat them as references until
  an Async_MoE wrapper supplies explicit paths, container identity, GPU
  ownership checks, and an isolated result directory.
- `py-spy`, CUDA coredumps, privileged container flags, package installation,
  and GPU/process termination still require the normal authorization and
  safety checks. A skill never grants additional authority.

## Integrity check

From the repository root:

```bash
cd .agents/skills
sha256sum -c UPSTREAM.sha256
```

For an update, install the desired pinned upstream revision into a temporary
directory, review the complete diff, replace only the selected skill trees,
and regenerate `UPSTREAM.sha256`. Do not track a moving `main` without recording
the resolved commit.
