# Changelog

All notable FLAT-ATTENTION changes are recorded here. The project does not treat a merged milestone as a released semantic version: a release is created only after the release checklist and exact-head qualification gates are satisfied.

## Unreleased — 1.0 candidate

### Research split (breaking, crate version 0.2.0)

- Research modules left this crate for the `flat-lab` workspace
  (https://github.com/Memorithm/flat-lab): `api::boolean_*`, `api::bkv*`,
  `api::wgpu_boolean_router`, every `api::research_*` module except the
  `api::research_da_luc` contract re-export, the root `pvp*` modules, and the
  root nonlocal research exports (`NonlocalEvidence*`, `ResearchEvidence*`,
  `NONLOCAL_EVIDENCE_SCHEMA_VERSION`, `WgpuNonlocalHistoryReferenceCandidate`,
  `NonlocalWgpu*`). They keep their names under `flat_research::`.
- Their WGSL shaders, integration tests, examples, workflows, the 13 research
  and qualification-candidate crates and `docs/research/` moved with them.
- `api::v1`, oracles, qualified kernels, resident/paged KV, kernel IR and
  autotuning are unchanged. No routing default or performance claim changes.
- The semver workflow now infers the release type from the version bump
  instead of always checking for a patch release.

### Numerical robustness

- Scalar oracles (`forward_reference`, grouped, asymmetric/variable-length, RoPE,
  projection, biased, and both backward oracles) now reject finite inputs whose scaled
  FP32 score overflows with the new `FlatAttentionError::NonFiniteScore` variant.
  Previously they returned `Ok` with NaN O/LSE. Finite-score results are bit-unchanged.
- The DA-LUC research oracle's bf16 rounding no longer turns NaN into infinity or `-0.0`;
  it now delegates to the shared `Bf16` conversion.
- Code compiles warning-free under current stable Clippy as well as the pinned 1.89
  toolchain (`is_multiple_of`, `sort_by_key`, one dead assignment in a test).

### Precision coverage

- Added the host bf16 contract: `Bf16` storage type plus `forward_reference_bf16` and
  `forward_reference_grouped_bf16` (exact decode → FP32 oracle → RNE O, FP32 LSE).
  Host-only; no bf16 GPU executor or performance claim. See `docs/m8-precision.md`.
- Added the explicit packed-bf16 WGPU executor `WgpuBf16Attention`
  (`shaders/flat_fwd_bf16.wgsl`): exact shift decode, FP32 core identical to the M8
  Q4 kernel, RNE O, FP32 LSE, head dims 64/128, no capability requirement, no CPU
  fallback, not default-routed. Device parity against `forward_reference_bf16` is
  qualified on software Vulkan; no physical-GPU performance claim.

### Documentation and project clarity

- Corrected the README licensing section: the repository is source-available under PolyForm Noncommercial 1.0.0 (`LICENSE` / `LICENSE.md` / `LICENSING.md`), the same license as SciRust. The previous "No license grant is declared" wording was outdated and incorrect.
- Added README badges (CI, Rust 1.89, PolyForm Noncommercial) aligned with SciRust wording.
- Added README sections for **Project status**, **Repository layout**, and a **Quickstart (host-only)** path so newcomers can orient themselves without reading the full technical architecture first.
- Added `examples/hello_attention.rs`, a default-feature scalar-oracle smoke example that requires no GPU.
- Added `tests/host_oracle_smoke.rs` covering ExactReference bit-parity with `forward_reference`, finite causal/non-causal outputs, `api::v1` validation, and typed invalid-scale rejection.
- Added `examples/README.md` and `docs/EXAMPLES.md` so host-only examples are distinguished from GPU benches.
- Added `crates/README.md` and `docs/CRATES.md` so research/candidate crates are not mistaken for the reusable `api::v1` contract.
- Added `shaders/README.md` and `docs/SHADERS.md` mapping each handwritten WGSL file to its milestone and routing status (qualified / opt-in / research).
- Pointed CONTRIBUTING, the README layout table, and the docs index at the host-only smoke path, crate map, shader map, and corrected licensing files.

### Kernel compilation platform

- Added opt-in runtime routing of tuned results: `with_kernel_candidate` pins
  one qualified candidate into a dense Q4 context with strict semantics
  (typed lifecycle refusal before device contact, typed unavailability
  instead of silent substitution, no CPU fallback) and exposes the pinned
  identity via `selected_candidate_id`. Device-qualified on physical Thor.
- Added the correctness-gated autotuner core (M26): pluggable
  correctness/timing surfaces with a validated bounded benchmark protocol,
  per-candidate evidence records (measured vs typed rejections), a documented
  deterministic rank order (median, then p95, then stable candidate id), an
  explicit empty-outcome, and no silent fallbacks. A production transfer-
  inclusive WGPU harness (oracle parity gate plus forward-path timing,
  identical boundary across candidates) enables real-device sessions; the
  dense Q4 context now requests exactly the five bind groups its kernel
  contract requires so granted limits reflect true capability facts.
- Added deterministic bounded candidate generation (M25): the registered
  active dense-family realizations map `problem + capabilities + policy` to a
  stably ordered candidate list with configuration-derived identities,
  lifecycle eligibility (experimental opt-in only; rejected/retired
  realizations are structurally absent), capability prefiltering, and a hard
  per-call cap. Planning surface only: candidates carry static requirements,
  never measured performance, and nothing routes through them yet.
- Completed the M24 capability prefilter: configuration-static requirements
  are now checked against explicit device limits BEFORE pipeline creation in
  the dense Q4 context, with typed `CapabilityRejection` reasons. Optional
  vec4/double-buffer pipelines degrade to the qualified portable path with
  explicit telemetry reasons instead of opaque backend failures, and new
  availability accessors expose what survived the preflight. The device
  identity/capability/telemetry model moved to a host-side module so
  prefiltering and candidate planning run without a GPU runtime.
- Added deterministic WGSL emission from the FLAT Kernel IR for the dense Q4
  forward realizations (scalar, vec4, double-buffered, subgroup-assisted).
  Generated sources are byte-deterministic under an explicit codegen version,
  bounded by a hard generation budget, preserve the handwritten binding/uniform
  contract exactly, and are qualified by new Naga parse/validation gates plus
  device-level oracle and generated-vs-handwritten parity suites. Emission is
  compiler infrastructure only: no runtime routing changes and no performance
  claim; generated sources are not selected by any production path yet.
- Added the experimental `kernel_ir` module: a validated, host-only FLAT Kernel
  IR for the qualified dense Q4 forward family, separating the semantic
  attention problem from tuning configuration, rejecting configurations
  without an executable path (vec4 width on unsupported head dimensions,
  double buffering off the vec4 realization), computing checked static
  resource footprints and dispatch geometry, deriving capability requirements,
  and producing deterministic canonical records plus stable FNV-1a-64
  structural fingerprints under an explicit schema version. This is compiler
  infrastructure only: no runtime routing changes and no performance claim.
- Extracted the shared FNV-1a-64 fingerprint primitive so device/capability
  records and Kernel IR identities use one audited implementation.

### Engineering platform

- Converted the repository into a Cargo workspace rooted at the main package: one resolution and one authoritative lockfile now cover every `crates/*` member, and CI runs workspace-wide fmt/clippy/test gates by default.
- Deduplicated host-side WGPU plumbing into an internal primitives module (`checked_u32`, f32 byte sizing, native-endian encode/decode with typed readback failures, validation-scoped pipeline creation); every public error surface is preserved verbatim.
- All public error enums are now `#[non_exhaustive]` and wrapper errors implement `Error::source()`, exposing full cause chains.

### Decode contract

- Split RoPE rotation and causal visibility into independent position domains on the M15 resident and M16 paged decode passes (`q_rope_position` vs `q_causal_position`), matching the asymmetric oracle contract; the resident path gained the causal check its external sibling always performed.

### Quality gates

- Added libFuzzer harnesses for the shape/oracle arithmetic, paged KV state machine and api::v1 contract, with deterministic seeds, a weekly deep session and short per-PR sessions; plus a CodeQL workflow with security-extended queries.
- Added a same-device kernel regression gate to CI: opt-in generations must stay within ratio bounds of the qualified Q4 portable baseline measured back-to-back on one adapter (hardware independent by construction).
- Added a semver workflow running cargo-semver-checks against every library-touching PR.
- Documented every public struct field across the crate surface and annotated 48 pure getters with `#[must_use]`.

### Supply chain and governance

- Added a `supply-chain` CI workflow running `cargo-deny` (RustSec advisories, license allow-list, source policy) against every crate manifest on push, pull request, and a weekly schedule.
- Added `deny.toml`, Dependabot updates for Cargo dependencies and GitHub Actions, and a `SECURITY.md` private-vulnerability reporting policy.
- Pinned GitHub Actions by commit SHA in the main CI workflow and added explicit least-privilege token permissions and job timeouts.
- Committed `Cargo.lock` as the authoritative version-resolution record referenced by `THIRD_PARTY_LICENSES.md`; converted the repository into a Cargo workspace (`members = ["crates/*"]`) so one lockfile and one resolution cover every crate.
- Declared `required-features = ["wgpu"]` for GPU examples so default-feature builds and tests no longer fail on host-only machines.
- Removed the stale `.ci-trigger-m24` marker and ignored local assistant scratch directories.

### EPG (Elastic Positional Geometry) crate family

- Added `epg-core`: runtime-neutral EPG contract types with exhaustive validation.
- Added `flat-epg-reference`: deterministic CPU oracle fusing hybrid SO(2)/SO(4) rotations into online-softmax grouped attention.
- Added `flat-epg-wgpu`: correctness-first one-workgroup-per-query-row vec4 GPU qualification pipeline.
- Added `flat-epg-q4-candidate`: opt-in performance candidate reusing FLAT Q4 tiling with EPG fused into K/V staging, plus a hardware-sweep benchmark harness with software-adapter refusal.
- Added physical Jetson Thor qualification evidence and CI smoke protocol for the EPG Q4 candidate.

### Stable contract and integration

- Added the versioned backend-neutral `api::v1` attention contract for borrowed, owned, and resident use.
- Added caller-owned WGPU/WGSL execution surfaces for resident forward, decode, and training integration.
- Added SciRust integration boundaries for stable FLAT ownership and SciAgent resident prefill/decode qualification.

### Attention functionality

- Added dense MHA, native GQA, and MQA without physical K/V head expansion.
- Added causal and non-causal attention, asymmetric Q/KV lengths, variable-length batches, RoPE, ALiBi/additive-bias support, resident and paged KV cache paths, chunked prefill, and specialized decode.
- Added scalar forward/backward oracles and recomputation-based GPU backward with grouped GQA/MQA support.

### Numerical and execution policy

- Added explicit numerical modes, deterministic execution policy, mixed-precision input/output support where qualified, and fixed portable fallbacks.
- Added capability-based kernel selection, subgroup/vectorized/double-buffer candidates, passive runtime telemetry, and deterministic candidate/autotuning contracts.

### Validation and portability

- Added broad scalar, shader-validation, property/stress, hostile-host-input, resident-chain, and WGPU device parity suites.
- Added Linux/Vulkan, Windows/D3D12, and macOS/Metal qualification workflows while preserving one Rust-native WGPU/WGSL implementation.
- Added exact-head physical NVIDIA Jetson Thor Vulkan evidence for the M35 shader family. This is correctness evidence only and is not a performance claim.

### Benchmark and evidence discipline

- Added resident prefill/decode sweeps, cold/warm pipeline accounting, resident-versus-transfer timing, dispatch/allocation accounting, baseline comparisons, and reproducible benchmark manifests.
- Performance remains evidence-gated: no release note may claim a speedup, throughput, latency, bandwidth, memory, or efficiency advantage without a benchmark manifest tied to an exact commit and identified device.

### Project governance

- Added PolyForm Noncommercial 1.0.0 source-available licensing metadata, copyright/ownership documentation, third-party dependency inventory, engineering documentation, and release discipline.

## Release policy

No `1.0.0` tag is authorized by this changelog alone. See `docs/RELEASE_CHECKLIST.md`, `docs/COMPATIBILITY_MATRIX.md`, `docs/RELEASE_POLICY.md`, and `docs/RELEASE_BENCHMARK_SNAPSHOT.md` for the gates that must be closed first.
