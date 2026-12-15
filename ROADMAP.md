# FLAT-ATTENTION Engineering Roadmap

This document is the execution plan for FLAT-ATTENTION, Memorithm's Rust-native fused attention engine for the SciRust ecosystem.

The roadmap is deliberately gate-driven: a milestone is not complete because code exists. It is complete only when its acceptance criteria are demonstrated by tests, CI, device validation, and—where performance is claimed—reproducible benchmarks.

## 0. Non-negotiable engineering rules

### 0.1 Language and dependency sovereignty

- Rust is the host implementation language.
- No project-authored C or C++ implementation layer.
- No project-authored C ABI bridge.
- No CUDA C/C++, `nvcc`, WMMA, CUTLASS, cuDNN, or similar vendor SDK is required by the core architecture.
- Portable GPU execution is implemented through open shader / IR paths first.
- Hardware-specific acceleration may be added only behind explicit capability detection and must preserve a portable fallback.
- Optimized paths must not silently substitute a CPU implementation.

### 0.2 Correctness hierarchy

1. mathematical definition;
2. deterministic scalar Rust oracle;
3. portable fused GPU implementation;
4. optimized GPU implementations;
5. backend-specific open-codegen specializations.

Every level is validated against the level above it.

### 0.3 Merge gate — absolute rule

No pull request may be merged until all required CI checks for its head commit are green.

For every PR:

1. create a dedicated branch;
2. implement one coherent milestone or optimization;
3. add or update tests and documentation in the same branch;
4. open the PR;
5. inspect every CI job;
6. if any check fails, fix it on the same branch and rerun CI;
7. merge only when every required check reports success;
8. verify the resulting default-branch head;
9. create the next branch from the verified default branch.

A mergeable GitHub state is not sufficient. `fmt`, Clippy, tests, shader validation, MSRV, and any milestone-specific gate must actually pass.

### 0.4 Performance honesty

No speedup, throughput, bandwidth, latency, memory, or efficiency claim is accepted without a reproducible benchmark.

Every benchmark record must include at least:

- commit SHA;
- device name;
- driver/backend;
- precision;
- batch size;
- heads / KV heads;
- sequence length;
- head dimension;
- causal/non-causal mode;
- warm-up count;
- measured iterations;
- median and percentile latency where practical;
- effective tokens/s or TFLOP/s where meaningful;
- peak allocated/intermediate memory where measurable.

### 0.5 Priority research track — Boolean Front-End Attention

Boolean control of attention is now a priority research track for FLAT-ATTENTION.

The hypothesis is not that Boolean instructions are automatically faster than well-utilized floating-point tensor hardware. The hypothesis is that compact bit-parallel decisions can be made early enough to prevent a large amount of numerical attention and K/V memory traffic from being issued at all.

The governing systems condition is:

```text
T_boolean_front_end + T_flat_survivors < T_flat_dense
```

The initial target is therefore a Boolean control plane in front of exact FLAT attention:

```text
Q/K state
  -> compact Boolean signatures / routing metadata
  -> bit-parallel block/page admission
     -> reject: do not issue exact Q·K and, where architecture permits, do not stage/read K/V
     -> accept: execute qualified FLAT numerical attention
```

Research ownership is explicit:

- **BooleanLab** is the primary scientific bench for Boolean functions, signatures, routing predicates, equivalence screening, search and controlled experiments.
- **FLAT-ATTENTION** owns mask consumption, GPU routing, kernels and end-to-end systems qualification.
- **KVLab** owns cache/page selection, retention, tiering and decode-cache experiments.
- **SciRust** is the promotion target for reusable packed-bit and mathematical primitives.
- **NNIS** may later qualify hardware-specific acceleration, but no vendor-specific path is required by the portable FLAT core.

Dense qualified attention remains the reference and fallback. Boolean routing must never silently weaken quality guarantees.

## 1. Target public contract

FLAT-ATTENTION must eventually expose one stable attention contract able to serve training and inference:

- dense MHA;
- GQA;
- MQA;
- causal and non-causal attention;
- prefill;
- decode with KV cache;
- variable sequence lengths;
- masking/bias extensions;
- optional bitpacked Boolean block/page admission before expensive numerical attention work;
- forward and backward;
- deterministic reference mode;
- portable GPU mode;
- optimized device-specialized mode;
- explicit dense fallback when Boolean routing is unsupported or not beneficial.

Canonical logical tensor layout:

```text
Q: [batch, q_heads, q_len, head_dim]
K: [batch, kv_heads, kv_len, head_dim]
V: [batch, kv_heads, kv_len, value_dim]
O: [batch, q_heads, q_len, value_dim]
```

The initial milestone uses equal `q_len == kv_len`, equal head counts and `value_dim == head_dim`; later milestones remove those temporary restrictions explicitly.

---

# PHASE A — Mathematical and repository foundation

## M1 — Scalar oracle + first fused portable forward

Status: in progress in PR #1.

### Deliverables

- `AttentionShape` and `FlatAttentionConfig` public contract;
- deterministic Rust online-softmax oracle;
- fused WGSL forward kernel;
- causal and non-causal modes;
- saved log-sum-exp (`LSE`);
- no materialized `N x N` score or probability matrix;
- shader parsing/validation test;
- naive-attention parity tests;
- MSRV 1.89 CI;
- strict rustfmt and Clippy gates.

### Acceptance

- `cargo fmt --all -- --check` green;
- `cargo clippy --all-targets --all-features -- -D warnings` green;
- `cargo test --all-features` green;
- WGSL accepted by the selected Naga validator;
- causal/non-causal reference parity within documented tolerance;
- no allocation proportional to `q_len * kv_len` in the reference/fused contract.

---

# PHASE B — Real portable GPU execution

## M2 — WGPU executor

### Deliverables

- optional `wgpu` feature;
- adapter/device/queue initialization;
- GPU buffer contract for Q/K/V/O/LSE/config;
- bind-group and pipeline creation;
- explicit dispatch geometry;
- upload/download convenience path for validation;
- resident-buffer path for SciRust integration;
- explicit backend-unavailable errors;
- no CPU fallback disguised as GPU execution.

### Acceptance

- pipeline creation succeeds on a real WGPU adapter or lavapipe;
- fused dispatch produces O and LSE;
- malformed dimensions and unsupported head dimensions fail explicitly;
- no intermediate score matrix GPU allocation.

## M3 — Device parity matrix

### Deliverables

- GPU-vs-reference tests for dimensions 1, 8, 16, 32, 64, 80, 96, 128;
- sequence lengths covering tile boundaries: 1, 15, 16, 17, 31, 32, 63, 64, 65, 127, 128, 129;
- multiple batches and heads;
- causal/non-causal cases;
- adversarial numerical fixtures with large score ranges;
- finite-value and shape validation.

### Acceptance

- all parity cases within explicit relative/absolute tolerances;
- causal attention has zero future-token contribution within the defined numerical semantics;
- LSE parity validated independently from O.

---

# PHASE C — First performance architecture

## M4 — Multi-query-row tiled kernel

The M1 kernel prioritizes correctness. M4 changes work mapping so one workgroup handles a tile of query rows instead of one query row.

### Deliverables

- Q tile held in workgroup/register storage;
- K/V tile reused across several query rows;
- online-softmax state per query row;
- compile-time kernel variants for key head dimensions;
- tile constants isolated in one policy module.

### Acceptance

- exact API parity with M3;
- no `N x N` matrix;
- benchmark demonstrates reduced K/V global-memory traffic versus M2 for representative prefill cases.

## M5 — Subgroup reductions

### Deliverables

- subgroup-aware dot-product reduction where backend capability exists;
- deterministic fallback reduction;
- capability probe and explicit dispatch selection;
- no reliance on undefined subgroup width assumptions.

### Acceptance

- subgroup and fallback paths both match oracle;
- optimized path selected only when required WGPU feature/capability is present;
- benchmark evidence versus M4.

## M6 — Vectorized memory transactions

### Deliverables

- aligned packed loads/stores for Q/K/V/O where legal;
- scalar tail path;
- alignment-aware layout utilities;
- specialization for common head dimensions 64 and 128.

### Acceptance

- unaligned/misaligned logical lengths remain correct through fallback;
- vector path is benchmarked independently;
- no unsafe host aliasing introduced.

## M7 — Double-buffered K/V staging

### Deliverables

- ping/pong workgroup tiles;
- overlap-friendly load/compute structure expressible in the portable backend;
- explicit barrier discipline;
- static reasoning/documentation of workgroup-memory use.

### Acceptance

- validator passes on all supported backends;
- no workgroup race detected by parity/stress tests;
- measured improvement on at least one real GPU before being selected as default.

---

# PHASE D — Precision and numerical control

## M8 — Mixed-precision input path

### Deliverables

- f16 input/output path where supported;
- FP32 score accumulation and online-softmax state;
- conversion policy isolated from algorithm logic;
- capability-based fallback to f32;
- future bf16 contract defined without pretending unsupported WGSL capability exists.

### Acceptance

- precision-specific parity tolerances documented;
- no NaN/Inf regressions on stress fixtures;
- benchmark memory-bandwidth and latency effects.

## M9 — Numerical policy layer

### Deliverables

- explicit accumulation policy;
- exact/reference mode;
- fast portable mode;
- deterministic reduction mode where feasible;
- stable exponentiation/max-update semantics;
- regression corpus for numerical edge cases.

### Acceptance

- each mode has documented guarantees;
- optimized modes never weaken validation silently;
- deterministic mode reproduces results under repeated identical runs on the same backend/device contract.

---

# PHASE E — Modern transformer attention shapes

## M10 — GQA and MQA

### Deliverables

- independent `q_heads` and `kv_heads`;
- validated head-group mapping;
- MHA as the `q_heads == kv_heads` special case;
- MQA as `kv_heads == 1`;
- no expanded K/V duplication in memory.

### Acceptance

- oracle parity for MHA/GQA/MQA;
- non-divisible head-group relationships rejected explicitly;
- memory benchmark proves no physical K/V replication.

## M11 — Asymmetric Q/KV lengths and cross-attention

### Deliverables

- independent `q_len` and `kv_len`;
- encoder-decoder/cross-attention support;
- causal semantics defined only where meaningful;
- rectangular tiling.

### Acceptance

- parity across rectangular cases;
- no square-matrix assumptions remain in public API or indexing.

## M12 — Variable-length batches

### Deliverables

- per-sequence length metadata;
- padded-batch masking without host-side score construction;
- zero contribution outside valid lengths;
- packed/ragged representation study and documented decision.

### Acceptance

- mixed sequence lengths in one batch match per-sequence oracle calls;
- invalid lengths rejected.

## M13 — Attention bias/mask extensibility

### Deliverables

- causal mask;
- padding/length mask;
- optional additive bias contract;
- ALiBi-compatible bias path if required by SciRust models;
- clean extension point for model-specific biases without forking the kernel architecture;
- explicit extension point for bitpacked Boolean block admission without a dense `f32` mask.

### Acceptance

- every supported mask/bias has an oracle;
- unsupported combinations fail explicitly;
- Boolean admission semantics remain deterministic and separate from the policy that generates the mask.

---

# PHASE E-B — Boolean Front-End Attention — PRIORITY RESEARCH TRACK

This phase is inserted without renumbering existing M14–M43 references.

The first objective is not full 1-bit attention. It is to let a Boolean control plane decide where exact FLAT attention is allowed to spend numerical work and memory bandwidth.

## M13B.1 — Boolean attention admission contract + dense oracle

### Deliverables

- `BooleanAttentionMask` or equivalent bitpacked host contract;
- documented logical layout and exact storage accounting;
- block-level admission as the primary execution representation;
- token-level admission only as an oracle/research mode;
- deterministic scalar oracle that skips rejected interactions but otherwise uses the same score and online-softmax semantics;
- explicit composition with causal, padding/length and additive-bias semantics;
- all-accept, all-reject, structured-sparse and adversarial fixtures;
- no policy learning embedded in the core mask consumer.

### Acceptance

- all-accept is numerically identical to dense reference attention;
- rejected interactions cannot affect O or LSE;
- malformed mask geometry fails explicitly;
- no `N x N` floating-point mask is required;
- exact Boolean storage bits are reported.

## M13B.2 — Bitpacked Q/K signatures + Boolean prefilter oracle

### Candidate mechanism

```text
q -> S_q(q) -> packed bits
k -> S_k(k) -> packed bits
similarity -> XOR/XNOR + population count
```

### Deliverables

- deterministic signature API with explicit bit width;
- exact packing/unpacking tests;
- Hamming/XNOR-popcount reference implementation;
- preregistered threshold, top-k or block-admission rules;
- comparisons against random masks, positional/structural masks, dense attention and matched-compute controls;
- BooleanLab-compatible export of candidate functions and evidence.

### Required metrics

- retained block density `rho`;
- recall of a declared dense-attention target set;
- false-negative rate;
- output and LSE error versus dense attention;
- downstream quality when an end-to-end model is available;
- Boolean bits stored per token/block;
- exact numerical Q·K work estimated as avoided.

### Acceptance

- no threshold may be tuned on confirmatory data after observing results;
- sparsity/quality points include dense and matched random/structural baselines;
- no speed claim is made from host-only or operation-count evidence.

## M13B.3 — Boolean block router before K/V staging

This is the central systems experiment.

### Deliverables

- WGPU bitpacked block-mask buffer;
- portable WGSL bit operations with deterministic fallback;
- routing decision consumed before K/V tile staging in the qualified tiled path;
- block-coherent routing preferred over irregular per-token branching;
- accepted/rejected block telemetry;
- logical K/V load model extended to count loads avoided by admission;
- dense fallback when masks are too dense or routing is unsupported.

### Acceptance

- all-accept matches the existing qualified kernel;
- partial masks match M13B.1 oracle semantics;
- rejected blocks perform no K/V tile staging in the explicit shader control flow;
- shader validation and device parity pass;
- Boolean overhead is benchmarked separately from surviving numerical attention;
- promotion as an optimization requires a measured real-device improvement on at least one preregistered workload.

## M13B.4 — Two-plane overlapped execution + first-token readiness

### Goal

Evaluate a Boolean control plane that prepares decisions while the numerical plane processes accepted work.

```text
time ------------------------------------------------->
Boolean:   B0 ---- B1 ---- B2 ---- B3 ---- B4
                |       |       |       |
Numerical:      N0 -----N1------N2------N3
```

### Deliverables

- scheduling model for Boolean-decision production and numerical-tile consumption;
- precomputed K/KV signatures stored with resident state;
- Q-signature generation as soon as the current query representation exists;
- decode able to use Boolean metadata on the **first generated token after prefill**;
- instrumentation for dependency stalls, synchronization, dispatch count and router latency;
- fused/same-dispatch and multi-dispatch variants where meaningful.

### Acceptance

- first decode token consumes valid precomputed K signatures;
- no use-before-ready race exists;
- overlap is demonstrated by trace/timing evidence rather than inferred from source structure;
- first-token and steady-state decode latency are reported separately.

## M13B.5 — Boolean KV page router

Co-owned scientifically with KVLab and aligned with M14–M16. The research API and its evidence boundary are documented in [`docs/M13B5_BOOLEAN_KV_PAGE_ROUTER.md`](https://github.com/Memorithm/flat-lab/blob/main/docs/M13B5_BOOLEAN_KV_PAGE_ROUTER.md).

### Deliverables

- bitpacked signature/metadata per KV page or block;
- Boolean page-admission API;
- resident metadata append/update alongside K/V append;
- routing using query signature plus preregistered metadata;
- exact accounting of metadata bytes read versus K/V bytes avoided;
- cache-reset/reuse correctness tests;
- no mandatory host-side routing in the token loop.

### Acceptance

- page rejection prevents corresponding numerical K/V reads where the architecture permits;
- cache append/reset preserve signature/KV consistency;
- false-negative/quality metrics are reported together with memory-traffic and latency metrics;
- Boolean metadata cost is included in all memory comparisons.

## M13B.6 — 1-bit QK research gate

Only after the router path is understood, evaluate replacing exact Q·K itself with a Boolean similarity such as:

```text
score_bool(q, k) = transform(popcount(XNOR(S_q(q), S_k(k))))
```

### Deliverables

- scalar mathematical oracle;
- bit-width sweep;
- sign/projection/hash signature families supplied by BooleanLab experiments;
- comparison against exact FLAT Q·K, low-precision numerical paths and Boolean-prefilter-plus-exact-QK;
- dedicated numerical/quality policy;
- optional WGSL prototype only after oracle qualification.

### Acceptance

- no equivalence to dense attention is claimed without proof for the tested contract;
- model/task quality is measured, not inferred from score correlation alone;
- promotion requires a non-dominated measured end-to-end quality/performance trade-off for a declared workload.

## M13B comparison ladder

Where applicable, every Boolean-attention campaign compares:

1. qualified dense FLAT attention;
2. structural non-learned mask;
3. random mask matched for retained density;
4. Boolean router + exact FLAT attention;
5. Boolean router + resident/paged KV when available;
6. 1-bit QK candidate only after M13B.1–M13B.3 qualification.

### Systems metrics

- first-token latency;
- steady-state decode latency;
- prefill latency;
- accepted/rejected block ratio;
- Boolean front-end time;
- surviving exact Q·K time;
- K/V bytes logically requested and physically measured where available;
- metadata bytes;
- dispatch/synchronization count;
- temporary memory;
- tokens/s;
- optional energy/power only when directly measured.

### Scientific metrics

- dense-target recall and false-negative rate;
- O/LSE deviation;
- downstream quality;
- robustness across sequence lengths, heads and attention distributions;
- stability of the routing rule across workloads;
- exact provenance of the Boolean function/policy.

## Immediate execution order for project resumption

1. verify current `main` and existing qualified dense/M13 paths remain green;
2. implement M13B.1 host-side Boolean admission contract and exact oracle;
3. implement M13B.2 deterministic bitpacked signature/prefilter experiments with BooleanLab;
4. qualify block granularity and admission quality before GPU optimization;
5. implement M13B.3 portable WGPU block router before K/V staging;
6. benchmark dense versus Boolean-router execution on real hardware;
7. integrate M13B.4 first-token/overlap work with decode;
8. co-develop M13B.5 with M14–M16 and KVLab;
9. open M13B.6 only if earlier evidence justifies replacing exact Q·K rather than merely filtering it.

---

# PHASE F — Inference-first KV architecture

## M14 — Resident KV cache contract

### Deliverables

- append-only K/V cache representation;
- logical capacity and current-length metadata;
- device-resident append path;
- zero host round-trip required per generated token;
- batch/head indexing compatible with GQA/MQA;
- extension point for resident Boolean signatures/metadata from M13B.4–M13B.5.

### Acceptance

- append/replay deterministic against contiguous reference tensors;
- capacity overflow explicit;
- no K/V cache copy per decode token;
- Boolean metadata, when enabled, remains transactionally consistent with its K/V entry.

## M15 — Decode kernel (`q_len = 1`)

### Deliverables

- specialized decode attention path;
- streaming over resident KV cache;
- online softmax with no score matrix;
- GQA/MQA-native mapping;
- direct resident output;
- optional Boolean front-end admission available from the first generated token after prefill.

### Acceptance

- parity for growing cache lengths;
- latency measured as microseconds/token and tokens/s;
- decode specialization beats generic prefill kernel on representative decode sizes before becoming default;
- Boolean mode reports first-token and steady-state timing separately.

## M16 — Chunked prefill and paged KV groundwork

### Deliverables

- chunked processing for long contexts;
- cache page/table abstraction independent from vendor libraries;
- stable logical-to-physical block mapping;
- fragmentation/capacity telemetry;
- optional compact Boolean page metadata compatible with M13B.5.

### Acceptance

- chunked result matches contiguous oracle;
- page-boundary stress tests;
- no stale-page reads after reset/reuse;
- Boolean page metadata cannot become stale relative to page ownership/generation.

---

# PHASE G — Training support

## M17 — Backward mathematical oracle

### Deliverables

- scalar Rust dQ/dK/dV oracle;
- use forward O/LSE contract;
- finite-difference gradient tests on small cases;
- causal/non-causal backward semantics.

### Acceptance

- analytic gradients match finite differences within defined tolerance;
- shape/error behavior covered.

## M18 — Fused recomputation backward GPU kernel

### Deliverables

- recompute scores/probabilities from Q/K and saved LSE;
- no stored `N x N` probability matrix;
- dQ/dK/dV accumulation strategy;
- race-free reduction design;
- portable GPU implementation first.

### Acceptance

- GPU gradients match M17;
- memory profile demonstrates no probability-matrix storage;
- forward+backward benchmark captured.

## M19 — Backward tiling and specialization

### Deliverables

- tiled dQ/dK/dV kernels;
- subgroup/vectorized variants;
- mixed-precision support;
- deterministic fallback.

### Acceptance

- performance improvements separately measured;
- no gradient tolerance regression outside documented precision envelope.

---

# PHASE H — FLAT code generation and matrix engines

## M20 — FLAT Kernel IR

Create a small internal representation owned by the project rather than tying algorithm structure to WGSL source text.

### Deliverables

- operations for tile load/store;
- dot/matrix fragments;
- reductions;
- online-softmax state transitions;
- barriers;
- vector types;
- capability requirements;
- deterministic serialization/hash for generated kernels;
- optional Boolean mask/signature operations represented explicitly rather than hidden in handwritten shader text.

### Acceptance

- M4-style kernel can be represented losslessly enough to regenerate a validated portable shader;
- IR validation rejects illegal barrier/layout/capability combinations.

## M21 — Portable WGSL emitter

### Deliverables

- deterministic WGSL code generation from FLAT IR;
- specialization constants baked into generated variants;
- generated-source hashing/cache key;
- validator integration.

### Acceptance

- generated kernel parity equals handwritten kernel;
- generated output is deterministic for identical IR/config.

## M22 — Open cooperative-matrix/subgroup-matrix research gate

### Goal

Exploit exposed matrix hardware only through standards/open IR paths available to the runtime, without making a proprietary vendor programming SDK a core dependency.

### Deliverables

- capability inventory by backend/device;
- SPIR-V/Vulkan cooperative-matrix feasibility study;
- WebGPU/WGSL subgroup-matrix capability tracking;
- prototype emitter only where the full toolchain can be kept within project policy;
- fallback always retained.

### Acceptance

- no capability is claimed without real-device proof;
- no vendor-only SDK becomes mandatory;
- prototype must beat vector/subgroup fallback on target hardware before promotion.

## M23 — Matrix-core mapping and fragment scheduler

### Deliverables

- FLAT IR matrix fragment layout;
- tile decomposition for common D=64/128;
- accumulator ownership model;
- conversion between matrix result fragments and online-softmax reductions;
- architecture-independent scheduler interface.

### Acceptance

- correctness parity first;
- performance qualification separately per backend/device class.

---

# PHASE I — Autotuning

## M24 — Device capability model

### Deliverables

- limits: workgroup size, workgroup storage, subgroup properties, f16 support, binding limits;
- adapter identity and backend;
- stable capability fingerprint;
- no marketing-name heuristics as the sole selection rule;
- Boolean-routing characteristics recorded only from exposed capability or measurement, not assumed from vendor name.

### Acceptance

- capability model serializes deterministically;
- unsupported configurations filtered before pipeline creation.

## M25 — Deterministic candidate generator

### Deliverables

Candidate dimensions include:

- query tile rows;
- K/V tile rows;
- workgroup size;
- vector width;
- subgroup use;
- f32/f16 storage choices;
- prefill/decode specialization;
- GQA mapping;
- after M13B qualification: Boolean-routing enable/disable, signature width and block granularity.

### Acceptance

- same capability fingerprint + policy produces same ordered candidate set;
- resource limits respected statically where possible.

## M26 — Benchmark-driven autotuner

### Deliverables

- warm-up and measurement protocol;
- robust median/percentile statistics;
- correctness gate before timing acceptance;
- persistent tuning cache keyed by device/driver/kernel hash/problem class;
- invalidation rules.

### Acceptance

- tuner never selects a candidate that failed parity;
- selected candidate is reproducible from stored evidence;
- cache corruption fails safely;
- Boolean-routing candidates are disabled when front-end overhead outweighs measured savings for the tuned workload.

---

# PHASE J — Benchmark and observability system

## M27 — Benchmark harness

### Deliverables

- prefill sweep;
- decode sweep;
- MHA/GQA/MQA sweep;
- D=32/64/80/96/128;
- short to long context sizes;
- cold/warm pipeline distinction;
- resident vs upload/download timing distinction;
- Boolean-router sweeps over retained density, signature width and block/page granularity.

### Metrics

- latency;
- first-token latency where decode is involved;
- tokens/s;
- effective bandwidth estimate;
- arithmetic work estimate;
- Boolean front-end time;
- accepted/rejected blocks/pages;
- K/V bytes avoided and Boolean metadata bytes added;
- allocations;
- intermediate bytes;
- pipeline/dispatch count;
- optional power/energy hooks when available externally.

## M28 — Baseline comparison

### Baselines

At minimum:

1. scalar Rust oracle;
2. naive/multi-dispatch SciRust WGPU attention;
3. FLAT portable fused path;
4. each optimized FLAT generation;
5. dense FLAT versus Boolean-router + exact-FLAT under matched model/workload semantics whenever Boolean routing is evaluated.

External competitors may be measured only where environment/licensing permits, and results must be clearly labeled as external baselines rather than dependencies.

### Acceptance

- every performance claim in README/docs is tied to a benchmark artifact and commit;
- regressions are detectable across milestones.

## M29 — Runtime telemetry

### Deliverables

- selected kernel ID;
- tile geometry;
- backend/device fingerprint;
- dispatch count;
- temporary allocation count/bytes;
- fallback reason;
- autotuner cache hit/miss;
- Boolean routing enabled/disabled;
- retained block/page density;
- Boolean front-end latency when measurable without mandatory synchronization.

### Acceptance

- telemetry adds no mandatory synchronization in the hot path when disabled.

---

# PHASE K — SciRust integration

## M30 — Standalone stable API

### Deliverables

- backend-neutral request/config types;
- owned and borrowed/resident variants where appropriate;
- explicit errors;
- semver policy before first reusable release.

## M31 — SciRust WGPU adapter

### Deliverables

- adapter from SciRust resident GPU tensors to FLAT buffers;
- no unnecessary H2D/D2H copies;
- one fused attention dispatch for supported shapes;
- explicit fallback policy for unsupported configurations;
- integration tests in SciRust;
- reusable packed-bit/Boolean primitives promoted from validated work rather than duplicated ad hoc.

### Acceptance

- current SciRust multi-dispatch attention path and FLAT produce matching outputs;
- supported FLAT path reduces attention dispatch/intermediate-score storage as designed;
- SciRust CI green before integration merge.

## M32 — SciAgent prefill integration

### Deliverables

- GQA/MHA model wiring as required by current SciAgent architecture;
- resident weights and activations preserved;
- end-to-end generation parity on fixed prompts/seeds where model sampling contract permits.

### Acceptance

- model-level output parity contract documented;
- prefill latency benchmark before/after.

## M33 — SciAgent decode/KV integration

### Deliverables

- resident KV cache adapter;
- q_len=1 decode kernel dispatch;
- device-resident generation compatibility;
- no host round-trip introduced into the token loop;
- Boolean KV/page routing only after M13B.5 passes its quality and systems gates.

### Acceptance

- real Thor benchmark;
- tokens/s and per-token latency recorded;
- correctness regression tests for cache reset/replay/EOS paths;
- first-token and steady-state decode results reported separately when Boolean routing is enabled.

---

# PHASE L — Portability qualification

## M34 — Vulkan/Linux qualification

Targets include software Vulkan (lavapipe) for correctness and real Vulkan GPUs for performance.

### Acceptance

- correctness gate in CI where feasible;
- real-device benchmark reports kept separate from software-adapter runs.

## M35 — Direct3D 12/Windows qualification

### Acceptance

- pipeline creation/parity on supported Windows adapter;
- platform-specific issues documented, not hidden behind fallback.

## M36 — Metal qualification

### Acceptance

- WGPU/Metal parity on available Apple hardware;
- capability limitations recorded explicitly.

## M37 — Vendor diversity qualification

When hardware is available, qualify at least:

- NVIDIA;
- AMD;
- Intel;
- software Vulkan reference path.

The core contract remains independent from any one vendor.

Boolean-front-end results must be reported per device/backend; bitwise execution characteristics and memory-system benefits must not be generalized across vendors without evidence.

---

# PHASE M — Robustness, safety, and reproducibility

## M38 — Property and stress tests

### Deliverables

- randomized shapes within supported limits;
- causal invariants;
- softmax normalization invariants through oracle checks;
- repeated dispatch stress;
- cache reset/reuse stress;
- extreme-but-finite values;
- Boolean all-accept/all-reject/malformed/stale-metadata cases.

## M39 — Fuzzing of host API/config parser

### Deliverables

- malformed shapes;
- overflow cases;
- inconsistent lengths;
- invalid tuning-cache data;
- invalid serialized kernel metadata;
- malformed Boolean mask/signature metadata and invalid block/page geometry.

No GPU driver fuzzing is claimed unless an appropriate isolated harness exists.

## M40 — Reproducible benchmark manifests

### Deliverables

- machine-readable benchmark schema;
- git SHA;
- environment metadata;
- command line/config;
- result checksum where useful;
- Boolean policy ID, signature width, block/page granularity and retained density when applicable.

---

# PHASE N — Productization and proprietary project hygiene

## M41 — Licensing and ownership metadata

The repository licensing/ownership terms must remain explicit and consistent with Memorithm policy before external product distribution.

### Deliverables

- chosen license/terms file;
- copyright notices;
- third-party dependency/license inventory;
- clear separation between FLAT-owned implementation and external test/benchmark references.

## M42 — Documentation set

### Deliverables

- architecture document;
- algorithm notes;
- public API guide;
- integration guide for SciRust;
- GPU backend guide;
- Boolean Front-End Attention architecture/evidence guide;
- autotuning guide;
- benchmark methodology;
- troubleshooting;
- contribution/development policy if external contributions are permitted.

## M43 — Release discipline

### Deliverables

- changelog;
- release checklist;
- signed/tagged release policy if desired;
- compatibility matrix;
- benchmark snapshot per significant release.

---

# PHASE O — Continuous optimization loop

After functional completeness, FLAT-ATTENTION enters a permanent measured optimization cycle.

For each optimization PR:

1. state the hypothesized bottleneck;
2. attach the baseline benchmark;
3. change one coherent mechanism;
4. preserve/add correctness tests;
5. run CI until fully green;
6. benchmark the candidate on the target device;
7. retain the change only when the evidence justifies it;
8. record the result in benchmark history;
9. merge only with all CI checks green.

Optimization targets, in order of evidence rather than fashion, may include:

- global-memory traffic;
- Boolean early-admission overhead versus eliminated work;
- bitpacked signature width and layout;
- K/V block/page rejection rate;
- workgroup-memory reuse;
- occupancy;
- register pressure;
- subgroup utilization;
- vector load/store efficiency;
- synchronization count;
- work distribution between query/KV tiles;
- pipeline creation/cache overhead;
- decode launch overhead;
- GQA KV reuse;
- long-context tile scheduling;
- open matrix-engine utilization.

No optimization mechanism is permanent merely because it is theoretically faster. The benchmark decides.

---

# Definition of Done for FLAT-ATTENTION 1.0

FLAT-ATTENTION can be considered 1.0-ready only when all of the following are true:

- stable standalone Rust API;
- deterministic scalar forward/backward oracle;
- real fused GPU forward;
- real recomputation-based backward;
- causal/non-causal MHA/GQA/MQA;
- asymmetric Q/KV lengths;
- resident KV cache and specialized decode path;
- no `N x N` probability storage in fused forward/backward architecture;
- mixed-precision path where supported;
- portable WGPU execution;
- autotuned tiled kernels;
- SciRust integration;
- SciAgent prefill/decode integration;
- reproducible benchmark suite;
- measured improvement over SciRust's previous multi-dispatch attention for supported target workloads;
- CI green on every merged PR;
- documented limitations and unsupported cases;
- licensing/ownership policy finalized by Memorithm.

Boolean Front-End Attention does not need to beat dense attention on every workload to be valid. If it is enabled in 1.0, it must have a qualified dense fallback, explicit quality semantics, reproducible device evidence and automatic or explicit disablement when it is not beneficial.

# BANC v888 sparse-routing research overlay

The V888-only overlay is maintained in [`docs/V888_CONNECTOME_BOOTSTRAP.md`](docs/V888_CONNECTOME_BOOTSTRAP.md). It extends, but does not replace, M13B/MAA: dense FLAT remains the numerical reference; V888-derived admission must be compared against density- and structure-matched controls; sparse streaming-softmax correctness precedes WGPU optimization; and the runtime handoff targets portable NNIS CPU/WGPU contracts rather than NVIDIA products.


# MAA-14 adaptive repair research overlay

MAA-14 is a research-only continuation after the MAA-13d/13e tiered-recall path.
It does not modify the frozen MAA-13e qualification protocol.

The durable contract is maintained in
[`docs/research/MAA_ADAPTIVE_REPAIR_BOOTSTRAP.md`](https://github.com/Memorithm/flat-lab/blob/main/docs/research/MAA_ADAPTIVE_REPAIR_BOOTSTRAP.md).

Ordered progression:

1. **MAA-14a — repair transport**: deterministic per-row monotonic widening of an
   already-qualified `StructuralCandidateSet`, with explicit state and exact
   admitted-pair accounting. No residual policy is embedded.
2. **MAA-14b — repair-signal preregistration**: freeze deployable signal families
   and thresholds before confirmatory observation. Dense exact-score/retained-mass
   information is evaluation-only.
3. **MAA-14c — matched host evidence**: compare initial-only sparse, adaptive
   repair, deterministic widening, density-matched expansion and dense controls.
4. **MAA-14d — portable physical candidate**: WGPU work is permitted only after
   host evidence justifies a frozen hypothesis; report trigger overhead, first-pass
   latency, final-result latency, quality and physical traffic separately.

Dense FLAT remains the semantic and numerical oracle. Logical candidate-count
reductions are not performance evidence.


## MAA-14d physical qualification

The unchanged `coverage_below_7_8` repair trigger passed its fresh MAA-14c confirmatory holdout. Physical work is now governed by
[`docs/research/MAA_14D_PHYSICAL_PREREGISTRATION.md`](https://github.com/Memorithm/flat-lab/blob/main/docs/research/MAA_14D_PHYSICAL_PREREGISTRATION.md).

Required progression:

1. qualify an exact WGPU sparse numerical carrier for canonical per-key `StructuralCandidateSet` semantics;
2. retain host routing in the first end-to-end measurement if necessary, but include its route/materialize/upload time;
3. compare dense, base, precomputed adaptive, end-to-end adaptive, matched-random, full-envelope and all-accept controls on the same adapter;
4. require exact candidate identity and O/LSE parity before accepting timings;
5. report p50/p95/p99 from the frozen 5-warmup/50-measurement protocol;
6. preserve a negative physical result without retuning the confirmed 7/8 trigger.

A precomputed sparse win without an end-to-end adaptive win is kernel-potential evidence only.

# DeepSeek-V4.1 research extension — 2026-09-24

Research input: DeepSeek-AI, *DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression*. This section records hypotheses to test; it does not import DeepSeek performance, quality, or novelty claims as FLAT evidence.

The report motivates a new MAA sequence around three separable reuse axes: shared global/main KV across layers, reuse or recomputation of sparse-selection indices, and hierarchical restriction of later indexing to a candidate pool produced earlier. FLAT already has deterministic structural candidates, retained-softmax-mass diagnostics, monotonic adaptive repair, and an exact WGPU sparse carrier. The next programme must extend those foundations rather than invent a parallel sparse-attention stack.

## MAA-15 — cross-layer reuse and hierarchical sparse routing

### MAA-15a — host contract and preregistration
- define explicit `Full`, `Reindex`, and `Reuse` research modes;
- keep main-KV reuse, indexer-key reuse, and Top-K/candidate reuse independently switchable;
- bind every reused object to layer, representation, materialization epoch, geometry, and source identity;
- preserve dense FLAT as the numerical oracle;
- preregister controls and decision rules before observing confirmatory results.

### MAA-15b — hierarchical candidate-pool qualification
- first indexing stage may scan the full causally visible search domain;
- later reindex stages may search only a bounded candidate pool produced by the first stage;
- compare against exhaustive sparse search, no-reuse sparse routing, and matched-density random pools;
- report candidate recall, retained softmax mass, O/LSE error, candidate bytes, indexer work, and failure cases separately.

### MAA-15c — exact WGPU carrier
- extend the already-qualified structural WGPU carrier rather than introducing a second GPU semantics;
- require exact candidate-buffer identity and host/WGPU parity before any timing;
- reject hidden dense materialization or unreported host work.

### MAA-15d — physical qualification
- same-device dense / sparse-no-reuse / index-reuse / KV-reuse / combined-reuse comparisons;
- include route/materialize/upload/index/attention costs in end-to-end measurements;
- record p50/p95/p99 latency, resident bytes, transferred bytes where measurable, dispatches, synchronization, and device provenance;
- no bandwidth or speed claim from logical candidate-count reduction alone.

### MAA-15e — ElasticXxx handoff
Only after the above gates may FLAT expose versioned resource signals to ElasticXxx. ElasticXxx may choose among already-qualified alternatives, but it does not own attention correctness, candidate semantics, or quality thresholds.

CED and SWA Bounded Replay remain model/runtime-level research inputs, not implicit changes to FLAT's public attention contract.


### MAA-15 execution start

- **MAA-15a cross-layer reuse preregistration**: frozen in [`docs/research/MAA_15A_CROSS_LAYER_REUSE_PREREGISTRATION.md`](https://github.com/Memorithm/flat-lab/blob/main/docs/research/MAA_15A_CROSS_LAYER_REUSE_PREREGISTRATION.md). This host-only first gate separates Full/Reindex/Reuse semantics, explicit source identity, K/V reuse and candidate reuse, with dense/all-accept/matched-random controls before hierarchical-pool or WGPU work.


# PHASE E-C — Pascal Vector Projection — SML HARDWARE RESEARCH

This research phase is separate from dense attention semantics and M13B Boolean admission. The source semantics are owned by SML-GENIUS and described in `docs/research/PASCAL_VECTOR_PROJECTION_BOOTSTRAP.md`.

The execution target is a regular address-major bitplane matrix, not explicit lattice graph traversal. The portable GPU candidate uses contiguous `u32/vec4<u32>` storage and staged XOR butterflies. New PVP work is vendor-neutral: only the installed GPU driver may be vendor-specific; CUDA/NVRTC/cuDNN/TensorRT/TensorRT-LLM/NVML/CUTLASS/vendor SDKs are excluded as required dependencies.

## PVP-F0 — layout/oracle adapter

- [ ] consume a versioned address-major gate-bitplane contract from the shared/SML side;
- [ ] exact host differential against SML/SciRust scalar oracle;
- [ ] checked dimensions, alignment, storage and dispatch accounting.

## PVP-F1 — portable WGSL reference

- [ ] scalar `u32` XOR butterfly;
- [ ] exact full-state parity with host oracle;
- [ ] resident-buffer path with no hidden readback.

## PVP-F2 — vector-register projection

- [ ] `vec4<u32>` transactions so one vector carries 128 gate bits for one address;
- [ ] scalar tail/fallback where geometry requires it;
- [ ] benchmark vectorization independently from algorithm changes.

## PVP-F3 — stage fusion and workgroup tiling

- [x] frozen explicit ANF-bank semantic qualification corpus and direct monomial oracle;
- [x] add mandatory WGPU qualification of all four existing realizations on the
  24-case ANF corpus, including coefficient recovery and complete padding checks.

See [`docs/research/PVP_ANF_BANK_QUALIFICATION_PROTOCOL.md`](https://github.com/Memorithm/flat-lab/blob/main/docs/research/PVP_ANF_BANK_QUALIFICATION_PROTOCOL.md).
This functional qualification does not replace the later model-aligned study.

- [x] correctness-qualified fused2 register prefix and tile8 workgroup prefix (PRs #336 and #339);
- [x] explicit tile8 workgroup-storage/barrier budget: 8 invocations, 128 bytes;
- [ ] compare one-stage, multi-stage and global-pass controls.

The separate three-candidate measurement protocol is frozen in
[`docs/research/PVP3D_THREE_CANDIDATE_PREREGISTRATION.md`](https://github.com/Memorithm/flat-lab/blob/main/docs/research/PVP3D_THREE_CANDIDATE_PREREGISTRATION.md).
PVP3d does not change the frozen PVP3b experiment. Software smoke is correctness
evidence; physical measurements require exclusive RemoteOps admission and do
not authorize a default route or SML model claim.

The [first physical Thor operator capture](https://github.com/Memorithm/flat-lab/blob/main/docs/research/PVP3D_PHYSICAL_THOR_OPERATOR_CAPTURE_2026_10_06.md)
retains 15 measured three-candidate panels, six limit-rejected panels and
physical ANF correctness checks. External admission review and repeatability
remain open; this capture does not promote a runtime selection policy.

[Repeated Thor execution and native Dell diagnosis](https://github.com/Memorithm/flat-lab/blob/main/docs/research/PVP3D_THOR_REPETITIONS_AND_DELL_2026_10_07.md)
are now retained. The requested ten-process Thor battery passed 9/10 full-state
oracles; one process returned 16320 wrong words. All gains remain unconfirmed.
The three native Dell RTX 4060 tests passed, with shared-device observations
and no performance admission. Earlier failed campaigns remain archived.

The [7 October re-audit](https://github.com/Memorithm/flat-lab/blob/main/docs/research/PVP_REAUDIT_2026_10_07.md) separates
incremental fusion gains from total representation gains and documents repeated
host preparation plus the pre/post correctness boundary. A
[paired-readback diagnostic](https://github.com/Memorithm/flat-lab/blob/main/docs/research/PVP_READBACK_ISOLATION_PROTOCOL.md)
tests automatic versus explicit native map transitions; a separate
[full-grid control](https://github.com/Memorithm/flat-lab/blob/main/docs/research/PVP_READBACK_FULL_GRID_PROTOCOL.md) is frozen
without upgrading diagnostic timings to qualified gains.

The paired diagnostic fails in three automatic processes and passes in three
explicit-transition processes. The separate explicit full-grid control then
passes ten of ten pre/post oracles; occupancy-unknown observations remain
unknown and accepted performance rows remain zero. The packed candidate passes
39 direct-ANF cases and inverse recovery on software Vulkan and native Thor,
with K up to 2048 at that re-audit; no speed claim followed.

A separate [packed-address candidate](https://github.com/Memorithm/flat-lab/blob/main/docs/research/PVP_PACKED_ADDRESS_CANDIDATE.md)
places 128 addresses of one gate in each vec4 and fuses up to seven low-address
stages in local values. Its immutable prepared plan, independent ANF truth and
inverse checks are correctness research; comparisons must include conversion
cost and prepare both control and candidate. No default route changes.

The separate [large-domain packed stress](https://github.com/Memorithm/flat-lab/blob/main/docs/research/PVP_PACKED_LARGE_STRESS_2026_10_07.md)
now retains ten of ten exact native Thor processes through K=262144,
including three 4 MiB shapes, changed coefficient rounds, and paired source,
forward and inverse readbacks. All 4050 complete comparisons match; partial
occupancy observations stay unknown and accepted performance rows remain zero.
The [prepared comparison design](https://github.com/Memorithm/flat-lab/blob/main/docs/research/PVP_PREPARED_COMPARISON_DESIGN.md)
is the next measurement slice, not an executed benchmark or a speed promotion.

## PVP-F4 — subgroup/double-buffer candidates

- [ ] subgroup operations capability-gated with deterministic fallback;
- [ ] double buffering as a candidate, never assumed beneficial;
- [ ] no subgroup-width assumption.

## PVP-F5 — Kernel IR and autotuning

- [ ] add a PVP/Boolean-butterfly kernel family rather than abusing `DenseQ4Forward`;
- [ ] deterministic candidate set over vector width, tile geometry, fused-stage count, workgroup size, staging and subgroup policy;
- [ ] correctness gate before timing;
- [ ] real-device manifests keyed by exact commit/device/driver/backend/problem identity.

## PVP-F6 — SML/NNIS handoff

- [ ] export only qualified minimal layout/kernel contracts;
- [ ] NNIS may consume the WGPU path as an optional portable runtime carrier;
- [ ] SML requalifies and may internalize the winning realization;
- [ ] FLAT is never required for final SML model sufficiency.

PVP evidence cannot change default attention routing or establish attention replacement/model quality by itself.


# TVCL research overlay — Tri-View Causal Lattice layout

Status: research-only layout/preregistration track added 2026-10-05. This track
does not change the stable attention API, dense numerical oracle, softmax
semantics or default routing.

For the causal domain `0 <= j <= i < N`, TVCL treats the same
`N(N+1)/2` eligible query/key pairs as one logical set with three bijective
traversal orders:

```text
query-major:    kq = i(i+1)/2 + j
distance-major: d = i-j
                kd = d*N - d(d-1)/2 + j
key-major:      kk = j*N - j(j-1)/2 + (i-j)
```

These are address/order transforms, not new attention weights and not evidence
that a geometrical "rotation" is faster. Pascal/binomial coefficients are not
used as attention values.

## TVCL gates

1. **TVCL-0 — scalar bijection oracle**
   - prove exhaustive small-N coverage, uniqueness and round-trip coordinate
     recovery for all three layouts;
   - require identical causal eligibility and candidate identity.
2. **TVCL-1 — host packed traversal**
   - compare query-, distance- and key-major traversal for existing Boolean/
     structural candidate metadata;
   - include a deterministic matched random permutation control so locality is
     not confused with selection quality.
3. **TVCL-2 — compact-preselection composition**
   - compose only with already-defined CPS/BIKV candidate semantics;
   - numerical K/V and dense FLAT remain authoritative for admitted keys;
   - report selector work, materialization bytes and survivor numerical work
     separately.
4. **TVCL-3 — exact portable carrier**
   - materialize one frozen layout on the existing exact WGPU structural carrier;
   - exact host/WGPU candidate identity and O/LSE parity precede timing.
5. **TVCL-4 — physical qualification**
   - same-device query-major/distance-major/key-major comparisons;
   - record p50/p95/p99, dispatches, synchronization, bytes transferred when
     measured, and resident metadata bytes;
   - end-to-end result includes route/materialize/upload/attention costs.

### Evidence boundary

A packed triangular representation may use roughly half the logical slots of an
explicit square causal relation matrix, but FLAT fused paths already forbid
materialized `N x N` score/probability storage. Therefore TVCL may not claim a
50% FLAT memory reduction merely from triangular counting. A benefit must be
demonstrated against the actual qualified fused/structural baseline.

Distance-major traversal is a natural candidate for age/window/relative-distance
metadata; key-major is a candidate for per-key retention/reduction; query-major
remains the ordinary causal query traversal. These are hypotheses about access
locality only. No layout is promoted without measured evidence.

## PVP prepared five-arm qualification — 2026-10-07

- New research-only immutable prepared plans: vec4, fused2, tile8, packed-one-stage and existing packed-seven-stage.
- Historical APIs/kernels/benchmark executable remain unchanged. Host recipe checks and paired source/forward/inverse device qualification include explicit mapping, padding and out-of-binding sentinels.
- Protocol: `docs/research/PVP_PREPARED_QUALIFICATION_PROTOCOL.md`; three fresh Thor processes completed 19440 paired phase comparisons exactly. Full report: `docs/research/PVP_PREPARED_QUALIFICATION_2026_10_07.md`; all three runs retain unknown occupancy and admit no performance rows. Final exact-head CI remains the merge gate.
- The [prepared resident-wall campaign](https://github.com/Memorithm/flat-lab/blob/main/docs/research/PVP_PREPARED_TIMING_THOR_20261007.md) is merged in PR #347: three exact fresh Thor processes, 10,800 measured samples and 60,750 complete comparisons. Forward packed7/vec4 paired median ratios range from 1.329 to 1.680 across the six frozen geometries; unknown occupancy leaves accepted performance confirmations at zero. Upload/conversion/preparation are separate, GPU timestamps and end-to-end latency unmeasured.
- The [observation follow-up](https://github.com/Memorithm/flat-lab/blob/main/docs/research/PVP_TIMING_OBSERVATION_AUDIT_20261007.md) attributes all 106 unreadable entries to disappeared PIDs outside recorded controller descendants. Their device use remains unknown. No runtime-selection, register-allocation, bandwidth or model-quality promotion follows.

## PVP canonical end-to-end diagnostic — 2026-10-07

The [canonical end-to-end Thor report](https://github.com/Memorithm/flat-lab/blob/main/docs/research/PVP_CANONICAL_E2E_THOR_20261007.md) retains ten exact fresh processes, 14,400 measured intervals and 72,000 complete comparisons. All 360 process/panel median packed7/vec4 ratios exceed 1.05 descriptively (range 1.486527–12.467563); this endpoint includes scalar layout conversion, which dominates the current vec4 carrier. Unknown/foreign occupancy observations and a retained interruption leave accepted performance confirmations at zero. The legacy PVP3b CI now defers immediately when its cooperative reservation is held. No default route or SML model gain is promoted.

## Native Dell PVP correctness — 2026-10-07

The [Dell prepared-plan report](https://github.com/Memorithm/flat-lab/blob/main/docs/research/PVP_DELL_NATIVE_CORRECTNESS_20261007.md)
retains three exact release-profile RTX 4060/Vulkan processes, five prepared
arms through K=262144, 2160 cases and 19440 complete paired phase comparisons.
Pinned FLAT/Rust source, unprivileged execution, raw logs, hashes and an independent
Rust coverage verifier are retained. This is correctness only: zero timing
samples and zero accepted performance rows; Dell and Thor remain separate.

## Native Dell canonical end-to-end timing — 2026-10-07

The [native Dell report](https://github.com/Memorithm/flat-lab/blob/main/docs/research/PVP_CANONICAL_E2E_DELL_20261007.md) retains ten exact fresh release-profile RTX 4060/Vulkan processes,
14,400 measured intervals and 72,000 complete comparisons with zero wrong words.
The 360 paired process-median ratios range from 1.402556 to 15.764191;
36/36 endpoints have all ten medians above 1.05; 14 individual slower pairs are retained.
Other visible device users, observation gaps and missing independent sampling review leave performance admission at zero.
The synthetic timing diagnostic is complete; next is the SML-owned activation-plus-query ANF-bank task study.
Dell/Thor remain separate; no model-quality, default-routing or mandatory external-runtime promotion.
