# Research split: FLAT-ATTENTION core and `flat-lab`

FLAT-ATTENTION is being narrowed to its qualified engine: `api::v1`, the
scalar oracles, qualified WGPU kernels, resident/paged KV, kernel IR and
autotuning. Research modules, candidate crates and their evidence move to the
private `Memorithm/flat-lab` workspace, which depends on an exact FLAT
revision.

## Sequence

1. **This repository — support API and DA-LUC contract (done here).**
   `flat_attention::support` exposes the internal helpers research code uses
   ([`SUPPORT_API.md`](SUPPORT_API.md)). The DA-LUC view contract moves to the
   dependency-free `crates/flat-da-luc-contract`; the historic path
   `flat_attention::api::research_da_luc` is an unchanged re-export, so NNIS
   DAL0–DAL2 bindings keep working.
2. **`flat-lab` import.** Research modules, the research and candidate crates,
   their tests, examples, workflows and `docs/research/` are copied to
   `flat-lab`, which must be green on its own CI first.
3. **Deprecation here.** `api::research_*`, `api::bkv*`, `api::boolean_*` and
   the PVP modules are marked `#[deprecated]`, then removed in `0.2.0`.

## What stays

| Area | Stays in FLAT-ATTENTION |
|------|-------------------------|
| Public contract | `api::v1`, `benchmark_manifest`, `device_model`, numerical policy |
| Oracles | dense, grouped, asymmetric, RoPE, projection, bias, backward |
| GPU | qualified WGPU forward/decode/paged/backward backends and WGSL shaders |
| Codegen | `kernel_ir`, `kernel_wgsl`, `kernel_autotune`, `kernel_cache`, candidates, prefilter |
| Crates | `epg-core`, `flat-epg-reference`, `flat-epg-wgpu`, `flat-elastic-kernel`, `flat-da-luc-contract` |

No routing default, kernel promotion or performance claim changes as part of
this split.
