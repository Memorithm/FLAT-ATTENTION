# Research split: FLAT-ATTENTION core and `flat-lab`

FLAT-ATTENTION is being narrowed to its qualified engine: `api::v1`, the
scalar oracles, qualified WGPU kernels, resident/paged KV, kernel IR and
autotuning. Research modules, candidate crates and their evidence move to the
private `Memorithm/flat-lab` workspace, which depends on an exact FLAT
revision.

## Sequence

1. **Support API and DA-LUC contract** (PR #433, merged).
   `flat_attention::support` exposes the internal helpers research code uses
   ([`SUPPORT_API.md`](SUPPORT_API.md)). The DA-LUC view contract moves to the
   dependency-free `crates/flat-da-luc-contract`; the historic path
   `flat_attention::api::research_da_luc` is an unchanged re-export, so NNIS
   DAL0–DAL2 bindings keep working.
2. **`flat-lab` import** ([flat-lab PR #3](https://github.com/Memorithm/flat-lab/pull/3)). Research modules, the research and candidate crates,
   their tests, examples, workflows and `docs/research/` are copied to
   `flat-lab`, which must be green on its own CI first.
3. **Removal here (0.2.0).** `api::research_*` (except the
   `api::research_da_luc` contract re-export), `api::bkv*`, `api::boolean_*`,
   the PVP modules, the nonlocal research exports, their shaders, tests,
   examples, workflows, research crates and `docs/research/` are removed from
   this repository. Use `flat_research::<same module name>` from `flat-lab`.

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
