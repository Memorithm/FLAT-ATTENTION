# `flat_attention::support` — helpers for out-of-tree research crates

`flat_attention::support` exposes a few host-side primitives that FLAT uses
internally and that research code needs once it lives outside this
repository (the `flat-lab` workspace, see
[`docs/RESEARCH_SPLIT.md`](RESEARCH_SPLIT.md)).

| Item | Feature | Purpose |
|------|---------|---------|
| `support::fnv1a64` | none | Project-policy FNV-1a-64 structural fingerprint |
| `support::validate_input` | none | Host tensor length and finiteness check shared by reference entry points |
| `support::wgpu::{checked_u32, f32_bytes, encode_f32, decode_f32, DecodeF32Failure, encode_u32}` | `wgpu` | Host/device scalar encoding with overflow checks |
| `support::wgpu::{create_uniform_buffer_init, create_pipeline}` | `wgpu` | Uniform buffer creation and validated WGSL pipeline compilation |

Two methods became public for the same reason:

- `AsymmetricGroupedAttentionShape::validate` — documented shape validation;
- `KernelConfig::canonical_record` — `#[doc(hidden)]` fingerprint input.

## Stability

Nothing in `support` is covered by the `api::v1` policy in
[`API_SEMVER.md`](API_SEMVER.md). Items may change in any release; consumers
pin an exact FLAT revision. Production integrations use `api::v1` only.
