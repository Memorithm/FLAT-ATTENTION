# Workspace crates

This directory holds supporting packages for FLAT-ATTENTION. The reusable public
contract lives in the root `flat-attention` crate (`src/`, `flat_attention::api::v1`).
Nothing in `crates/` is a silent replacement for that contract.
Presence in this table is documentation, not default routing and not a
performance claim.

`cargo test --test crate_inventory` fails if a package directory with
`Cargo.toml` is missing from this README.

## Production-adjacent / reusable building blocks

| Crate | Role |
|-------|------|
| `epg-core` | Runtime-neutral Elastic Positional Geometry types. No attention, cache, or GPU code. |
| `flat-epg-reference` | Deterministic CPU oracle fusing hybrid SO(2)/SO(4) rotations into grouped attention. |
| `flat-epg-wgpu` | Correctness-first WGPU qualification path for EPG. |
| `flat-elastic-kernel` | Host-side Elastic/FLAT planning surface used by SciRust opt-in features. |
| `flat-da-luc-contract` | Dependency-free versioned DA-LUC compressed-KV view contract (schema v1); re-exported as `flat_attention::api::research_da_luc` and consumed by NNIS DAL adapters. |

## Research and candidate crates

Qualification candidates (`flat-ada-a1-candidate`, `flat-ada-graduation`,
`flat-epg-q4-candidate`, `flat-da-luc-tier-qualification`), the
`flat-semantic*` research stack and `flat-algebraic-attention` moved to the
`flat-lab` workspace (`https://github.com/Memorithm/flat-lab`), which builds
against an exact FLAT-ATTENTION revision. See
[`../docs/RESEARCH_SPLIT.md`](../docs/RESEARCH_SPLIT.md).
