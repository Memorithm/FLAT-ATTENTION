# Workspace crate map

See [`crates/README.md`](../crates/README.md) for the authoritative short map of
every package under `crates/`.
`cargo test --test crate_inventory` fails if a `crates/*` package with
`Cargo.toml` is missing from that README.

Rules of thumb:

1. Start with the root crate and `flat_attention::api::v1`.
2. Research and qualification candidate crates live in the `flat-lab`
   workspace (see `RESEARCH_SPLIT.md`); nothing there is promoted unless a
   milestone document here says so.
3. EPG crates describe positional geometry identity, not a second attention API.
4. Inventory presence is documentation, not default routing and not a
   performance claim.
