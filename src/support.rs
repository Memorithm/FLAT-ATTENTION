//! Low-level helpers shared with out-of-tree research crates.
//!
//! Research code that left this repository (the `flat-lab` workspace) still
//! needs a few host-side primitives that FLAT uses internally. They are
//! exposed here instead of being duplicated, so a fix lands once.
//!
//! **Stability:** nothing in this module is covered by the `api::v1`
//! compatibility policy (`docs/API_SEMVER.md`). Items may change or disappear
//! in any release. Production consumers must use `api::v1`.

/// Project-policy FNV-1a-64 structural fingerprint.
///
/// Deterministic and non-cryptographic: a cache key and provenance
/// identifier, never authentication.
pub use crate::fingerprint::fnv1a64;

/// Host tensor validation used by every reference entry point: exact length
/// and finite elements, reported as [`crate::FlatAttentionError`].
pub fn validate_input(
    name: &'static str,
    data: &[f32],
    expected: usize,
) -> Result<(), crate::FlatAttentionError> {
    crate::validate_input(name, data, expected)
}

/// Shared WGPU host-side primitives (encode/decode, uniform buffers,
/// validated pipeline creation).
#[cfg(feature = "wgpu")]
pub mod wgpu {
    pub use crate::wgpu_internal::{
        checked_u32, create_pipeline, create_uniform_buffer_init, decode_f32, encode_f32,
        encode_u32, f32_bytes, DecodeF32Failure,
    };
}

#[cfg(test)]
mod tests {
    #[test]
    fn support_fingerprint_is_the_internal_policy_function() {
        assert_eq!(super::fnv1a64(b"foobar"), 0x85944171f73967e8);
    }
}
