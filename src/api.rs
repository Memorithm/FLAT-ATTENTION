//! Backend-neutral reusable API contract.
//!
//! `api::v1` is intentionally independent of WGPU. It describes logical
//! attention geometry, configuration and ownership without exposing backend
//! handles. Backend adapters may consume the resident form with their own buffer
//! type while preserving the same validated contract.

/// M13B.1 canonical bit-packed Boolean block-admission mask.
#[path = "boolean_attention_mask.rs"]
pub mod boolean_attention_mask;

/// M13B.2 canonical Boolean Q/K signatures and exact Hamming admission rule.
#[path = "boolean_attention_signature.rs"]
pub mod boolean_attention_signature;

/// M13B.3 Boolean-only WGPU router. It has no numerical K/V binding so routing
/// can be encoded before numerical K/V staging.
#[cfg(feature = "wgpu")]
#[path = "wgpu_boolean_router.rs"]
pub mod wgpu_boolean_router;

/// M13B.5 research-only Boolean KV page-signature/index contract.
///
/// This surface owns compact Boolean metadata and deterministic search only.
/// Numerical K/V remains authoritative and no performance or quality claim is
/// implied by exposing the contract.
#[path = "boolean_kv.rs"]
pub mod boolean_kv;

/// M13B.5 research-only handoff from Boolean page admission to authoritative
/// paged numerical K/V.
///
/// The returned metadata preserves original logical page identity and reports
/// exact logical/storage accounting. It does not itself stage K/V or authorize
/// production routing.
#[path = "boolean_kv_paged_selection.rs"]
pub mod boolean_kv_paged_selection;

/// BKV-K5 selection-only matched-density controls for fair router comparisons.
///
/// These controls choose logical page IDs only. They do not execute numerical
/// attention or infer traffic, latency, quality, residency, or speedup.
#[path = "bkv5_matched_density_baselines.rs"]
pub mod bkv5_matched_density_baselines;

/// BKV-K6 research-only target-page recall/FNR evidence.
///
/// The caller supplies an independently declared dense-reference target set.
/// This surface records exact selection quality counts but does not define a
/// quality threshold, infer model quality, or authorize promotion.
#[path = "bkv6_selection_quality.rs"]
pub mod bkv6_selection_quality;

/// BKV-5 research-only CPU/GPU cooperation handoff semantics.
///
/// This validates one already-computed Boolean selection against first-token
/// readiness and explicit bounded backpressure. It does not implement a generic
/// scheduler, queue, GPU submission path, or performance policy.
#[path = "bkv5_cooperative_selection_handoff.rs"]
pub mod bkv5_cooperative_selection_handoff;

/// BKV-5 research-only bounded cooperative timing-trace semantics.
///
/// This validates caller-observed monotonic intervals for one qualified handoff
/// and optional next-Boolean production. It owns no clock, scheduler, queue, or
/// performance verdict and cannot by itself establish physical overlap.
#[path = "bkv5_cooperative_trace.rs"]
pub mod bkv5_cooperative_trace;

/// M13B.4 research-only prefill/first-decode readiness contract.
///
/// This validates that numerical K/V and Boolean routing metadata cover the
/// same committed prefix before first-token consumption. It does not claim
/// scheduling overlap or performance.
#[path = "research_boolean_overlap.rs"]
pub mod research_boolean_overlap;

/// Research-only structural candidate routing and scalar masked-attention oracles.
///
/// FA-V888-1 owns only canonical per-query candidate metadata, explicit causal
/// intersection, exact host accounting, and dense-masked versus sparse
/// numerical equivalence. It contains no BANC data and is not part of `v1`.
#[path = "research_structural_routing.rs"]
pub mod research_structural_routing;

/** MAA-14d Gate-A exact u32 device representation for structural candidates.
 *
 * This surface preserves canonical per-query key identity before any WGPU
 * shader implementation. It is research-only and carries no timing claim.
 */
#[path = "research_structural_device.rs"]
pub mod research_structural_device;

/** MAA-14d Gate-A2 correctness-first WGPU sparse structural carrier.
 *
 * Consumes the exact Gate-A1 u32 CSR candidate identity. Research-only:
 * device parity must pass before any timing evidence is admissible.
 */
#[cfg(feature = "wgpu")]
#[path = "research_structural_wgpu.rs"]
pub mod research_structural_wgpu;

/// MAA-15a research-only cross-layer reuse identity contract.
///
/// Validates explicit Full/Reindex/Reuse requests against source representation,
/// epoch, geometry, causal domain, and optional candidate identity. It owns no
/// numerical execution or performance policy.
#[path = "research_cross_layer_reuse.rs"]
pub mod research_cross_layer_reuse;

/// MAA-14a research-only monotonic adaptive-repair transport.
///
/// This surface widens already-qualified structural candidate sets according to
/// a frozen per-row schedule. The repair trigger/confidence policy is deliberately
/// external and no timing or production-routing claim is implied.
#[path = "research_adaptive_repair.rs"]
pub mod research_adaptive_repair;

/// Research-only structured-history attention contract and scalar oracle.
///
/// Kept outside `v1` so the production reusable API and its defaults remain
/// unchanged while experimental semantics are qualified independently.
#[path = "research_nonlocal.rs"]
pub mod research_nonlocal;

/// Research-only DA-LUC compressed-KV view contract.
///
/// Kept outside `v1`; this is representation metadata and validation only, not
/// a promoted reusable runtime path or performance claim. The schema itself
/// lives in the dependency-free `flat-da-luc-contract` crate.
pub use flat_da_luc_contract as research_da_luc;

/// Research-only deterministic DA-LUC host representation oracle.
///
/// FDAL1 encodes/decodes the FDAL0 contract and accounts exact owned storage.
/// It remains outside `v1` and does not promote a runtime or GPU path.
#[path = "research_da_luc_oracle.rs"]
pub mod research_da_luc_oracle;

/// Research-only FDAL6 binding from deterministic
/// [`crate::api::research_da_luc_oracle::tiering::DalucTierRoutingPlan`] values
/// to an observed [`crate::paged_kv::WgpuPagedKvStateObservation`] topology.
/// Metadata/evidence only; no payload movement.
#[cfg(feature = "wgpu")]
#[path = "research_da_luc_paged_binding.rs"]
pub mod research_da_luc_paged_binding;

/// Research-only cache-instance-scoped companion for FDAL6 paged bindings.
///
/// Adds exact [`crate::paged_kv::WgpuPagedKvCache`] instance/lineage provenance
/// without turning the portable metadata observation into a global cache ID or
/// making any K/V payload-identity claim.
#[cfg(feature = "wgpu")]
#[path = "research_da_luc_paged_cache_binding.rs"]
pub mod research_da_luc_paged_cache_binding;

/// Explicit WGPU-facing reusable state that is intentionally outside the
/// backend-neutral `v1` namespace.
#[cfg(feature = "wgpu")]
pub mod wgpu {
    pub use crate::wgpu_forward_grouped::PreparedGroupedForward;
}

pub mod v1 {
    use core::fmt;

    use crate::{AsymmetricGroupedAttentionShape, FlatAttentionConfig};

    /// Version of the backend-neutral API namespace.
    pub const API_VERSION: u16 = 1;

    /// Backend-neutral native GQA/MQA geometry.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct AttentionShape {
        /// Independent attention problems executed in parallel.
        pub batch: usize,
        /// Query heads per problem; must be an exact multiple of kv_heads.
        pub q_heads: usize,
        /// Physical K/V heads (GQA/MQA native, never expanded).
        pub kv_heads: usize,
        /// Query tokens per problem (decode uses 1).
        pub query_len: usize,
        /// Key/value tokens per problem; may differ from query_len.
        pub kv_len: usize,
        /// Feature width of every head row.
        pub head_dim: usize,
        /// Absolute causal position of query token zero.
        pub query_position_offset: usize,
    }

    impl AttentionShape {
        pub fn validate(self) -> Result<(), ApiError> {
            if self.batch == 0
                || self.q_heads == 0
                || self.kv_heads == 0
                || self.query_len == 0
                || self.kv_len == 0
                || self.head_dim == 0
            {
                return Err(ApiError::ZeroDimension);
            }
            if !self.q_heads.is_multiple_of(self.kv_heads) {
                return Err(ApiError::InvalidHeadGrouping {
                    q_heads: self.q_heads,
                    kv_heads: self.kv_heads,
                });
            }
            self.q_elements()?;
            self.kv_elements()?;
            self.lse_elements()?;
            self.query_position_offset
                .checked_add(self.query_len - 1)
                .ok_or(ApiError::PositionOverflow)?;
            Ok(())
        }

        pub fn q_elements(self) -> Result<usize, ApiError> {
            checked_product(&[self.batch, self.q_heads, self.query_len, self.head_dim])
        }

        pub fn kv_elements(self) -> Result<usize, ApiError> {
            checked_product(&[self.batch, self.kv_heads, self.kv_len, self.head_dim])
        }

        pub fn lse_elements(self) -> Result<usize, ApiError> {
            checked_product(&[self.batch, self.q_heads, self.query_len])
        }

        pub fn group_size(self) -> Result<usize, ApiError> {
            self.validate()?;
            Ok(self.q_heads / self.kv_heads)
        }

        pub fn to_core_shape(self) -> Result<AsymmetricGroupedAttentionShape, ApiError> {
            self.validate()?;
            Ok(AsymmetricGroupedAttentionShape {
                batch: self.batch,
                q_heads: self.q_heads,
                kv_heads: self.kv_heads,
                query_len: self.query_len,
                kv_len: self.kv_len,
                head_dim: self.head_dim,
                query_position_offset: self.query_position_offset,
            })
        }
    }

    /// Backend-neutral execution configuration.
    #[derive(Debug, Clone, Copy, PartialEq, Default)]
    pub struct AttentionConfig {
        /// Apply autoregressive masking (key_position > query_position).
        pub causal: bool,
        /// Optional score multiplier; defaults to 1/sqrt(head_dim).
        pub softmax_scale: Option<f32>,
    }

    impl AttentionConfig {
        pub fn validate(self, head_dim: usize) -> Result<(), ApiError> {
            if head_dim == 0 {
                return Err(ApiError::ZeroDimension);
            }
            let scale = self
                .softmax_scale
                .unwrap_or_else(|| 1.0 / (head_dim as f32).sqrt());
            if !scale.is_finite() || scale <= 0.0 {
                return Err(ApiError::InvalidScale(scale));
            }
            Ok(())
        }

        pub fn to_core_config(self) -> FlatAttentionConfig {
            FlatAttentionConfig {
                causal: self.causal,
                softmax_scale: self.softmax_scale,
            }
        }
    }

    /// Borrowed host-memory request. No allocation or copy is implied.
    #[derive(Debug, Clone, Copy)]
    pub struct BorrowedAttentionRequest<'a> {
        pub shape: AttentionShape,
        pub config: AttentionConfig,
        pub q: &'a [f32],
        pub k: &'a [f32],
        pub v: &'a [f32],
    }

    impl BorrowedAttentionRequest<'_> {
        pub fn validate(self) -> Result<(), ApiError> {
            self.shape.validate()?;
            self.config.validate(self.shape.head_dim)?;
            validate_len("Q", self.q.len(), self.shape.q_elements()?)?;
            validate_len("K", self.k.len(), self.shape.kv_elements()?)?;
            validate_len("V", self.v.len(), self.shape.kv_elements()?)?;
            validate_finite("Q", self.q)?;
            validate_finite("K", self.k)?;
            validate_finite("V", self.v)?;
            Ok(())
        }

        pub fn to_owned(self) -> Result<OwnedAttentionRequest, ApiError> {
            self.validate()?;
            Ok(OwnedAttentionRequest {
                shape: self.shape,
                config: self.config,
                q: self.q.to_vec(),
                k: self.k.to_vec(),
                v: self.v.to_vec(),
            })
        }
    }

    /// Owned host-memory request for reusable standalone callers.
    #[derive(Debug, Clone, PartialEq)]
    pub struct OwnedAttentionRequest {
        pub shape: AttentionShape,
        pub config: AttentionConfig,
        pub q: Vec<f32>,
        pub k: Vec<f32>,
        pub v: Vec<f32>,
    }

    impl OwnedAttentionRequest {
        pub fn validate(&self) -> Result<(), ApiError> {
            self.as_borrowed().validate()
        }

        pub fn as_borrowed(&self) -> BorrowedAttentionRequest<'_> {
            BorrowedAttentionRequest {
                shape: self.shape,
                config: self.config,
                q: &self.q,
                k: &self.k,
                v: &self.v,
            }
        }
    }

    /// Backend-neutral resident request. `B` is owned by the embedding runtime;
    /// FLAT does not prescribe a device-buffer implementation at this layer.
    #[derive(Debug, Clone, Copy)]
    pub struct ResidentAttentionRequest<'a, B> {
        pub shape: AttentionShape,
        pub config: AttentionConfig,
        pub q: &'a B,
        pub k: &'a B,
        pub v: &'a B,
    }

    impl<B> ResidentAttentionRequest<'_, B> {
        /// Validate all backend-independent invariants. Buffer byte-size and
        /// ownership checks remain the responsibility of the concrete adapter.
        pub fn validate_contract(&self) -> Result<(), ApiError> {
            self.shape.validate()?;
            self.config.validate(self.shape.head_dim)
        }
    }

    /// Explicit reusable-API errors. No backend fallback is implied by an error.
    #[derive(Debug, Clone, PartialEq)]
    #[non_exhaustive]
    pub enum ApiError {
        ZeroDimension,
        ShapeOverflow,
        PositionOverflow,
        InvalidHeadGrouping {
            q_heads: usize,
            kv_heads: usize,
        },
        InvalidScale(f32),
        LengthMismatch {
            tensor: &'static str,
            actual: usize,
            expected: usize,
        },
        NonFiniteInput {
            tensor: &'static str,
            index: usize,
        },
    }

    impl fmt::Display for ApiError {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            match self {
                Self::ZeroDimension => write!(f, "attention dimensions must be non-zero"),
                Self::ShapeOverflow => write!(f, "attention shape overflows usize"),
                Self::PositionOverflow => write!(f, "query position range overflows usize"),
                Self::InvalidHeadGrouping { q_heads, kv_heads } => write!(
                    f,
                    "q_heads ({q_heads}) must be exactly divisible by kv_heads ({kv_heads})"
                ),
                Self::InvalidScale(scale) => {
                    write!(f, "softmax scale must be finite and positive, got {scale}")
                }
                Self::LengthMismatch {
                    tensor,
                    actual,
                    expected,
                } => write!(
                    f,
                    "tensor {tensor} contains {actual} elements, expected {expected}"
                ),
                Self::NonFiniteInput { tensor, index } => write!(
                    f,
                    "tensor {tensor} contains a non-finite value at index {index}"
                ),
            }
        }
    }

    impl std::error::Error for ApiError {}

    fn checked_product(values: &[usize]) -> Result<usize, ApiError> {
        values
            .iter()
            .try_fold(1usize, |acc, &value| acc.checked_mul(value))
            .ok_or(ApiError::ShapeOverflow)
    }

    fn validate_len(tensor: &'static str, actual: usize, expected: usize) -> Result<(), ApiError> {
        if actual != expected {
            return Err(ApiError::LengthMismatch {
                tensor,
                actual,
                expected,
            });
        }
        Ok(())
    }

    fn validate_finite(tensor: &'static str, values: &[f32]) -> Result<(), ApiError> {
        if let Some(index) = values.iter().position(|value| !value.is_finite()) {
            return Err(ApiError::NonFiniteInput { tensor, index });
        }
        Ok(())
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn shape() -> AttentionShape {
            AttentionShape {
                batch: 1,
                q_heads: 4,
                kv_heads: 2,
                query_len: 3,
                kv_len: 5,
                head_dim: 8,
                query_position_offset: 2,
            }
        }

        #[test]
        fn validates_native_gqa_lengths_and_conversion() {
            let shape = shape();
            assert_eq!(shape.q_elements().unwrap(), 96);
            assert_eq!(shape.kv_elements().unwrap(), 80);
            assert_eq!(shape.lse_elements().unwrap(), 12);
            assert_eq!(shape.group_size().unwrap(), 2);
            let core = shape.to_core_shape().unwrap();
            assert_eq!(core.query_len, 3);
            assert_eq!(core.kv_len, 5);
            assert_eq!(core.query_position_offset, 2);
        }

        #[test]
        fn borrowed_and_owned_requests_preserve_contract() {
            let shape = shape();
            let q = vec![0.25; shape.q_elements().unwrap()];
            let k = vec![0.5; shape.kv_elements().unwrap()];
            let v = vec![0.75; shape.kv_elements().unwrap()];
            let borrowed = BorrowedAttentionRequest {
                shape,
                config: AttentionConfig {
                    causal: true,
                    softmax_scale: None,
                },
                q: &q,
                k: &k,
                v: &v,
            };
            borrowed.validate().unwrap();
            let owned = borrowed.to_owned().unwrap();
            owned.validate().unwrap();
            assert_eq!(owned.q, q);
            assert_eq!(owned.k, k);
            assert_eq!(owned.v, v);
        }

        #[test]
        fn resident_request_validates_without_touching_backend_handle() {
            let q = 1u8;
            let k = 2u8;
            let v = 3u8;
            let request = ResidentAttentionRequest {
                shape: shape(),
                config: AttentionConfig::default(),
                q: &q,
                k: &k,
                v: &v,
            };
            request.validate_contract().unwrap();
            assert_eq!((*request.q, *request.k, *request.v), (1, 2, 3));
        }

        #[test]
        fn rejects_invalid_grouping_and_non_finite_input() {
            let mut invalid = shape();
            invalid.q_heads = 3;
            assert_eq!(
                invalid.validate(),
                Err(ApiError::InvalidHeadGrouping {
                    q_heads: 3,
                    kv_heads: 2,
                })
            );

            let shape = shape();
            let mut q = vec![0.0; shape.q_elements().unwrap()];
            q[7] = f32::NAN;
            let k = vec![0.0; shape.kv_elements().unwrap()];
            let v = k.clone();
            let request = BorrowedAttentionRequest {
                shape,
                config: AttentionConfig::default(),
                q: &q,
                k: &k,
                v: &v,
            };
            assert_eq!(
                request.validate(),
                Err(ApiError::NonFiniteInput {
                    tensor: "Q",
                    index: 7,
                })
            );
        }
    }
}
