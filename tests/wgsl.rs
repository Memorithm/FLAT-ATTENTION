use flat_attention::{
    FLAT_DECODE_PAGED_U16_SHADOW_WGSL, FLAT_FWD_BF16_WGSL, FLAT_FWD_F16_WGSL,
    FLAT_FWD_GROUPED_ROPE_WGSL, FLAT_FWD_GROUPED_WGSL, FLAT_FWD_PROJECTION_ROPE_ASYMMETRIC_WGSL,
    FLAT_FWD_PROJECTION_ROPE_VARIABLE_WGSL, FLAT_FWD_PROJECTION_ROPE_WGSL, FLAT_FWD_SINGLE_WGSL,
    FLAT_FWD_SUBGROUP_WGSL, FLAT_FWD_WGSL,
};
use naga::valid::{Capabilities, ShaderStages, SubgroupOperationSet, ValidationFlags, Validator};

const FLAT_FWD_VEC4_WGSL: &str = include_str!("../shaders/flat_fwd_vec4.wgsl");
const FLAT_FWD_DOUBLE_BUFFER_WGSL: &str = include_str!("../shaders/flat_fwd_double_buffer.wgsl");

fn validate_shader_with_capabilities(name: &str, source: &str, capabilities: Capabilities) {
    let module = naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|err| panic!("{name} WGSL parse failed: {err:?}"));
    Validator::new(ValidationFlags::all(), capabilities)
        .validate(&module)
        .unwrap_or_else(|err| panic!("{name} WGSL validation failed: {err:?}"));
}

fn validate_shader(name: &str, source: &str) {
    validate_shader_with_capabilities(name, source, Capabilities::empty());
}

fn validate_subgroup_shader(name: &str, source: &str) {
    let module = naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|err| panic!("{name} WGSL parse failed: {err:?}"));
    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::SUBGROUP);
    validator
        .subgroup_stages(ShaderStages::COMPUTE)
        .subgroup_operations(SubgroupOperationSet::ARITHMETIC)
        .validate(&module)
        .unwrap_or_else(|err| panic!("{name} WGSL validation failed: {err:?}"));
}

#[test]
fn q4_fused_forward_shader_parses_and_validates() {
    validate_shader("Q4", FLAT_FWD_WGSL);
}

#[test]
fn grouped_q4_shader_parses_and_validates() {
    validate_shader("Q4 grouped", FLAT_FWD_GROUPED_WGSL);
}

#[test]
fn fused_rotary_grouped_q4_shader_parses_and_validates() {
    validate_shader("Q4 grouped RoPE", FLAT_FWD_GROUPED_ROPE_WGSL);
}

#[test]
fn projection_rotary_grouped_q4_shader_parses_and_validates() {
    validate_shader("Q4 projection RoPE", FLAT_FWD_PROJECTION_ROPE_WGSL);
}

#[test]
fn asymmetric_projection_rotary_grouped_q4_shader_parses_and_validates() {
    validate_shader(
        "Q4 asymmetric projection RoPE",
        FLAT_FWD_PROJECTION_ROPE_ASYMMETRIC_WGSL,
    );
}

#[test]
fn variable_projection_rotary_grouped_q4_shader_parses_and_validates() {
    validate_shader(
        "Q4 variable-length projection RoPE",
        FLAT_FWD_PROJECTION_ROPE_VARIABLE_WGSL,
    );
}

#[test]
fn vec4_q4_shader_parses_and_validates() {
    validate_shader("Q4 vec4", FLAT_FWD_VEC4_WGSL);
}

#[test]
fn double_buffer_q4_shader_parses_and_validates() {
    validate_shader("Q4 double-buffer", FLAT_FWD_DOUBLE_BUFFER_WGSL);
}

#[test]
fn packed_f16_q4_shader_validates_without_native_float16() {
    // Naga 31 treats the binary16 packing builtins as core WGSL. This
    // kernel stores packed pairs in u32 and computes in f32.
    validate_shader("Q4 packed f16", FLAT_FWD_F16_WGSL);
}

#[test]
fn native_float16_still_requires_explicit_capability() {
    let source = "enable f16; @compute @workgroup_size(1) fn main() { let x: f16 = 1.0h; }";
    let module = naga::front::wgsl::parse_str(source).expect("native f16 syntax");
    assert!(
        Validator::new(ValidationFlags::all(), Capabilities::empty())
            .validate(&module)
            .is_err(),
        "native f16 must not inherit the core packing-only behavior"
    );
    validate_shader_with_capabilities("native f16 control", source, Capabilities::SHADER_FLOAT16);
}

#[test]
fn bf16_q4_shader_validates_without_any_float16_capability() {
    // Unlike the packed-f16 kernel, bf16 decode/encode is pure integer and
    // bitcast work, so the shader must validate with an empty capability set.
    validate_shader_with_capabilities("Q4 bf16", FLAT_FWD_BF16_WGSL, Capabilities::empty());
}

#[test]
fn subgroup_q4_shader_parses_and_validates() {
    validate_subgroup_shader("Q4 subgroup", FLAT_FWD_SUBGROUP_WGSL);
}

#[test]
fn qualified_single_row_shader_parses_and_validates() {
    validate_shader("single-row", FLAT_FWD_SINGLE_WGSL);
}

#[test]
fn packed_u16_paged_decode_shadow_parses_and_validates() {
    validate_shader(
        "paged decode packed-u16 shadow",
        FLAT_DECODE_PAGED_U16_SHADOW_WGSL,
    );
}
