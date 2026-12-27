use crate::cook_shd::ShaderCookError;
use core_schema::{Diagnostic, Severity};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use spirq::prelude::*;
use spirq::ty::MatrixAxisOrder;
use std::collections::BTreeMap;

/// Maximum guaranteed Vulkan push constant block size across desktop/mobile GPUs.
pub const MAX_PUSH_CONSTANT_BYTES: u32 = 128;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct DescriptorBindingInfo {
    pub set: u32,
    pub binding: u32,
    pub descriptor_type: String,
    pub name: String,
    pub count: u32,
    pub byte_size: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct StructMemberLayout {
    pub name: String,
    pub offset: u32,
    pub byte_size: u32,
    pub type_desc: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct InterfaceVarInfo {
    pub location: u32,
    pub component: u32,
    pub name: String,
    pub type_desc: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ShaderReflection {
    pub entry_point: String,
    pub execution_model: String,
    pub push_constant_bytes: u32,
    pub push_constant_members: Vec<StructMemberLayout>,
    pub descriptors: Vec<DescriptorBindingInfo>,
    pub inputs: Vec<InterfaceVarInfo>,
    pub outputs: Vec<InterfaceVarInfo>,
    pub diagnostics: Vec<Diagnostic>,
}

fn format_type(ty: &Type) -> String {
    match ty {
        Type::Scalar(s) => format!("{s:?}"),
        Type::Vector(v) => format!("vec{}<{:?}>", v.nscalar, v.scalar_ty),
        Type::Matrix(m) => format!(
            "mat{}x{}<{:?}>",
            m.nvector, m.vector_ty.nscalar, m.vector_ty.scalar_ty
        ),
        Type::Image(img) => format!("Image({:?})", img.dim),
        Type::Sampler(_) => "Sampler".to_owned(),
        Type::SampledImage(simg) => format!("SampledImage({:?})", simg.dim),
        Type::Array(arr) => format!(
            "Array[{:?}]<{}>",
            arr.nelement,
            format_type(&arr.element_ty)
        ),
        Type::Struct(st) => st.name.clone().unwrap_or_else(|| "struct".to_owned()),
        other => format!("{other:?}"),
    }
}

fn check_mat3_alignment(
    ty: &Type,
    context_name: &str,
    source_label: &str,
    diagnostics: &mut Vec<Diagnostic>,
) {
    match ty {
        Type::Matrix(mat) => {
            if mat.vector_ty.nscalar == 3 {
                let stride = mat.stride.unwrap_or(0) as u32;
                let col_order = matches!(mat.axis_order, Some(MatrixAxisOrder::ColumnMajor));
                if col_order && (stride < 16 || !stride.is_multiple_of(16)) {
                    diagnostics.push(Diagnostic::error(
                        "SHADER_MAT3_ALIGNMENT_ERROR",
                        format!("{source_label}:{context_name}"),
                        format!(
                            "column-major mat3 has non-16B stride ({stride} bytes); risk of std140/push-constant mismatch"
                        ),
                        "Replace mat3 with mat3x4/float4x4 or pad each column to 16 bytes.",
                    ));
                }
            }
        }
        Type::Struct(st) => {
            for member in &st.members {
                let m_name = member.name.as_deref().unwrap_or("<anon>");
                let path = format!("{context_name}.{m_name}");
                if let Type::Matrix(mat) = &member.ty
                    && mat.vector_ty.nscalar == 3
                {
                    let offset = member.offset.unwrap_or(0) as u32;
                    if !offset.is_multiple_of(16) {
                        diagnostics.push(Diagnostic::error(
                            "SHADER_MAT3_ALIGNMENT_ERROR",
                            format!("{source_label}:{path}"),
                            format!(
                                "mat3 member starts at unaligned offset {offset} (must be 16-byte aligned)"
                            ),
                            "Insert padding before the mat3 field or promote to float4x4.",
                        ));
                    }
                }
                check_mat3_alignment(&member.ty, &path, source_label, diagnostics);
            }
        }
        Type::Array(arr) => {
            check_mat3_alignment(&arr.element_ty, context_name, source_label, diagnostics);
        }
        _ => {}
    }
}

fn collect_struct_members(ty: &Type) -> Vec<StructMemberLayout> {
    let Type::Struct(st) = ty else {
        return Vec::new();
    };
    st.members
        .iter()
        .map(|member| StructMemberLayout {
            name: member.name.clone().unwrap_or_else(|| "<anon>".to_owned()),
            offset: member.offset.unwrap_or(0) as u32,
            byte_size: member.ty.nbyte().unwrap_or(0) as u32,
            type_desc: format_type(&member.ty),
        })
        .collect()
}

/// Reflects a SPIR-V word slice with `spirq` and enforces engine invariants:
/// - PushConstant block `<= 128` bytes
/// - `mat3` 16-byte column stride and member offset alignment
/// - No conflicting descriptor types at the same `(set, binding)`
pub fn reflect_and_validate_spirv(
    words: &[u32],
    source_label: &str,
) -> Result<ShaderReflection, ShaderCookError> {
    let entries = ReflectConfig::new()
        .spv(words)
        .combine_img_samplers(true)
        .ref_all_rscs(true)
        .reflect()
        .map_err(|err| ShaderCookError::ReflectionFailed {
            path: source_label.to_owned(),
            reason: err.to_string(),
        })?;

    let entry = entries
        .into_iter()
        .next()
        .ok_or_else(|| ShaderCookError::ReflectionFailed {
            path: source_label.to_owned(),
            reason: "SPIR-V module contains no entry points".to_owned(),
        })?;

    let mut push_constant_bytes: u32 = 0;
    let mut push_constant_members = Vec::new();
    let mut descriptors = Vec::new();
    let mut desc_map: BTreeMap<(u32, u32), String> = BTreeMap::new();
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    let mut diagnostics = Vec::new();

    for var in &entry.vars {
        match var {
            Variable::PushConstant { name, ty } => {
                let bytes = ty.nbyte().unwrap_or(0) as u32;
                push_constant_bytes = push_constant_bytes.max(bytes);
                let label = name.as_deref().unwrap_or("push_constants");
                push_constant_members.extend(collect_struct_members(ty));
                check_mat3_alignment(ty, label, source_label, &mut diagnostics);
                if bytes > MAX_PUSH_CONSTANT_BYTES {
                    diagnostics.push(Diagnostic::error(
                        "SHADER_PUSH_CONSTANT_OVERFLOW",
                        format!("{source_label}:{label}"),
                        format!(
                            "push constant size {bytes}B exceeds limit of {MAX_PUSH_CONSTANT_BYTES}B"
                        ),
                        "Move per-frame or large data into a uniform/storage buffer.",
                    ));
                }
            }
            Variable::Descriptor {
                name,
                desc_bind,
                desc_ty,
                ty,
                nbind,
                ..
            } => {
                let set = desc_bind.set();
                let binding = desc_bind.bind();
                let desc_type_str = format!("{desc_ty:?}");
                let label = name.clone().unwrap_or_else(|| format!("s{set}_b{binding}"));
                if let Some(prev) = desc_map.insert((set, binding), desc_type_str.clone())
                    && prev != desc_type_str
                {
                    diagnostics.push(Diagnostic::error(
                        "SHADER_DESCRIPTOR_CONFLICT",
                        format!("{source_label}:set={set},binding={binding}"),
                        format!(
                            "conflicting descriptor types '{prev}' vs '{desc_type_str}' at same slot"
                        ),
                        "Assign unique (set, binding) indices for incompatible descriptors.",
                    ));
                }
                check_mat3_alignment(ty, &label, source_label, &mut diagnostics);
                descriptors.push(DescriptorBindingInfo {
                    set,
                    binding,
                    descriptor_type: desc_type_str,
                    name: label,
                    count: *nbind,
                    byte_size: ty.nbyte().map(|b| b as u32),
                });
            }
            Variable::Input { name, location, ty } => {
                inputs.push(InterfaceVarInfo {
                    location: location.loc(),
                    component: location.comp(),
                    name: name.clone().unwrap_or_default(),
                    type_desc: format_type(ty),
                });
            }
            Variable::Output { name, location, ty } => {
                outputs.push(InterfaceVarInfo {
                    location: location.loc(),
                    component: location.comp(),
                    name: name.clone().unwrap_or_default(),
                    type_desc: format_type(ty),
                });
            }
            Variable::SpecConstant { .. } => {}
        }
    }

    descriptors.sort_by_key(|d| (d.set, d.binding));
    inputs.sort_by_key(|i| (i.location, i.component));
    outputs.sort_by_key(|o| (o.location, o.component));

    if diagnostics.iter().any(|d| d.severity == Severity::Error) {
        return Err(ShaderCookError::ValidationFailed {
            path: source_label.to_owned(),
            diagnostics,
        });
    }

    Ok(ShaderReflection {
        entry_point: entry.name,
        execution_model: format!("{:?}", entry.exec_model),
        push_constant_bytes,
        push_constant_members,
        descriptors,
        inputs,
        outputs,
        diagnostics,
    })
}

/// Validates compatibility between vertex and fragment stage descriptor tables
/// and combined push constant budget.
pub fn validate_graphics_pipeline_bindings(
    vs: &ShaderReflection,
    fs: &ShaderReflection,
) -> Vec<Diagnostic> {
    let mut diagnostics = Vec::new();
    let max_pc = vs.push_constant_bytes.max(fs.push_constant_bytes);
    if max_pc > MAX_PUSH_CONSTANT_BYTES {
        diagnostics.push(Diagnostic::error(
            "SHADER_PUSH_CONSTANT_OVERFLOW",
            "graphics_pipeline",
            format!("combined push constant size {max_pc}B exceeds {MAX_PUSH_CONSTANT_BYTES}B"),
            "Reduce push constant block size or promote fields to a UBO.",
        ));
    }

    let mut slots: BTreeMap<(u32, u32), &str> = BTreeMap::new();
    for d in &vs.descriptors {
        slots.insert((d.set, d.binding), &d.descriptor_type);
    }
    for d in &fs.descriptors {
        if let Some(vs_ty) = slots.get(&(d.set, d.binding))
            && *vs_ty != d.descriptor_type
        {
            diagnostics.push(Diagnostic::error(
                "SHADER_DESCRIPTOR_CONFLICT",
                format!("set={},binding={}", d.set, d.binding),
                format!(
                    "vertex stage uses '{}' but fragment stage uses '{}'",
                    vs_ty, d.descriptor_type
                ),
                "Align descriptor types across all stages sharing a (set, binding) slot.",
            ));
        }
    }
    diagnostics
}
