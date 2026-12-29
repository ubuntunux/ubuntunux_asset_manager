//! Layer 3 asset & shader cooking pipeline (`engine_pipeline`).
//!
//! - `asset_db`: BLAKE3 content-addressed manifest, Ed25519 signing, reverse DAG & rollback (`Phase 1-A`)
//! - `cook_tex`: PBR audit, ORM packer & Mip-Tail-First BCn/RGBA8 DDS cooker (`Phase 1-B`)
//! - `cook_audio`: Foley + SuperCollider `.scd` NRT hybrid `.bank`, telemetry & Ogg cooker (`Phase 1-B`)
//! - `cook_shd`: dual-frontend SPIR-V shader compilation & `spirq` reflection (`Phase 0-B`, `ADR-002`)

pub mod asset_db;
pub mod cook_3d;
pub mod cook_audio;
pub mod cook_shd;
pub mod cook_tex;

#[cfg(test)]
mod tests {
    use super::cook_shd::*;
    use std::fs;
    use std::path::PathBuf;

    fn repo_shaders_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../shaders")
    }

    #[test]
    fn dual_frontend_slang_and_glsl_compile_and_reflect() {
        let report = verify_dual_frontend_shaders(&repo_shaders_dir())
            .expect("both slangc and glslangValidator must compile and pass spirq reflection");
        assert_eq!(report.toolchain.slangc_version, PINNED_SLANG_VERSION);
        assert_eq!(report.slang_vertex.entry_point, "vs_main");
        assert_eq!(report.slang_fragment.entry_point, "fs_main");
        assert_eq!(report.slang_vertex.push_constant_bytes, 96);
        assert_eq!(report.slang_fragment.push_constant_bytes, 96);
        assert!(report.pipeline_diagnostics.is_empty());

        // Set 0, binding 0 must be UBO; fragment set 0, binding 1 must be CombinedImageSampler.
        assert!(
            report
                .slang_vertex
                .descriptors
                .iter()
                .any(|d| d.set == 0 && d.binding == 0)
        );
        assert!(
            report
                .slang_fragment
                .descriptors
                .iter()
                .any(|d| d.set == 0 && d.binding == 1)
        );

        assert_eq!(report.glsl_compute.push_constant_bytes, 16);
        assert_eq!(report.glsl_compute.descriptors.len(), 2);
    }

    #[test]
    fn oversized_push_constant_is_rejected_by_reflection() {
        let tmp_glsl = std::env::temp_dir().join(format!(
            "ubuntunux_pc_overflow_test_{}.comp",
            std::process::id()
        ));
        let src = r#"#version 450
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
layout(push_constant) uniform TooBig {
    mat4 a;
    mat4 b;
    vec4 c;
    vec4 d;
} pc;
void main() {
    float _x = pc.c.x + pc.d.y;
}
"#;
        fs::write(&tmp_glsl, src).unwrap();
        let res = compile_glsl(&tmp_glsl, Some(ShaderStage::Compute));
        let _ = fs::remove_file(&tmp_glsl);

        match res {
            Err(ShaderCookError::ValidationFailed { diagnostics, .. }) => {
                assert!(
                    diagnostics
                        .iter()
                        .any(|d| d.code == "SHADER_PUSH_CONSTANT_OVERFLOW"),
                    "expected SHADER_PUSH_CONSTANT_OVERFLOW, got {diagnostics:?}"
                );
            }
            other => panic!("expected ValidationFailed, got {other:?}"),
        }
    }

    #[test]
    fn phase3_shader_suite_compiles_and_reflects_all_modules() {
        let report = compile_phase3_shader_suite(&repo_shaders_dir())
            .expect("all Phase 3 Slang & GLSL shaders must compile and reflect");
        assert_eq!(report.shaders_compiled, 13);
        assert_eq!(report.slang_modules.len(), 8);
        assert_eq!(report.glsl_modules.len(), 5);
        assert!(report.max_push_constant_bytes <= MAX_PUSH_CONSTANT_BYTES);
        assert!(
            report.diagnostics.is_empty(),
            "unexpected shader link diagnostics: {:?}",
            report.diagnostics
        );
    }

    #[test]
    fn phase7b_shader_suite_compiles_and_reflects_all_14_modules() {
        let report = compile_phase7b_shader_suite(&repo_shaders_dir())
            .expect("all Phase 7-B Slang G-Buffer & Hi-Z GLSL shaders must compile and reflect");
        assert_eq!(report.shaders_compiled, 14);
        assert_eq!(report.slang_modules.len(), 12);
        assert_eq!(report.glsl_modules.len(), 2);
        assert!(report.max_push_constant_bytes <= MAX_PUSH_CONSTANT_BYTES);
        assert!(
            report.diagnostics.is_empty(),
            "unexpected Phase 7-B shader link diagnostics: {:?}",
            report.diagnostics
        );
    }

    #[test]
    fn phase7c_shader_suite_compiles_and_reflects_all_8_modules() {
        let report = compile_phase7c_shader_suite(&repo_shaders_dir())
            .expect("all Phase 7-C GLSL lighting compute shaders must compile and reflect");
        assert_eq!(report.shaders_compiled, 8);
        assert_eq!(report.glsl_modules.len(), 8);
        assert!(report.max_push_constant_bytes <= MAX_PUSH_CONSTANT_BYTES);
        assert!(
            report.diagnostics.is_empty(),
            "unexpected Phase 7-C shader diagnostics: {:?}",
            report.diagnostics
        );
    }

    #[test]
    fn phase7d_shader_suite_compiles_and_reflects_all_11_modules() {
        let report = compile_phase7d_shader_suite(&repo_shaders_dir())
            .expect("all Phase 7-D Atmosphere/Fog/Ocean/Water/FX shaders must compile and reflect");
        assert_eq!(report.shaders_compiled, 11);
        assert_eq!(report.slang_modules.len(), 4);
        assert_eq!(report.glsl_modules.len(), 7);
        assert!(report.max_push_constant_bytes <= MAX_PUSH_CONSTANT_BYTES);
        assert!(
            report.diagnostics.is_empty(),
            "unexpected Phase 7-D shader diagnostics: {:?}",
            report.diagnostics
        );
    }

    #[test]
    fn phase7e_shader_suite_compiles_and_reflects_all_10_modules() {
        let report = compile_phase7e_shader_suite(&repo_shaders_dir())
            .expect("all Phase 7-E TAAU+RCAS & Post-FX GLSL shaders must compile and reflect");
        assert_eq!(report.shaders_compiled, 10);
        assert_eq!(report.glsl_modules.len(), 10);
        assert!(report.max_push_constant_bytes <= MAX_PUSH_CONSTANT_BYTES);
        assert!(
            report.diagnostics.is_empty(),
            "unexpected Phase 7-E shader diagnostics: {:?}",
            report.diagnostics
        );
    }

    #[test]
    fn phase7f_shader_suite_compiles_and_reflects_all_4_modules() {
        let report = compile_phase7f_shader_suite(&repo_shaders_dir())
            .expect("all Phase 7-F native 1.0x overlay Slang shaders must compile and reflect");
        assert_eq!(report.shaders_compiled, 4);
        assert_eq!(report.slang_modules.len(), 4);
        assert!(report.max_push_constant_bytes <= MAX_PUSH_CONSTANT_BYTES);
        assert!(
            report.diagnostics.is_empty(),
            "unexpected Phase 7-F shader diagnostics: {:?}",
            report.diagnostics
        );
    }

    #[test]
    fn cook_3d_lod_hlod_and_octahedral_impostor_bake() {
        use super::cook_3d::*;
        // Build a 10x10 height grid mesh (200 triangles, 121 vertices).
        let n = 10usize;
        let mut pos = Vec::new();
        let mut nrm = Vec::new();
        let mut uv = Vec::new();
        let mut idx = Vec::new();
        for z in 0..=n {
            for x in 0..=n {
                let fx = x as f32 * 0.5;
                let fz = z as f32 * 0.5;
                let fy = (fx * 0.9).sin() * (fz * 0.9).cos() * 0.4;
                pos.push([fx, fy, fz]);
                nrm.push([0.0, 1.0, 0.0]);
                uv.push([x as f32 / n as f32, z as f32 / n as f32]);
            }
        }
        for z in 0..n {
            for x in 0..n {
                let a = (z * (n + 1) + x) as u32;
                let b = a + 1;
                let c = a + (n + 1) as u32;
                let d = c + 1;
                idx.extend_from_slice(&[a, c, b, b, c, d]);
            }
        }

        let chain = bake_seam_locked_lod_chain("terrain_patch", &pos, &nrm, &uv, &idx).unwrap();
        assert_eq!(chain.levels.len(), 4);
        assert!(chain.levels[0].triangle_count > chain.levels[1].triangle_count);
        assert!(chain.levels[1].triangle_count > chain.levels[2].triangle_count);
        assert!(chain.levels[2].triangle_count > chain.levels[3].triangle_count);
        assert!(chain.levels[1].seam_vertices_preserved >= 36);

        let hlod = bake_cell_hlod(
            "cell_0_0",
            &[
                HlodInputMesh {
                    offset: [0.0, 0.0, 0.0],
                    positions: pos.clone(),
                    normals: nrm.clone(),
                    uvs: uv.clone(),
                    indices: idx.clone(),
                },
                HlodInputMesh {
                    offset: [8.0, 0.0, 0.0],
                    positions: pos.clone(),
                    normals: nrm.clone(),
                    uvs: uv.clone(),
                    indices: idx,
                },
            ],
        )
        .unwrap();
        assert_eq!(hlod.source_mesh_count, 2);
        assert_eq!(hlod.draw_calls_after, 1);
        assert_eq!(hlod.triangle_count, 400);

        let imp = bake_octahedral_impostor("birch_proxy", &pos, &nrm, 4, 16).unwrap();
        assert_eq!(imp.atlas_width, 64);
        assert_eq!(imp.atlas_height, 64);
        assert!(imp.coverage_ratio > 0.0);
        assert_eq!(imp.atlas_rgba8.len(), 64 * 64 * 4);
    }

    #[test]
    fn phase9b_fx_shader_suite_compiles_and_reflects() {
        let report = compile_phase9b_shader_suite(&repo_shaders_dir())
            .expect("Phase 9-B particle_sim.comp and fx_translucent.slang must compile");
        assert_eq!(report.shaders_compiled, 3);
        assert_eq!(report.slang_modules.len(), 2);
        assert_eq!(report.glsl_modules.len(), 1);
        assert!(report.max_push_constant_bytes <= MAX_PUSH_CONSTANT_BYTES);
        assert!(
            report.diagnostics.is_empty(),
            "unexpected Phase 9-B shader diagnostics: {:?}",
            report.diagnostics
        );
    }

    #[test]
    fn ultra_renderer_shader_suite_compiles_and_reflects() {
        let _ = compile_ultra_renderer_extras(&repo_shaders_dir())
            .expect("all Ultra Slang & GLSL shaders must compile and reflect");
        let _ = compile_full_graphics_extras(&repo_shaders_dir())
            .expect("deferred_lighting_hdr & atmo_deferred_composite must compile");
    }
}
