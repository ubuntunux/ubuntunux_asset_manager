use super::*;
use std::sync::atomic::{AtomicU64, Ordering};

fn tmp_dir(tag: &str) -> std::path::PathBuf {
    static N: AtomicU64 = AtomicU64::new(0);
    let k = N.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "ubuntunux_cook_tex_{tag}_{}_{k}",
        std::process::id()
    ))
}

#[test]
fn cooks_bc7_bc5_bc4_with_mip_tail_and_vram_savings() {
    let dir = tmp_dir("formats");
    let _ = fs::remove_dir_all(&dir);
    let (w, h) = (128u32, 128u32);
    let mut rgba = vec![0u8; (w * h * 4) as usize];
    for (i, px) in rgba.chunks_exact_mut(4).enumerate() {
        px[0] = ((i * 7) % 180 + 50) as u8;
        px[1] = ((i * 13) % 180 + 50) as u8;
        px[2] = ((i * 19) % 180 + 50) as u8;
        px[3] = 255;
    }

    let r7 = cook_rgba8_to_dds(
        &rgba,
        w,
        h,
        TextureUsage::Albedo,
        TextureCookFormat::Bc7,
        true,
        "test_albedo.png",
        &dir.join("albedo.dds"),
    )
    .unwrap();
    assert_eq!(r7.effective_format, TextureCookFormat::Bc7);
    assert!(r7.vram_savings_ratio > 0.65);
    assert!(Path::new(&r7.mip_tail_dds_path).is_file());
    assert!(r7.mip_tail_width <= 64 && r7.mip_tail_height <= 64);

    let r5 = cook_rgba8_to_dds(
        &rgba,
        w,
        h,
        TextureUsage::Normal,
        TextureCookFormat::Bc5,
        false,
        "test_normal.png",
        &dir.join("normal.dds"),
    )
    .unwrap();
    assert_eq!(r5.effective_format, TextureCookFormat::Bc5);

    let r4 = cook_rgba8_to_dds(
        &rgba,
        w,
        h,
        TextureUsage::Mask,
        TextureCookFormat::Bc4,
        false,
        "test_mask.png",
        &dir.join("mask.dds"),
    )
    .unwrap();
    assert_eq!(r4.effective_format, TextureCookFormat::Bc4);
    assert!(r4.vram_savings_ratio > 0.80);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn pbr_audit_flags_crushed_albedo_and_inverted_normal() {
    let dark = [10u8, 10, 10, 255].repeat(16 * 16);
    let a = audit_pbr_rgba8(&dark, 16, 16, TextureUsage::Albedo, "dark.png");
    assert!(
        a.diagnostics
            .iter()
            .any(|d| d.code == "PBR_ALBEDO_TOO_DARK")
    );

    let inv_n = [128u8, 128, 40, 255].repeat(16 * 16);
    let n = audit_pbr_rgba8(&inv_n, 16, 16, TextureUsage::Normal, "bad_n.png");
    assert!(
        n.diagnostics
            .iter()
            .any(|d| d.code == "PBR_NORMAL_INVERTED_Z")
    );
}

#[test]
fn orm_packer_combines_channels_into_dds() {
    let dir = tmp_dir("orm");
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let make_png = |name: &str, v: u8| {
        let img = ImageBuffer::from_pixel(32, 32, Rgba([v, v, v, 255]));
        img.save(dir.join(name)).unwrap();
    };
    make_png("ao.png", 200);
    make_png("rough.png", 90);
    make_png("metal.png", 250);
    let spec_path = dir.join("armor.pack.json");
    fs::write(
        &spec_path,
        serde_json::to_vec(&OrmPackSpec {
            ao_path: Some("ao.png".to_owned()),
            roughness_path: Some("rough.png".to_owned()),
            metallic_path: Some("metal.png".to_owned()),
            ..OrmPackSpec::default()
        })
        .unwrap(),
    )
    .unwrap();

    let report = cook_orm_pack_file(
        &spec_path,
        &dir.join("armor_orm.dds"),
        TextureCookFormat::Auto,
    )
    .unwrap();
    assert_eq!(report.effective_format, TextureCookFormat::Bc7);
    assert!(Path::new(&report.out_dds_path).is_file());
    let _ = fs::remove_dir_all(&dir);
}
