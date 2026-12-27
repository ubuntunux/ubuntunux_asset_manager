//! Layer 0 identifier primitives: strongly-typed generational handles and
//! 128-bit BLAKE3-derived `AssetGuid` values.

mod guid;
mod handle;

pub use guid::{AssetGuid, ParseAssetGuidError, normalize_logical_path};
pub use handle::{Handle, HandleAllocator, HandleArena};

/// Marker tag for simulation entities.
pub enum EntityTag {}
/// Marker tag for UI widgets.
pub enum WidgetTag {}
/// Marker tag for mesh resources.
pub enum MeshTag {}
/// Marker tag for material resources.
pub enum MaterialTag {}
/// Marker tag for texture resources.
pub enum TextureTag {}
/// Marker tag for audio bank resources.
pub enum AudioBankTag {}

pub type EntityId = Handle<EntityTag>;
pub type WidgetId = Handle<WidgetTag>;
pub type MeshHandle = Handle<MeshTag>;
pub type MaterialHandle = Handle<MaterialTag>;
pub type TextureHandle = Handle<TextureTag>;
pub type AudioBankHandle = Handle<AudioBankTag>;

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::str::FromStr;

    struct OpaqueNonClone;

    #[test]
    fn handle_is_copy_eq_hash_even_for_opaque_types() {
        let h1: Handle<OpaqueNonClone> = Handle::new(3, 7);
        let h2 = h1; // Copy
        assert_eq!(h1, h2);
        assert!(h1.is_valid());
        assert!(!Handle::<OpaqueNonClone>::INVALID.is_valid());

        let mut set = HashSet::new();
        set.insert(h1);
        assert!(set.contains(&h2));

        let raw = h1.to_raw_u64();
        assert_eq!(Handle::<OpaqueNonClone>::from_raw_u64(raw), h1);

        let json = serde_json::to_string(&h1).unwrap();
        let decoded: Handle<OpaqueNonClone> = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, h1);
    }

    #[test]
    fn allocator_increments_generation_and_reuses_min_index() {
        let mut alloc = HandleAllocator::<EntityTag>::new();
        let a = alloc.alloc();
        let b = alloc.alloc();
        let c = alloc.alloc();
        assert_eq!(a.index, 0);
        assert_eq!(b.index, 1);
        assert_eq!(c.index, 2);

        assert!(alloc.free(b));
        assert!(alloc.free(a));
        assert!(!alloc.is_alive(a));
        assert!(!alloc.free(a)); // double-free rejected

        let reused = alloc.alloc();
        assert_eq!(reused.index, 0);
        assert_eq!(reused.generation, 2);
        assert!(alloc.is_alive(reused));
        assert!(!alloc.is_alive(a)); // stale handle rejected
        assert_eq!(alloc.alive_count(), 2);
    }

    #[test]
    fn arena_handles_stale_lookups_and_orders_iter() {
        let mut arena = HandleArena::new();
        let h0 = arena.insert("zero".to_string());
        let h1 = arena.insert("one".to_string());
        assert_eq!(arena.remove(h0).as_deref(), Some("zero"));
        assert!(arena.get(h0).is_none());

        let h0_new = arena.insert("zero_v2".to_string());
        assert_eq!(h0_new.index, 0);
        assert_eq!(h0_new.generation, 2);
        assert!(arena.get(h0).is_none());
        assert_eq!(arena.get(h0_new).map(String::as_str), Some("zero_v2"));

        let items: Vec<_> = arena.iter().map(|(h, v)| (h.index, v.as_str())).collect();
        assert_eq!(items, vec![(0, "zero_v2"), (1, "one")]);
        assert!(arena.get(h1).is_some());
    }

    #[test]
    fn asset_guid_normalizes_paths_and_serializes_as_hex() {
        let g1 = AssetGuid::from_logical_path("meshes\\characters/aru.gltf");
        let g2 = AssetGuid::from_logical_path("./meshes/characters/aru.gltf");
        let g3 = AssetGuid::from_logical_path("/meshes/characters/aru.gltf");
        assert_eq!(g1, g2);
        assert_eq!(g2, g3);
        assert!(!g1.is_nil());
        assert!(AssetGuid::NIL.is_nil());

        let hex = g1.to_hex();
        assert_eq!(hex.len(), 32);
        assert!(
            hex.chars()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
        );

        let parsed = AssetGuid::from_str(&hex).unwrap();
        assert_eq!(parsed, g1);

        let json = serde_json::to_string(&g1).unwrap();
        assert_eq!(json, format!("\"{hex}\""));
        let decoded: AssetGuid = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, g1);
    }
}
