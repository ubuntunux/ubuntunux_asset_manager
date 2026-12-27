use schemars::{JsonSchema, Schema, SchemaGenerator, json_schema};
use serde::{Deserialize, Deserializer, Serialize, Serializer, de};
use std::borrow::Cow;
use std::fmt;
use std::str::FromStr;

/// 128-bit BLAKE3-derived content or logical-path identifier.
/// Always serializes as a 32-character lowercase hexadecimal string so JSON/MCP/JS
/// consumers never lose precision.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AssetGuid([u8; 16]);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseAssetGuidError(String);

impl fmt::Display for ParseAssetGuidError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid AssetGuid: {}", self.0)
    }
}

impl std::error::Error for ParseAssetGuidError {}

impl AssetGuid {
    pub const NIL: Self = Self([0u8; 16]);

    #[inline]
    pub const fn from_bytes(bytes: [u8; 16]) -> Self {
        Self(bytes)
    }

    #[inline]
    pub const fn as_bytes(&self) -> &[u8; 16] {
        &self.0
    }

    #[inline]
    pub const fn is_nil(&self) -> bool {
        self.to_u128() == 0
    }

    #[inline]
    pub const fn to_u128(self) -> u128 {
        u128::from_be_bytes(self.0)
    }

    #[inline]
    pub const fn from_u128(value: u128) -> Self {
        Self(value.to_be_bytes())
    }

    /// Deterministically hashes a normalized logical asset path (`\` -> `/`,
    /// leading `./` and `/` stripped) with BLAKE3 and keeps the first 16 bytes.
    pub fn from_logical_path(path: &str) -> Self {
        let normalized = normalize_logical_path(path);
        Self::from_content_bytes(normalized.as_bytes())
    }

    /// Deterministically hashes raw content bytes with BLAKE3 and keeps the first 16 bytes.
    pub fn from_content_bytes(bytes: &[u8]) -> Self {
        let hash = blake3::hash(bytes);
        let mut out = [0u8; 16];
        out.copy_from_slice(&hash.as_bytes()[..16]);
        Self(out)
    }

    pub fn to_hex(self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(32);
        for &byte in &self.0 {
            out.push(HEX[(byte >> 4) as usize] as char);
            out.push(HEX[(byte & 0x0f) as usize] as char);
        }
        out
    }
}

pub fn normalize_logical_path(path: &str) -> String {
    let mut s = path.replace('\\', "/");
    while let Some(rest) = s.strip_prefix("./") {
        s = rest.to_owned();
    }
    let trimmed = s.trim_start_matches('/');
    trimmed.to_owned()
}

impl fmt::Display for AssetGuid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}

impl FromStr for AssetGuid {
    type Err = ParseAssetGuidError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if s.len() != 32 {
            return Err(ParseAssetGuidError(format!(
                "expected 32 hex chars, got {}",
                s.len()
            )));
        }
        let bytes = s.as_bytes();
        let mut out = [0u8; 16];
        for (i, slot) in out.iter_mut().enumerate() {
            let hi = decode_hex_nibble(bytes[i * 2])?;
            let lo = decode_hex_nibble(bytes[i * 2 + 1])?;
            *slot = (hi << 4) | lo;
        }
        Ok(Self(out))
    }
}

fn decode_hex_nibble(b: u8) -> Result<u8, ParseAssetGuidError> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(ParseAssetGuidError(format!(
            "non-hex byte 0x{b:02x} in AssetGuid"
        ))),
    }
}

impl Serialize for AssetGuid {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_hex())
    }
}

impl<'de> Deserialize<'de> for AssetGuid {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        AssetGuid::from_str(&s).map_err(de::Error::custom)
    }
}

impl JsonSchema for AssetGuid {
    fn schema_name() -> Cow<'static, str> {
        Cow::Borrowed("AssetGuid")
    }

    fn json_schema(_generator: &mut SchemaGenerator) -> Schema {
        json_schema!({
            "type": "string",
            "pattern": "^[0-9a-f]{32}$",
            "description": "128-bit BLAKE3-truncated asset identifier encoded as 32 lowercase hex characters."
        })
    }
}
