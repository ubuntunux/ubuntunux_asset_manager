use super::AssetDbError;
use core_schema::{AssetManifest, SignedAssetManifest};
use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};

/// Ed25519 keypair wrapper for deterministic asset manifest signing (`ADR-007`).
pub struct AssetSigningKeypair {
    signing_key: SigningKey,
}

impl AssetSigningKeypair {
    pub fn from_seed_bytes(seed: [u8; 32]) -> Self {
        Self {
            signing_key: SigningKey::from_bytes(&seed),
        }
    }

    pub fn from_seed_hex(hex: &str) -> Result<Self, AssetDbError> {
        let seed = decode_hex_32(hex)?;
        Ok(Self::from_seed_bytes(seed))
    }

    pub fn public_key_bytes(&self) -> [u8; 32] {
        self.signing_key.verifying_key().to_bytes()
    }

    pub fn public_key_hex(&self) -> String {
        encode_hex(&self.public_key_bytes())
    }
}

/// Returns canonical deterministic JSON bytes for `manifest` (`BTreeMap`-ordered keys).
pub fn canonical_manifest_bytes(manifest: &AssetManifest) -> Result<Vec<u8>, AssetDbError> {
    Ok(serde_json::to_vec(manifest)?)
}

/// Signs `manifest` with `keypair` and records both the canonical BLAKE3 digest and Ed25519 signature.
pub fn sign_manifest(
    manifest: &AssetManifest,
    keypair: &AssetSigningKeypair,
) -> Result<SignedAssetManifest, AssetDbError> {
    let canonical = canonical_manifest_bytes(manifest)?;
    let hash = blake3::hash(&canonical);
    let signature: Signature = keypair.signing_key.sign(&canonical);
    Ok(SignedAssetManifest {
        manifest: manifest.clone(),
        signer_public_key_hex: keypair.public_key_hex(),
        signature_hex: encode_hex(&signature.to_bytes()),
        canonical_manifest_blake3: hash.to_hex().to_string(),
    })
}

/// Strictly verifies both the canonical BLAKE3 hash and Ed25519 signature against `expected_public_key`.
pub fn verify_signed_manifest(
    signed: &SignedAssetManifest,
    expected_public_key: &[u8; 32],
) -> Result<(), AssetDbError> {
    let embedded_pk = decode_hex_32(&signed.signer_public_key_hex)?;
    if &embedded_pk != expected_public_key {
        return Err(AssetDbError::SignatureInvalid(
            "signer public key does not match trusted key".to_owned(),
        ));
    }

    let sig_bytes = decode_hex_64(&signed.signature_hex)?;
    let signature = Signature::from_bytes(&sig_bytes);
    let verifying_key = VerifyingKey::from_bytes(expected_public_key)
        .map_err(|err| AssetDbError::SignatureInvalid(err.to_string()))?;

    let canonical = canonical_manifest_bytes(&signed.manifest)?;
    let actual_hash = blake3::hash(&canonical).to_hex().to_string();
    if actual_hash != signed.canonical_manifest_blake3 {
        return Err(AssetDbError::IntegrityMismatch {
            expected: signed.canonical_manifest_blake3.clone(),
            actual: actual_hash,
        });
    }

    verifying_key
        .verify(&canonical, &signature)
        .map_err(|err| AssetDbError::SignatureInvalid(err.to_string()))?;
    Ok(())
}

pub fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

pub fn decode_hex_32(hex: &str) -> Result<[u8; 32], AssetDbError> {
    let vec = decode_hex_exact(hex, 32)?;
    let mut out = [0u8; 32];
    out.copy_from_slice(&vec);
    Ok(out)
}

fn decode_hex_64(hex: &str) -> Result<[u8; 64], AssetDbError> {
    let vec = decode_hex_exact(hex, 64)?;
    let mut out = [0u8; 64];
    out.copy_from_slice(&vec);
    Ok(out)
}

fn decode_hex_exact(hex: &str, expected_bytes: usize) -> Result<Vec<u8>, AssetDbError> {
    if hex.len() != expected_bytes * 2 {
        return Err(AssetDbError::InvalidHex(format!(
            "expected {} hex chars, got {}",
            expected_bytes * 2,
            hex.len()
        )));
    }
    let bytes = hex.as_bytes();
    let mut out = Vec::with_capacity(expected_bytes);
    for i in 0..expected_bytes {
        let hi = nibble(bytes[i * 2])?;
        let lo = nibble(bytes[i * 2 + 1])?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

fn nibble(b: u8) -> Result<u8, AssetDbError> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(AssetDbError::InvalidHex(format!("non-hex byte 0x{b:02x}"))),
    }
}
