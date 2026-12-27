use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Schema-described tuning parameter surfaced to CLI, MCP, and `studio_web`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TuningParamDescriptor {
    pub group: String,
    pub key: String,
    pub default_value: serde_json::Value,
    pub min_value: Option<f64>,
    pub max_value: Option<f64>,
    pub description: String,
}

/// Deterministic ordered map of live tuning parameters.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TuningStore {
    #[serde(default)]
    pub generation: u64,
    pub groups: BTreeMap<String, BTreeMap<String, serde_json::Value>>,
}

impl TuningStore {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn set(
        &mut self,
        group: impl Into<String>,
        key: impl Into<String>,
        value: serde_json::Value,
    ) {
        self.groups
            .entry(group.into())
            .or_default()
            .insert(key.into(), value);
        self.generation = self.generation.wrapping_add(1);
    }

    pub fn get(&self, group: &str, key: &str) -> Option<&serde_json::Value> {
        self.groups.get(group)?.get(key)
    }

    pub fn group(&self, group: &str) -> Option<&BTreeMap<String, serde_json::Value>> {
        self.groups.get(group)
    }

    pub fn snapshot_groups(
        &self,
        filter_group: Option<&str>,
    ) -> BTreeMap<String, BTreeMap<String, serde_json::Value>> {
        match filter_group {
            Some(group) => {
                let mut out = BTreeMap::new();
                if let Some(entries) = self.groups.get(group) {
                    out.insert(group.to_owned(), entries.clone());
                }
                out
            }
            None => self.groups.clone(),
        }
    }
}
