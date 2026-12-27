use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    Info,
    Warning,
    Error,
}

/// Structured machine-readable diagnostic returned by commands, cookers, and validators.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Diagnostic {
    pub code: String,
    pub severity: Severity,
    pub target_path: String,
    pub message: String,
    pub metrics: serde_json::Value,
    pub fix_hint: String,
}

impl Diagnostic {
    pub fn info(
        code: impl Into<String>,
        target_path: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            code: code.into(),
            severity: Severity::Info,
            target_path: target_path.into(),
            message: message.into(),
            metrics: serde_json::Value::Object(Default::default()),
            fix_hint: String::new(),
        }
    }

    pub fn warning(
        code: impl Into<String>,
        target_path: impl Into<String>,
        message: impl Into<String>,
        fix_hint: impl Into<String>,
    ) -> Self {
        Self {
            code: code.into(),
            severity: Severity::Warning,
            target_path: target_path.into(),
            message: message.into(),
            metrics: serde_json::Value::Object(Default::default()),
            fix_hint: fix_hint.into(),
        }
    }

    pub fn error(
        code: impl Into<String>,
        target_path: impl Into<String>,
        message: impl Into<String>,
        fix_hint: impl Into<String>,
    ) -> Self {
        Self {
            code: code.into(),
            severity: Severity::Error,
            target_path: target_path.into(),
            message: message.into(),
            metrics: serde_json::Value::Object(Default::default()),
            fix_hint: fix_hint.into(),
        }
    }

    pub fn with_metrics(mut self, metrics: serde_json::Value) -> Self {
        self.metrics = metrics;
        self
    }
}
