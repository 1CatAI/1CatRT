// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Authenticated control for existing captured speculative widths.
use crate::{ServeState, json_extract::ApiJson, openai_types::openai_error};
use axum::{
    Json,
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
};
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ModeRequest {
    dynamic: bool,
}

pub(crate) async fn set_mode(
    State(state): State<ServeState>,
    ApiJson(req): ApiJson<ModeRequest>,
) -> Response {
    // The middleware also authenticates and rejects absent configured keys.
    if state.ops.config.api_key.is_none() {
        return openai_error(
            StatusCode::FORBIDDEN,
            "permission_error",
            "Runtime control requires a configured --api-key",
        );
    }
    let engine = state.engine.clone();
    match tokio::task::spawn_blocking(move || engine.set_runtime_spec_dynamic(req.dynamic)).await {
        Ok(Ok(())) => (
            StatusCode::OK,
            Json(json!({"applied_dynamic": req.dynamic})),
        )
            .into_response(),
        Ok(Err(e)) => openai_error(StatusCode::CONFLICT, "runtime_control_error", e.to_string()),
        Err(e) => openai_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "runtime_control_error",
            e.to_string(),
        ),
    }
}

use crate::sampling_defaults::{
    DefaultSamplingConfig, SamplingValidationInput, validate_sampling_input,
};

impl ServeState {
    /// Each inference request takes one immutable snapshot; explicit request fields
    /// still override the selected server defaults through existing sampling logic.
    pub(crate) fn sampling_defaults_snapshot(&self) -> DefaultSamplingConfig {
        self.runtime_sampling
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
            .unwrap_or_else(|| self.default_sampling.clone())
    }
}
#[derive(Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum SamplingDefaultsRequest {
    Replace { defaults: DefaultSamplingConfig },
    Reset,
}
fn checked_defaults(req: SamplingDefaultsRequest) -> Result<Option<DefaultSamplingConfig>, String> {
    match req {
        SamplingDefaultsRequest::Reset => Ok(None),
        SamplingDefaultsRequest::Replace { defaults } => {
            validate_sampling_input(&SamplingValidationInput {
                temperature: defaults.temperature,
                top_p: defaults.top_p,
                top_k: defaults.top_k,
                min_p: defaults.min_p,
                repetition_penalty: defaults.repetition_penalty,
                presence_penalty: defaults.presence_penalty,
                frequency_penalty: defaults.frequency_penalty,
                ..Default::default()
            })?;
            Ok(Some(defaults))
        }
    }
}
pub(crate) async fn sampling_defaults(
    State(state): State<ServeState>,
) -> Json<DefaultSamplingConfig> {
    Json(state.sampling_defaults_snapshot())
}
pub(crate) async fn set_sampling_defaults(
    State(state): State<ServeState>,
    ApiJson(req): ApiJson<SamplingDefaultsRequest>,
) -> Response {
    if state.ops.config.api_key.is_none() {
        return openai_error(
            StatusCode::FORBIDDEN,
            "permission_error",
            "Runtime control requires a configured --api-key",
        );
    }
    let replacement = match checked_defaults(req) {
        Ok(value) => value,
        Err(e) => return openai_error(StatusCode::BAD_REQUEST, "invalid_request_error", e),
    };
    let effective = replacement
        .clone()
        .unwrap_or_else(|| state.default_sampling.clone());
    *state
        .runtime_sampling
        .write()
        .unwrap_or_else(|p| p.into_inner()) = replacement;
    (StatusCode::OK, Json(effective)).into_response()
}

#[cfg(test)]
mod sampling_tests {
    use super::*;
    #[test]
    fn validates_atomic_replace_and_explicit_reset() {
        let req = serde_json::from_str::<SamplingDefaultsRequest>(
            r#"{"mode":"replace","defaults":{"temperature":0.0,"top_p":0.9}}"#,
        )
        .expect("request");
        let d = checked_defaults(req).expect("valid").expect("replacement");
        assert_eq!(d.temperature, Some(0.0));
        assert_eq!(d.top_p, Some(0.9));
        let req = serde_json::from_str::<SamplingDefaultsRequest>(
            r#"{"mode":"replace","defaults":{"temperature":-1.0}}"#,
        )
        .expect("request");
        assert!(checked_defaults(req).is_err());
        assert!(
            checked_defaults(SamplingDefaultsRequest::Reset)
                .expect("reset")
                .is_none()
        );
        assert!(
            serde_json::from_str::<SamplingDefaultsRequest>(
                r#"{"mode":"replace","defaults":{"unknown":1}}"#
            )
            .is_err()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_unknown_or_missing_mode() {
        assert!(serde_json::from_str::<ModeRequest>(r#"{"dynamic":false}"#).is_ok());
        assert!(serde_json::from_str::<ModeRequest>(r#"{"dynamic":true,"k":3}"#).is_err());
        assert!(serde_json::from_str::<ModeRequest>("{}").is_err());
    }
}
