// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use crate::ops_middleware::constant_time_eq;
use axum::{
    Json,
    extract::Request,
    http::{HeaderMap, HeaderValue, Method, StatusCode, header},
    response::{IntoResponse, Response},
};
use serde_json::json;

pub(crate) enum Access {
    Full,
    Probe,
    Denied,
}

fn credentials(headers: &HeaderMap, expected: &str) -> Access {
    let mut found = false;
    for name in [
        header::AUTHORIZATION,
        header::HeaderName::from_static("x-api-key"),
        header::SEC_WEBSOCKET_PROTOCOL,
    ] {
        let mut values = headers.get_all(&name).iter();
        let Some(value) = values.next() else { continue };
        let Ok(value) = value.to_str() else {
            return Access::Denied;
        };
        if values.next().is_some() {
            return Access::Denied;
        }
        let token = if name == header::AUTHORIZATION {
            let Some((scheme, key)) = value.trim().split_once(' ') else {
                return Access::Denied;
            };
            if !scheme.eq_ignore_ascii_case("bearer") {
                return Access::Denied;
            }
            key.trim()
        } else if name == header::SEC_WEBSOCKET_PROTOCOL {
            let mut keys = value
                .split(',')
                .filter_map(|s| s.trim().strip_prefix("openai-insecure-api-key."));
            let Some(key) = keys.next() else { continue };
            if keys.next().is_some() {
                return Access::Denied;
            }
            key
        } else {
            value.trim()
        };
        if token.is_empty() || !constant_time_eq(token.as_bytes(), expected.as_bytes()) {
            return Access::Denied;
        }
        found = true;
    }
    if found { Access::Full } else { Access::Probe }
}

pub fn validate_api_key_headers(headers: &HeaderMap, expected: &str) -> bool {
    matches!(credentials(headers, expected), Access::Full)
}

pub(crate) fn access(req: &Request, key: Option<&str>, hardened: bool) -> Access {
    let Some(key) = key.filter(|k| !k.trim().is_empty()) else {
        return if hardened {
            Access::Denied
        } else {
            Access::Full
        };
    };
    match credentials(req.headers(), key) {
        Access::Full => Access::Full,
        Access::Probe
            if !hardened
                && matches!(*req.method(), Method::GET | Method::HEAD)
                && matches!(req.uri().path(), "/health" | "/ready") =>
        {
            Access::Probe
        }
        _ => Access::Denied,
    }
}

pub(crate) fn unauthorized(hardened: bool) -> Response {
    let mut response = if hardened {
        StatusCode::UNAUTHORIZED.into_response()
    } else {
        crate::openai_types::openai_error(
            StatusCode::UNAUTHORIZED,
            "authentication_error",
            "Invalid or missing API key",
        )
    };
    response
        .headers_mut()
        .insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
    response
}

pub(crate) fn minimal(ready: bool, ok: bool) -> Response {
    let code = if ok {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    let body = if ready {
        json!({"ready":ok})
    } else {
        json!({"status":if ok {"ok"} else {"unavailable"}})
    };
    (code, Json(body)).into_response()
}

pub(crate) const ALLOWED_HEADERS: &str =
    "Authorization, Content-Type, X-API-Key, Anthropic-Version, Anthropic-Beta, X-Request-Id";

pub(crate) fn preflight(req: &Request, allowed: Option<&str>) -> bool {
    if req.method() != Method::OPTIONS {
        return false;
    }
    let headers = req.headers();
    let single = |name| {
        let mut values = headers.get_all(name).iter();
        let value = values.next()?.to_str().ok()?;
        values.next().is_none().then_some(value)
    };
    let Some(origin) = single(header::ORIGIN) else {
        return false;
    };
    let valid_origin = origin == "null"
        || origin.parse::<axum::http::Uri>().is_ok_and(|uri| {
            uri.scheme().is_some()
                && uri.authority().is_some_and(|a| !a.as_str().contains('@'))
                && uri.path() == "/"
                && uri.query().is_none()
        });
    valid_origin
        && (allowed == Some("*") || allowed == Some(origin))
        && matches!(
            single(header::ACCESS_CONTROL_REQUEST_METHOD),
            Some("GET" | "POST" | "OPTIONS")
        )
        && headers
            .get_all(header::ACCESS_CONTROL_REQUEST_HEADERS)
            .iter()
            .all(|v| {
                v.to_str().is_ok_and(|s| {
                    s.split(',').all(|h| {
                        ALLOWED_HEADERS
                            .split(", ")
                            .any(|a| a.eq_ignore_ascii_case(h.trim()))
                    })
                })
            })
}
