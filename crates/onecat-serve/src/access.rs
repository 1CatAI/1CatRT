// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use crate::ops_middleware::constant_time_eq;
use axum::{
    extract::Request,
    http::{HeaderMap, HeaderValue, Method, StatusCode, header},
    response::{IntoResponse, Response},
};

pub fn validate_api_key_headers(headers: &HeaderMap, expected: &str) -> bool {
    let mut found = false;
    for name in [
        header::AUTHORIZATION,
        header::HeaderName::from_static("x-api-key"),
        header::SEC_WEBSOCKET_PROTOCOL,
    ] {
        let mut values = headers.get_all(&name).iter();
        let Some(value) = values.next() else { continue };
        let Ok(value) = value.to_str() else {
            return false;
        };
        if values.next().is_some() {
            return false;
        }
        let token = if name == header::AUTHORIZATION {
            let Some((scheme, key)) = value.trim().split_once(' ') else {
                return false;
            };
            if !scheme.eq_ignore_ascii_case("bearer") {
                return false;
            }
            key.trim()
        } else if name == header::SEC_WEBSOCKET_PROTOCOL {
            let mut keys = value
                .split(',')
                .filter_map(|s| s.trim().strip_prefix("openai-insecure-api-key."));
            let Some(key) = keys.next() else { continue };
            if keys.next().is_some() {
                return false;
            }
            key
        } else {
            value.trim()
        };
        if token.is_empty() || !constant_time_eq(token.as_bytes(), expected.as_bytes()) {
            return false;
        }
        found = true;
    }
    found
}

pub(crate) fn authorized(req: &Request, key: Option<&str>, hardened: bool) -> bool {
    if !hardened && crate::ops_middleware::is_admission_exempt_path(req.uri().path()) {
        return true;
    }
    match key.filter(|k| !k.trim().is_empty()) {
        Some(expected) => validate_api_key_headers(req.headers(), expected),
        None => !hardened,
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

pub(crate) const ALLOWED_HEADERS: &str = concat!(
    "Authorization, Content-Type, X-API-Key, Anthropic-Version, Anthropic-Beta, X-Request-Id, ",
    "OpenAI-Organization, OpenAI-Project, OpenAI-Beta, X-Stainless-Lang, X-Stainless-Package-Version, ",
    "X-Stainless-OS, X-Stainless-Arch, X-Stainless-Runtime, X-Stainless-Runtime-Version, ",
    "X-Stainless-Retry-Count, X-Stainless-Timeout, X-Stainless-Helper-Method, X-Stainless-Async"
);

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
            Some("GET" | "HEAD" | "POST" | "OPTIONS")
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
