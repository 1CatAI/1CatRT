// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use super::*;
use axum::{body::to_bytes, routing::get};
use tower::ServiceExt;

const ORIGIN: &str = "https://client.example";
fn app(hardened: bool) -> (Router, Arc<OpsState>) {
    let config = ServeOpsConfig {
        api_key: Some("fixture".into()),
        hardened,
        cors_allow_origin: Some(ORIGIN.into()),
        ..Default::default()
    };
    let ops = Arc::new(OpsState::new(config, Arc::new(ServeMetrics::new())));
    let mut app = Router::new();
    for path in [
        "/health",
        "/ready",
        "/metrics",
        "/v1/radix_digest",
        "/v1/models",
        "/v1/realtime",
    ] {
        app = app.route(path, get(|| async { "private" }));
    }
    (apply_ops_layers(app, ops.clone()), ops)
}

async fn check_denied(app: &Router, req: Request, hardened: bool) {
    let res = app.clone().oneshot(req).await.unwrap();
    assert_eq!(res.status(), StatusCode::UNAUTHORIZED);
    assert_eq!(res.headers()[header::WWW_AUTHENTICATE], "Bearer");
    assert_eq!(res.headers()[header::ACCESS_CONTROL_ALLOW_ORIGIN], ORIGIN);
    for key in ["server", "x-powered-by"] {
        assert!(!res.headers().contains_key(key));
    }
    for name in ["x-request-id", "x-trace-id", "traceparent"] {
        assert_eq!(res.headers().contains_key(name), !hardened, "{name}");
    }
    let body = to_bytes(res.into_body(), 512).await.unwrap();
    if hardened {
        assert!(body.is_empty());
    } else {
        let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(value["error"]["type"], "authentication_error");
    }
}

#[tokio::test]
async fn standard_probes_preserve_handler_bodies_and_hardened_requires_credentials() {
    for hardened in [true, false] {
        let (app, ops) = app(hardened);
        for path in [
            "/health",
            "/ready",
            "/metrics",
            "/v1/radix_digest",
            "/v1/models",
            "/v1/realtime",
            "/unknown",
        ] {
            let request = || Request::builder().uri(path).header("origin", ORIGIN);
            if !hardened && crate::ops_middleware::is_admission_exempt_path(path) {
                let res = app
                    .clone()
                    .oneshot(request().body(Body::empty()).unwrap())
                    .await
                    .unwrap();
                assert_eq!(res.status(), StatusCode::OK);
                assert_eq!(to_bytes(res.into_body(), 128).await.unwrap(), "private");
                continue;
            }
            check_denied(&app, request().body(Body::empty()).unwrap(), hardened).await;
            for invalid in [
                request().header("x-api-key", ""),
                request().header("authorization", "Basic fixture"),
                request()
                    .header("authorization", "Bearer wrong")
                    .header("x-api-key", "fixture"),
                request()
                    .header("x-api-key", "fixture")
                    .header("x-api-key", "wrong"),
                request().method("POST"),
                request().method("OPTIONS"),
            ] {
                check_denied(&app, invalid.body(Body::empty()).unwrap(), hardened).await;
            }
            for (name, value) in [
                ("authorization", "Bearer fixture"),
                ("x-api-key", "fixture"),
            ] {
                let res = app
                    .clone()
                    .oneshot(request().header(name, value).body(Body::empty()).unwrap())
                    .await
                    .unwrap();
                if path == "/unknown" {
                    assert_eq!(res.status(), StatusCode::NOT_FOUND);
                } else {
                    assert_eq!(to_bytes(res.into_body(), 128).await.unwrap(), "private");
                }
            }
        }
        ops.begin_drain();
        check_denied(
            &app,
            Request::builder()
                .uri("/v1/chat/completions?api_key=fixture")
                .method("POST")
                .body(Body::from("{"))
                .unwrap(),
            hardened,
        )
        .await;
        assert_eq!(ops.inflight(), 0);
    }
}

#[tokio::test]
async fn cors_preflight_requires_allowed_origin_method_and_headers() {
    for hardened in [true, false] {
        let (app, _) = app(hardened);
        for (origin, method, headers, ok) in [
            (ORIGIN, "GET", "authorization", true),
            (
                ORIGIN,
                "POST",
                "authorization, X-Stainless-Runtime, OpenAI-Organization, OpenAI-Beta, OpenAI-Project",
                true,
            ),
            (
                ORIGIN,
                "POST",
                "X-API-Key, Content-Type, Anthropic-Version, Anthropic-Beta",
                true,
            ),
            (ORIGIN, "DELETE", "authorization", false),
            (ORIGIN, "GET", "X-Unknown", false),
            ("https://example.org", "GET", "authorization", false),
        ] {
            let req = Request::builder()
                .uri("/v1/models")
                .method("OPTIONS")
                .header("origin", origin)
                .header("access-control-request-method", method)
                .header("access-control-request-headers", headers)
                .body(Body::empty())
                .unwrap();
            if ok {
                let res = app.clone().oneshot(req).await.unwrap();
                assert_eq!(res.status(), StatusCode::NO_CONTENT);
                assert_eq!(res.headers()[header::ACCESS_CONTROL_ALLOW_ORIGIN], ORIGIN);
                assert!(to_bytes(res.into_body(), 1).await.unwrap().is_empty());
            } else {
                check_denied(&app, req, hardened).await;
            }
        }
    }
}

#[tokio::test]
async fn both_routers_protect_operational_routes() {
    use crate::router::{PrefixAwareRouter, RouterConfig, build_dp_router};
    use crate::router_pd::{PdDisaggRouter, build_pd_router};
    for hardened in [false, true] {
        let config = RouterConfig {
            api_key: Some("fixture".into()),
            hardened,
            workers: vec!["http://127.0.0.1:18101".into()],
            prefill_workers: vec!["http://127.0.0.1:18101".into()],
            decode_workers: vec!["http://127.0.0.1:18102".into()],
            ..Default::default()
        };
        let dp = build_dp_router(PrefixAwareRouter::new(config.clone()).unwrap());
        let pd = build_pd_router(PdDisaggRouter::new(config).unwrap());
        for app in [dp, pd] {
            for path in ["/health", "/ready", "/metrics", "/v1/radix_digest"] {
                for key in [None, Some("wrong"), Some("fixture")] {
                    let mut req = Request::builder().uri(path);
                    if let Some(key) = key {
                        req = req.header("x-api-key", key);
                    }
                    let res = app
                        .clone()
                        .oneshot(req.body(Body::empty()).unwrap())
                        .await
                        .unwrap();
                    let public = !hardened;
                    let allowed = public || key == Some("fixture");
                    assert_eq!(
                        res.status(),
                        if allowed {
                            StatusCode::OK
                        } else {
                            StatusCode::UNAUTHORIZED
                        },
                        "{path}"
                    );
                    if !allowed {
                        assert!(to_bytes(res.into_body(), 1).await.unwrap().is_empty());
                    }
                }
            }
        }
    }
}

#[tokio::test]
async fn head_probe_responses_have_no_body() {
    for hardened in [false, true] {
        let (app, _) = app(hardened);
        for path in ["/health", "/ready"] {
            for authenticated in [false, true] {
                let mut req = Request::builder().method("HEAD").uri(path);
                if authenticated {
                    req = req.header("x-api-key", "fixture");
                }
                let res = app
                    .clone()
                    .oneshot(req.body(Body::empty()).unwrap())
                    .await
                    .unwrap();
                let expected = if hardened && !authenticated {
                    StatusCode::UNAUTHORIZED
                } else {
                    StatusCode::OK
                };
                assert_eq!(res.status(), expected);
                assert!(to_bytes(res.into_body(), 1).await.unwrap().is_empty());
            }
        }
    }
}

#[test]
fn realtime_credentials_must_agree() {
    let mut headers = axum::http::HeaderMap::new();
    headers.insert(
        header::SEC_WEBSOCKET_PROTOCOL,
        HeaderValue::from_static("realtime, openai-insecure-api-key.fixture"),
    );
    assert!(validate_api_key_headers(&headers, "fixture"));
    headers.insert(
        header::AUTHORIZATION,
        HeaderValue::from_static("Bearer wrong"),
    );
    assert!(!validate_api_key_headers(&headers, "fixture"));
}
