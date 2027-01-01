// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Authentication and admission gate tests for opt-in weight generations.
use super::*;

#[tokio::test]
async fn weight_refresh_controls_require_auth_even_without_a_server_key() {
    let (no_key, _) = test_app(ServeOpsConfig::default());
    let (keyed, ops) = test_app(ServeOpsConfig {
        api_key: Some("test-refresh-key".into()),
        ..Default::default()
    });
    for (method, path) in [
        ("GET", "/v1/1cat/weight_refresh"),
        ("POST", "/v1/1cat/weight_refresh/prepare"),
        ("POST", "/v1/1cat/weight_refresh/activate"),
    ] {
        let request = |key: Option<&str>| {
            let mut b = Request::builder().method(method).uri(path);
            if let Some(key) = key {
                b = b.header(header::AUTHORIZATION, format!("Bearer {key}"));
            }
            b.body(Body::empty()).unwrap()
        };
        assert_eq!(
            no_key
                .clone()
                .oneshot(request(None))
                .await
                .unwrap()
                .status(),
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            keyed.clone().oneshot(request(None)).await.unwrap().status(),
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            keyed
                .clone()
                .oneshot(request(Some("wrong")))
                .await
                .unwrap()
                .status(),
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            keyed
                .clone()
                .oneshot(request(Some("test-refresh-key")))
                .await
                .unwrap()
                .status(),
            StatusCode::OK
        );
    }
    assert_eq!(ops.metrics.auth_failed(), 6);
}

#[test]
fn overlapping_lifecycle_transitions_keep_the_admission_gate_closed() {
    let (_, ops) = test_app(ServeOpsConfig::default());
    ops.set_sleep_in_progress(true);
    ops.set_sleep_in_progress(true);
    ops.set_sleep_in_progress(false);
    assert!(ops.is_sleeping());
    ops.set_sleep_in_progress(false);
    assert!(!ops.is_sleeping());
}
