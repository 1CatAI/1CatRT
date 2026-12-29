// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use std::net::TcpListener;
use std::process::Command;

#[test]
fn serve_on_a_port_in_use_ends_before_it_looks_for_the_model() {
    let other = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = other.local_addr().unwrap().port().to_string();
    let output = Command::new(env!("CARGO_BIN_EXE_onecat"))
        .env_remove("ONECAT_HARDENED")
        .env_remove("ONECAT_API_KEY")
        .args([
            "serve",
            "--model",
            "/nonexistent/model",
            "--host",
            "127.0.0.1",
            "--port",
            &port,
        ])
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "{stderr}");
    assert!(stderr.contains("cannot bind the HTTP port"), "{stderr}");
}

#[test]
fn auth_policy_precedes_binding_and_backend_loading() {
    // Occupy loopback so even allowed wildcard configurations cannot start listening.
    let guard = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = guard.local_addr().unwrap().port().to_string();
    for local in [true, false] {
        for hardened in [true, false] {
            for keyed in [true, false] {
                let mut command = Command::new(env!("CARGO_BIN_EXE_onecat"));
                command
                    .args(["serve", "--model", "/nonexistent/model", "--port", &port])
                    .env_remove("LD_LIBRARY_PATH")
                    .env_remove("ONECAT_BACKEND_LIB")
                    .env_remove("ONECAT_BACKEND_LIB_DIR")
                    .env_remove("ONECAT_SM70_LIB_DIR")
                    .env_remove("ONECAT_HARDENED")
                    .env_remove("ONECAT_API_KEY");
                if local {
                    command.args(["--host", "127.0.0.1"]);
                }
                if keyed {
                    command.env("ONECAT_API_KEY", "test-fixture");
                }
                if hardened {
                    command.arg("--hardened");
                }
                let output = command.output().unwrap();
                let stderr = String::from_utf8_lossy(&output.stderr);
                let expected = if keyed || (local && !hardened) {
                    "cannot bind the HTTP port"
                } else {
                    "Set ONECAT_API_KEY"
                };
                assert!(!output.status.success());
                assert!(!stderr.contains("test-fixture"));
                assert!(
                    stderr.contains(expected),
                    "{local} {hardened} {keyed}: {stderr}"
                );
            }
        }
    }
}
