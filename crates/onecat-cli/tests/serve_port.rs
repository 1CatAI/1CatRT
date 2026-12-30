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
        .args(["serve", "--model", "/nonexistent/model", "--port", &port])
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "{stderr}");
    assert!(stderr.contains("cannot bind the HTTP port"), "{stderr}");
}

#[test]
fn hardened_requires_a_nonblank_key_before_loading_the_backend() {
    for subcommand in ["serve", "router"] {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_onecat"));
        cmd.arg(subcommand)
            .arg("--hardened")
            .env("ONECAT_API_KEY", "  ");
        if subcommand == "serve" {
            cmd.args(["--model", "/nonexistent/model"]);
        } else {
            cmd.args(["--workers", "http://127.0.0.1:18001"]);
        }
        let out = cmd.output().unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success());
        assert!(stderr.contains("before enabling --hardened"), "{stderr}");
    }
}
