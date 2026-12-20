// SPDX-License-Identifier: Apache-2.0
// Mistral5 wire fixtures mirrored from Tessera's native v15 renderer tests
// (frontend/chat/formats/src/mistral5_test.rs). Tessera's response parser strips its
// configured stop token; the engine strips `</s>` before the parser, so it is omitted here.

use crate::parsers::{ParserFamily, parse_complete};
use serde_json::{Value, json};

#[test]
fn mistral5_tessera_v15_multi_call_wire_fixture() {
    let raw = r#"[THINK]T[/THINK][TOOL_CALLS]f[ARGS]{"a":1}[TOOL_CALLS]g[ARGS]{"b":2}"#;
    let parsed = parse_complete(ParserFamily::Mistral5, raw, false, true, true);
    assert!(!parsed.invalid_tool_call);
    assert_eq!(parsed.reasoning.as_deref(), Some("T"));
    assert_eq!(parsed.content, "");
    assert_eq!(parsed.tool_calls.len(), 2);
    assert_eq!(parsed.tool_calls[0].name, "f");
    assert_eq!(parsed.tool_calls[1].name, "g");
    assert_eq!(
        serde_json::from_str::<Value>(&parsed.tool_calls[0].arguments).unwrap(),
        json!({"a": 1})
    );
    assert_eq!(
        serde_json::from_str::<Value>(&parsed.tool_calls[1].arguments).unwrap(),
        json!({"b": 2})
    );
}

#[test]
fn mistral5_tessera_v15_single_call_fixture() {
    let raw = r#"[THINK]Ok[/THINK][TOOL_CALLS]f[ARGS]{"a": 1}"#;
    let parsed = parse_complete(ParserFamily::Mistral5, raw, false, true, true);
    assert!(!parsed.invalid_tool_call);
    assert_eq!(parsed.reasoning.as_deref(), Some("Ok"));
    assert_eq!(parsed.content, "");
    assert_eq!(parsed.tool_calls.len(), 1);
    assert_eq!(parsed.tool_calls[0].name, "f");
    assert_eq!(
        serde_json::from_str::<Value>(&parsed.tool_calls[0].arguments).unwrap(),
        json!({"a": 1})
    );
}
