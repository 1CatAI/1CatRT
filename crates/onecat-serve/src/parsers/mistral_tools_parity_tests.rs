// SPDX-License-Identifier: Apache-2.0
// Native Tekken v15 Mistral5 wire fixtures and malformed-head edge regressions.
// The engine strips the `</s>` stop token before parsing, so fixtures omit it.

use crate::parsers::{
    OutputStreamParser, ParserFamily, ToolParamSchemaIndex, parse_complete,
    parse_complete_with_finish_stop_and_tools,
};
use onecat_engine::FinishReason;
use serde_json::{Value, json};

#[test]
fn mistral5_v15_multi_call_wire_fixture() {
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
fn mistral5_v15_single_call_fixture() {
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

#[test]
fn mistral_space_separated_garbled_head_recovers_read() {
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "read",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}},
                "required": ["path"]
            }
        }
    })];
    let schemas = ToolParamSchemaIndex::from_raw_tools(Some(&tools));
    let raw = r#"[TOOL_CALLS]read εποχcall_placeholder[ARGS]{"path": "/workspace/SKILL.md", "limit": 240}"#;
    let parsed = parse_complete_with_finish_stop_and_tools(
        ParserFamily::Mistral5,
        raw,
        false,
        true,
        true,
        FinishReason::Stop,
        None,
        schemas.clone(),
    );
    assert!(!parsed.invalid_tool_call);
    assert_eq!(parsed.content, "");
    assert_eq!(parsed.tool_calls.len(), 1);
    assert_eq!(parsed.tool_calls[0].name, "read");
    assert!(parsed.tool_calls[0].id.starts_with("call_"));
    assert!(!parsed.tool_calls[0].id.contains("placeholder"));
    assert_eq!(
        serde_json::from_str::<Value>(&parsed.tool_calls[0].arguments).unwrap(),
        json!({"path": "/workspace/SKILL.md", "limit": 240})
    );

    let mut parser = OutputStreamParser::with_tool_schemas(
        ParserFamily::Mistral5,
        false,
        true,
        true,
        schemas.clone(),
    );
    let mut events = Vec::new();
    for ch in raw.chars() {
        events.extend(parser.push(&ch.to_string()));
    }
    events.extend(parser.finish());
    assert!(!parser.invalid_tool_call(FinishReason::Stop, None));
    let streamed = crate::parsers::collect_parsed_events(ParserFamily::Mistral5, events);
    assert_eq!(streamed.content, "");
    assert_eq!(streamed.tool_calls.len(), 1);
    assert_eq!(streamed.tool_calls[0].name, "read");
    assert_eq!(
        streamed.tool_calls[0].arguments,
        parsed.tool_calls[0].arguments
    );

    let prose = "Docs mention [TOOL_CALLS]read is only prose here.";
    let mut parser =
        OutputStreamParser::with_tool_schemas(ParserFamily::Mistral5, false, true, true, schemas);
    let mut events = Vec::new();
    for ch in prose.chars() {
        events.extend(parser.push(&ch.to_string()));
    }
    events.extend(parser.finish());
    assert!(!parser.invalid_tool_call(FinishReason::Stop, None));
    let streamed = crate::parsers::collect_parsed_events(ParserFamily::Mistral5, events);
    assert_eq!(streamed.content, prose);
    assert!(streamed.tool_calls.is_empty());
}
