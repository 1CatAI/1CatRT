// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Unit tests for Hy4 / Hy4.1-Flash `:opensource` reasoning, XML tool calls, grammar, and template.

use serde_json::json;

use crate::chat_template::{
    ChatTemplateRenderer, RenderOptions, TemplateFamily, TemplateMessage, detect_implicit_thinking,
};
use crate::grammar::tool_grammar::{ToolDefinition, ToolGrammarOptions, build_tool_lark};
use crate::parsers::{OutputStreamParser, ParsedEvent, ParserFamily, parse_complete};

#[test]
fn hy4_opensource_think_and_tool_calls_stream_and_sync() {
    assert_eq!(
        ParserFamily::detect("hy_v4_flash", "Hy4.1-flash-W4A16-AWQ"),
        ParserFamily::HyV4
    );
    let raw = "Plan it.</think:opensource>Checking weather.<tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Tokyo</arg_value:opensource><arg_key:opensource>days</arg_key:opensource><arg_value:opensource>3</arg_value:opensource></tool_call:opensource></tool_calls:opensource>";
    let sync = parse_complete(ParserFamily::HyV4, raw, true, true, true);
    assert_eq!(sync.reasoning.as_deref(), Some("Plan it."));
    assert_eq!(sync.content, "Checking weather.");
    assert_eq!(sync.tool_calls.len(), 1);
    assert_eq!(sync.tool_calls[0].name, "get_weather");
    let args: serde_json::Value =
        serde_json::from_str(&sync.tool_calls[0].arguments).expect("valid json args");
    assert_eq!(args["city"], "Tokyo");
    assert_eq!(args["days"], 3);

    // 1-char streaming parity
    let mut sp = OutputStreamParser::new(ParserFamily::HyV4, true, true, true);
    let mut evs = Vec::new();
    for ch in raw.chars() {
        let mut buf = [0u8; 4];
        evs.extend(sp.push(ch.encode_utf8(&mut buf)));
    }
    evs.extend(sp.finish());
    let mut r = String::new();
    let mut c = String::new();
    let mut t_name = String::new();
    let mut t_args = String::new();
    for ev in evs {
        match ev {
            ParsedEvent::Reasoning(s) => r.push_str(&s),
            ParsedEvent::Content(s) => c.push_str(&s),
            ParsedEvent::ToolStart { name, .. } => t_name = name,
            ParsedEvent::ToolArgsDelta { delta, .. } => t_args.push_str(&delta),
            ParsedEvent::ToolComplete { .. } => {}
        }
    }
    assert_eq!(r, "Plan it.");
    assert_eq!(c, "Checking weather.");
    assert_eq!(t_name, "get_weather");
    let s_args: serde_json::Value = serde_json::from_str(&t_args).expect("stream json");
    assert_eq!(s_args, args);
}

#[test]
fn hy4_chat_template_format_tojson_and_implicit_thinking() {
    let tpl = r#"{%- set HYTK = ":opensource" -%}
{%- set hy_start = "<|hy_start{}|>".format(HYTK) -%}
{%- set think_b = "<think{}>".format(HYTK) -%}
{%- set think_e = "</think{}>".format(HYTK) -%}
{%- if not reasoning_effort is defined -%}{%- set reasoning_effort = "high" -%}{%- endif -%}
{%- if tools -%}{{ tools[0] | tojson(ensure_ascii=False) }}{%- endif -%}
{%- for m in messages -%}{{ hy_start }}{{ m.role }}:{{ m.content }}{%- endfor -%}
{%- if add_generation_prompt -%}
{%- if reasoning_effort == "no_think" -%}{{ hy_start }}assistant:{{ think_b }}{{ think_e }}{%- else -%}{{ hy_start }}assistant:{{ think_b }}{%- endif -%}
{%- endif -%}"#;

    let renderer = ChatTemplateRenderer::from_template_str(
        Some(tpl),
        "",
        "",
        TemplateFamily::detect("hy_v4_flash", "Hy4.1-flash"),
    )
    .expect("valid hy4 template");
    let msgs = vec![TemplateMessage::simple("user", "Hello Tokyo")];
    let tools = vec![json!({"name": "get_weather", "description": "天气"})];

    // Default (high): ends with <think:opensource> -> implicit_thinking == true
    let hi = renderer
        .render(
            &msgs,
            &RenderOptions {
                add_generation_prompt: true,
                tools: Some(&tools),
                ..Default::default()
            },
        )
        .expect("render hi");
    assert!(hi.text.contains("<|hy_start:opensource|>user:Hello Tokyo"));
    assert!(hi.text.contains("天气"));
    assert!(hi.text.ends_with("<think:opensource>"));
    assert!(hi.implicit_thinking);
    assert!(detect_implicit_thinking(&hi.text));

    // enable_thinking = false -> maps to reasoning_effort = "no_think" -> empty think pair
    let no_think = renderer
        .render(
            &msgs,
            &RenderOptions {
                add_generation_prompt: true,
                enable_thinking: Some(false),
                ..Default::default()
            },
        )
        .expect("render no_think");
    assert!(
        no_think
            .text
            .ends_with("<think:opensource></think:opensource>")
    );
    assert!(!no_think.implicit_thinking);
}

#[test]
fn hy4_tool_grammar_emits_opensource_tags() {
    let tools = vec![ToolDefinition {
        name: "lookup".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {"q": {"type": "string"}},
            "required": ["q"]
        }),
    }];
    let opts = ToolGrammarOptions::new(ParserFamily::HyV4);
    let g = build_tool_lark(&tools, true, opts).expect("hy4 lark grammar");
    assert!(g.contains("<tool_calls:opensource>"));
    assert!(g.contains("<tool_call:opensource>lookup"));
    assert!(g.contains("<arg_key:opensource>q</arg_key:opensource><arg_value:opensource>"));
    assert!(g.contains(r"<\/arg_value:opensource>"));
    assert!(g.contains(r"/(.|\n)*"));
    assert!(g.contains("</tool_calls:opensource>"));
}

#[test]
fn hy4_real_opensource_tail_and_reasoning_parse() {
    use crate::chat_template::RenderedPrompt;
    use crate::openai::openai_prompt::resolve_reasoning_parse;

    let open_prompt = "<｜hy_start:opensource｜>user<｜hy_middle:opensource｜>Hi<｜hy_end:opensource｜><｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>\n";
    assert!(detect_implicit_thinking(open_prompt));
    let rp_open = resolve_reasoning_parse(
        None,
        ParserFamily::HyV4,
        &RenderedPrompt {
            text: open_prompt.to_string(),
            implicit_thinking: true,
            image_count: 0,
            message_order: None,
        },
    );
    assert!(rp_open.parse_reasoning);
    assert!(rp_open.implicit_thinking);

    let closed_prompt = "<｜hy_start:opensource｜>user<｜hy_middle:opensource｜>Hi<｜hy_end:opensource｜><｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource></think:opensource>";
    assert!(!detect_implicit_thinking(closed_prompt));
    let rp_closed = resolve_reasoning_parse(
        Some(false),
        ParserFamily::HyV4,
        &RenderedPrompt {
            text: closed_prompt.to_string(),
            implicit_thinking: false,
            image_count: 0,
            message_order: None,
        },
    );
    assert!(!rp_closed.parse_reasoning);
    assert!(!rp_closed.implicit_thinking);
}
