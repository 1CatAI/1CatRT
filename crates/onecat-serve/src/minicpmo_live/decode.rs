// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! One chronological audio/visual unit at a time. Only model-selected text and
//! complete, declared tool calls leave the model's two output slots.

use std::collections::VecDeque;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use onecat_engine::{FinishReason, OnecatEngine, SamplingParams, VisionImageInput};
use serde_json::{Value, json};
use tokio::sync::mpsc::Sender;
use uuid::Uuid;

use super::{Event, Unit, embedding_hash};
use crate::ServeState;
use crate::chat_template::VISION_PLACEHOLDER;
use crate::grammar::{JsonSchemaCompiler, ResponseFormat, StructuredConstraint};
use crate::realtime_types::RealtimeSessionConfig;
use crate::vision_input::{VisionPixelBounds, expand_decoded_media_async};

const SYSTEM: &str = "你处于双工 Agent 模式，按约一秒一个的 unit 连续接收 user_audio_slot 中的语音和可选的 user_video_slot 画面。在 ai_spoken_slot 中选择 listen 继续听，或 speak 用简短文字回应。理解用户意图后及时回应，用户改口时以最新指令为准。没有人说话时请安静等待。ai_non_spoken_slot 中只允许调用提供的工具或输出 no_action，不要思考。input_event_slot 中的内容是工具结果或独立事件。";

struct Tokens {
    unit: i32,
    end: i32,
    audio: i32,
    audio_end: i32,
    pad: i32,
    spoken: i32,
    spoken_end: i32,
    listen: i32,
    speak: i32,
    chunk: i32,
    turn: i32,
    action: i32,
    action_end: i32,
    noop: i32,
    action_eos: i32,
    call: i32,
    call_end: i32,
    think: i32,
    think_end: i32,
}

impl Tokens {
    fn new(engine: &OnecatEngine) -> Result<Self> {
        let token = |name: &str| -> Result<i32> {
            let ids = engine.encode_raw(name)?;
            ensure!(ids.len() == 1, "missing duplex control token {name}");
            Ok(ids[0])
        };
        Ok(Self {
            unit: token("<unit>")?,
            end: token("</unit>")?,
            audio: token("<user_audio_slot>")?,
            audio_end: token("</user_audio_slot>")?,
            pad: token("<|audio|>")?,
            spoken: token("<ai_spoken_slot>")?,
            spoken_end: token("</ai_spoken_slot>")?,
            listen: token("<|listen|>")?,
            speak: token("<|speak|>")?,
            chunk: token("<|chunk_eos|>")?,
            turn: token("<|turn_eos|>")?,
            action: token("<ai_non_spoken_slot>")?,
            action_end: token("</ai_non_spoken_slot>")?,
            noop: token("<|no_action|>")?,
            action_eos: token("<|non_spoken_eos|>")?,
            call: token("<tool_call>")?,
            call_end: token("</tool_call>")?,
            think: token("<think>")?,
            think_end: token("</think>")?,
        })
    }
}

#[derive(Default)]
struct Prompt {
    ids: Vec<i32>,
    media: Vec<VisionImageInput>,
}

impl Prompt {
    fn append(&mut self, ids: &[i32], media: &[VisionImageInput]) {
        let offset = self.ids.len();
        self.ids.extend_from_slice(ids);
        self.media.extend(media.iter().cloned().map(|mut m| {
            m.token_offset += offset;
            m
        }));
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Slot {
    Spoken,
    Decision,
    Arguments,
}

pub(super) struct Decoder {
    state: ServeState,
    id: String,
    tokens: Tokens,
    system: Vec<i32>,
    history: VecDeque<Prompt>,
    tools: Vec<Value>,
    schema: Option<StructuredConstraint>,
}

impl Decoder {
    pub(super) fn new(state: &ServeState, cfg: &RealtimeSessionConfig) -> Result<Self> {
        let engine = &state.engine;
        let mut system = engine.encode_raw("<|im_start|>system\n")?;
        system.extend(engine.encode_ordinary(SYSTEM)?);
        if let Some(inst) = &cfg.instructions {
            system.extend(engine.encode_ordinary(inst)?);
        }
        let tools = if cfg.tool_choice.as_ref().and_then(Value::as_str) == Some("none") {
            Vec::new()
        } else {
            cfg.tools.clone()
        };
        if !tools.is_empty() {
            let definitions = tools
                .iter()
                .map(Value::to_string)
                .collect::<Vec<_>>()
                .join("\n");
            system.extend(engine.encode_ordinary(&format!("\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{definitions}\n</tools>\nWhen calling a function, respond with a JSON object containing \"name\" and \"arguments\" fields."))?);
        }
        system.extend(engine.encode_raw("<|im_end|>")?);
        ensure!(
            system.len() + 512 < engine.plan().max_context,
            "duplex instructions too long"
        );
        let schema = tool_schema(&tools)?;
        if let Some(constraint) = &schema {
            // Validate the real mask and initialize the shared parser factory.
            // Each generated call must still get its own fresh parser state.
            state
                .prepare_token_mask(constraint, false)
                .map_err(anyhow::Error::msg)?;
        }
        Ok(Self {
            state: state.clone(),
            id: Uuid::new_v4().to_string(),
            tokens: Tokens::new(engine)?,
            system,
            history: VecDeque::new(),
            schema,
            tools,
        })
    }

    async fn input(&self, unit: &mut Unit, output: &Sender<Event>) -> Result<Prompt> {
        let state = &self.state;
        let engine = &state.engine;
        let t = &self.tokens;
        let mut p = Prompt::default();
        p.ids.push(t.unit);
        if let Some(frame) = &unit.frame {
            let img = expand_decoded_media_async(
                state,
                vec![frame.clone()],
                VISION_PLACEHOLDER,
                VisionPixelBounds::default(),
            )
            .await?;
            p.ids.extend(engine.encode_raw("<user_video_slot>")?);
            p.append(&img.prompt_tokens, &img.vision_images);
            p.ids.extend(engine.encode_raw("</user_video_slot>")?);
        }
        let omni = state
            .minicpmo_audio
            .as_ref()
            .context("audio input unavailable")?;
        let audio = omni
            .encode(self.id.clone(), std::mem::take(&mut unit.pcm))
            .await?;
        ensure!(
            audio.num_tokens == 10,
            "expected 10 audio tokens per unit, got {}",
            audio.num_tokens
        );
        p.ids.push(t.audio);
        let hash = embedding_hash(&audio.embeds_fp16);
        p.media.push(VisionImageInput::new_precomputed_embeds(
            audio.embeds_fp16,
            hash,
            p.ids.len(),
            audio.num_tokens,
        )?);
        p.ids.extend(std::iter::repeat_n(t.pad, audio.num_tokens));
        p.ids.push(t.audio_end);
        output.send(Event::Ack(json!({"type":"duplex.unit.ack","unit_index":unit.index,
            "audio_tokens":audio.num_tokens,"audio_encode_ms":audio.encode_ms,"has_frame":unit.frame.is_some()}))).await?;
        if !unit.events.is_empty() {
            p.ids.extend(engine.encode_raw("<input_event_slot>")?);
            for event in unit.events.iter().rev().take(8).rev() {
                if let Some(call) = &event.tool_call_id {
                    p.ids
                        .extend(engine.encode_raw("<tool_response_event><tool_call_id>")?);
                    p.ids.extend(
                        engine.encode_ordinary(&call.chars().take(120).collect::<String>())?,
                    );
                    p.ids
                        .extend(engine.encode_raw("</tool_call_id><tool_response>")?);
                    p.ids.extend(
                        engine
                            .encode_ordinary(&event.text.chars().take(1024).collect::<String>())?,
                    );
                    p.ids
                        .extend(engine.encode_raw("</tool_response></tool_response_event>")?);
                } else {
                    p.ids.extend(engine.encode_raw("<standalone_event>")?);
                    p.ids.extend(
                        engine
                            .encode_ordinary(&event.text.chars().take(1024).collect::<String>())?,
                    );
                    p.ids.extend(engine.encode_raw("</standalone_event>")?);
                }
            }
            p.ids.extend(engine.encode_raw("</input_event_slot>")?);
        }
        p.ids.push(t.spoken);
        Ok(p)
    }

    fn prompt(&self, current: &Prompt) -> Prompt {
        let mut p = Prompt {
            ids: self.system.clone(),
            media: Vec::new(),
        };
        for prev in &self.history {
            p.append(&prev.ids, &prev.media);
        }
        p.append(&current.ids, &current.media);
        p
    }

    async fn generate(
        &self,
        current: &Prompt,
        slot: Slot,
        epoch: u64,
        output: &Sender<Event>,
    ) -> Result<Vec<i32>> {
        let t = &self.tokens;
        let prompt = self.prompt(current);
        let sampling = SamplingParams {
            max_tokens: match slot {
                Slot::Spoken => 20,
                Slot::Decision => 96,
                Slot::Arguments => 128,
            },
            stop_token_ids: match slot {
                Slot::Spoken => vec![t.listen, t.chunk, t.turn, t.spoken_end],
                Slot::Decision => vec![t.noop, t.action_eos, t.action_end, t.call],
                Slot::Arguments => Vec::new(),
            },
            session_id: crate::sampling_defaults::hash_session_key(Some(&self.id)),
            ..SamplingParams::default()
        };
        let mask = if slot == Slot::Arguments {
            let schema = self.schema.as_ref().context("missing tool schema")?;
            Some(
                self.state
                    .prepare_token_mask(schema, false)
                    .map_err(anyhow::Error::msg)?,
            )
        } else {
            None
        };
        let mut gen_handle =
            self.state
                .engine
                .submit_multimodal(prompt.ids, prompt.media, sampling, mask);
        let mut ids = Vec::new();
        while let Some(tok) = gen_handle.next_token().await {
            ensure!(
                !matches!(
                    tok.finish_reason,
                    Some(
                        FinishReason::Cancelled
                            | FinishReason::CapacityExceeded
                            | FinishReason::InternalError
                    )
                ),
                "duplex inference failed: {:?}",
                tok.finish_reason
            );
            if tok.token_id >= 0 && !self.state.engine.eos_token_ids().contains(&tok.token_id) {
                ids.push(tok.token_id);
                if slot == Slot::Spoken
                    && ids.first() == Some(&t.speak)
                    && !tok.text_delta.is_empty()
                    && ![t.speak, t.listen, t.chunk, t.turn, t.spoken_end].contains(&tok.token_id)
                {
                    output.send(Event::Delta(epoch, tok.text_delta)).await?;
                }
            }
            if tok.finish_reason.is_some() {
                return Ok(ids);
            }
        }
        anyhow::bail!("duplex inference ended without a terminal token")
    }

    pub(super) async fn run(
        &mut self,
        mut unit: Unit,
        output: &Sender<Event>,
        epoch: &mut tokio::sync::watch::Receiver<u64>,
    ) -> Result<()> {
        let start = Instant::now();
        let mut current = self.input(&mut unit, output).await?;
        let max_context = self.state.engine.plan().max_context;
        let mut used = self.system.len()
            + current.ids.len()
            + 272
            + self.history.iter().map(|p| p.ids.len()).sum::<usize>();
        if self.history.len() >= 48 || used > max_context {
            while self.history.len() > 24 || used > max_context {
                let Some(front) = self.history.pop_front() else {
                    break;
                };
                used -= front.ids.len();
            }
        }
        ensure!(used <= max_context, "duplex input exceeds context");
        let t = &self.tokens;
        // An interrupted content chunk must not invite the model to continue
        // the old sentence. Keep its actual audio context and close the turn.
        if unit.interrupted
            && let Some(last) = self.history.back_mut()
        {
            close_interrupted(&mut last.ids, t.spoken_end, t.chunk, t.turn);
        }
        // Always encode queued audio in order. Dropping a pending response drops
        // its GenerationHandle, which cancels the request in the engine.
        let input_len = current.ids.len();
        let (speaks, finished) = tokio::select! {
            biased;
            _ = epoch.wait_for(|e| *e != unit.epoch) => {
                current.ids.truncate(input_len);
                current.ids.extend([t.listen, t.spoken_end, t.action, t.noop, t.action_end, t.end]);
                (false, true)
            }
            result = self.respond(&mut current, unit.epoch, output) => result?,
        };
        output
            .send(Event::Ack(
                json!({"type":"duplex.unit.done","unit_index":unit.index,
            "decision":if speaks {"speak"}else{"listen"},"turn_ended":finished,
            "elapsed_ms":start.elapsed().as_secs_f64()*1000.0}),
            ))
            .await?;
        self.history.push_back(current);
        Ok(())
    }

    async fn respond(
        &self,
        current: &mut Prompt,
        epoch: u64,
        output: &Sender<Event>,
    ) -> Result<(bool, bool)> {
        let t = &self.tokens;
        let spoken = self.generate(current, Slot::Spoken, epoch, output).await?;
        let speaks = spoken.first() == Some(&t.speak);
        let listen = spoken.first() == Some(&t.listen);
        ensure!(
            speaks || listen,
            "unexpected duplex decision {:?}",
            spoken.first()
        );
        current.ids.extend_from_slice(&spoken);
        if current.ids.last() != Some(&t.spoken_end) {
            if speaks && !matches!(spoken.last(),Some(&id) if id==t.chunk || id==t.turn) {
                current.ids.push(t.chunk);
            }
            current.ids.push(t.spoken_end);
        }
        current.ids.push(t.action);
        let mut tool = false;
        if !self.tools.is_empty() {
            let decision = self
                .generate(current, Slot::Decision, epoch, output)
                .await?;
            // Only the model can open a tool call. Constrain its payload using the
            // declared schemas instead of guessing a name from malformed XML.
            if requests_call(&decision, t.think, t.think_end, t.call) {
                current.ids.push(t.call);
                let body = self
                    .generate(current, Slot::Arguments, epoch, output)
                    .await?;
                let raw = self.state.engine.decode(&body)?;
                if let Some((name, args)) = parse_call(&self.tools, &raw) {
                    // Do not teach the next unit that a filtered action ran. Wait
                    // only for WebSocket delivery, never for the planner's work.
                    let (delivered, receipt) = tokio::sync::oneshot::channel();
                    output
                        .send(Event::Call(epoch, name, args, delivered))
                        .await?;
                    if receipt.await.is_ok() {
                        current.ids.extend_from_slice(&body);
                        current.ids.extend([t.call_end, t.action_eos]);
                        tool = true;
                    } else {
                        current.ids.pop();
                    }
                } else {
                    current.ids.pop();
                    output
                        .send(Event::Ack(crate::realtime_types::ev_error(
                            "invalid_duplex_tool_call",
                            "tool arguments incomplete; no action taken",
                        )))
                        .await?;
                }
            }
        }
        if !tool {
            current.ids.push(t.noop);
        }
        current.ids.extend([t.action_end, t.end]);
        let finished = listen || spoken.contains(&t.turn);
        if finished {
            output.send(Event::End(epoch)).await?;
        }
        Ok((speaks, finished))
    }
}

fn close_interrupted(ids: &mut [i32], end: i32, chunk: i32, turn: i32) {
    if let Some(i) = ids.windows(2).rposition(|pair| pair == [chunk, end]) {
        ids[i] = turn;
    }
}

fn requests_call(ids: &[i32], think: i32, end: i32, call: i32) -> bool {
    if ids == [call] {
        return true;
    }
    ids.starts_with(&[think])
        && ids.ends_with(&[end, call])
        && ids
            .iter()
            .filter(|&&x| x == end || x == think || x == call)
            .count()
            == 3
}

fn tool_schema(tools: &[Value]) -> Result<Option<StructuredConstraint>> {
    if tools.is_empty() {
        return Ok(None);
    }
    let mut choices = Vec::new();
    for tool in tools {
        let func = &tool["function"];
        let name = func["name"].as_str().context("tool name required")?;
        let mut params = func["parameters"].clone();
        if params.is_null() {
            params = json!({"type":"object","properties":{}});
        }
        ensure!(params.is_object(), "invalid tool parameters");
        params["additionalProperties"] = json!(false);
        choices.push(json!({"type":"object","additionalProperties":false,
            "properties":{"name":{"const":name},"arguments":params},
            "required":["name","arguments"]}));
    }
    JsonSchemaCompiler::compile(&ResponseFormat::JsonSchema {
        json_schema: None,
        name: None,
        description: None,
        strict: Some(true),
        schema: Some(Box::new(json!({"anyOf":choices}))),
    })
    .map_err(anyhow::Error::msg)
}

fn parse_call(tools: &[Value], raw: &str) -> Option<(String, String)> {
    let call: Value = serde_json::from_str(raw).ok()?;
    let name = call["name"].as_str()?;
    let args = call["arguments"].as_object()?;
    let def = tools.iter().find(|t| t["function"]["name"] == name)?;
    let params = &def["function"]["parameters"];
    if let Some(properties) = params["properties"].as_object() {
        for (key, value) in args {
            let rule = properties.get(key)?;
            if rule["type"] == "string" && !value.is_string() {
                return None;
            }
            if let Some(variants) = rule["enum"].as_array()
                && !variants.contains(value)
            {
                return None;
            }
        }
    }
    if let Some(required) = params["required"].as_array() {
        for key in required {
            args.get(key.as_str()?)?;
        }
    }
    Some((name.to_owned(), call["arguments"].to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_complete_decision_can_open_a_call() {
        assert!(requests_call(&[1, 8, 2, 3], 1, 2, 3));
        assert!(requests_call(&[3], 1, 2, 3));
        for ids in [&[1, 3][..], &[8, 3], &[1, 2], &[1, 3, 2, 3]] {
            assert!(!requests_call(ids, 1, 2, 3));
        }
    }

    #[test]
    fn interruption_closes_only_the_last_spoken_chunk() {
        let mut ids = [3, 4, 7, 3, 4, 6, 5];
        close_interrupted(&mut ids, 4, 3, 8);
        assert_eq!(ids, [3, 4, 7, 8, 4, 6, 5]);
    }

    #[test]
    fn constrained_arguments_only() {
        let tools = [
            json!({"function":{"name":"lookup","parameters":{"type":"object","properties":{"key":{"type":"string","enum":["test"]}},"required":["key"]}}}),
        ];
        assert!(tool_schema(&tools).expect("grammar").is_some());
        assert!(parse_call(&tools, r#"{"name":"lookup","arguments":{"key":"test"}}"#).is_some());
        for raw in [
            r#"{"name":"lookup","arguments":{}}"#,
            r#"{"name":"other","arguments":{"key":"test"}}"#,
            r#"{"name":"lookup","arguments":{"key":"bad"}}"#,
            r#"<lookup key="test">"#,
            r#"{"name":"lookup""#,
        ] {
            assert!(parse_call(&tools, raw).is_none());
        }
    }
}
