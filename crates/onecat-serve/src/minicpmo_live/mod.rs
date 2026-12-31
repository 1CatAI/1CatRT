// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Native MiniCPM-o duplex. The WebSocket remains readable during audio prefill,
//! decoding and tool calls. VAD never gates audio or initiates inference.

mod audio;
mod decode;
pub(crate) use audio::AudioWorker;

use anyhow::{Context, Result, ensure};
use axum::extract::ws::{Message, WebSocket};
use base64::Engine as _;
use futures::stream::SplitSink;
use serde_json::{Value, json};
use tokio::sync::{mpsc, oneshot, watch};
use uuid::Uuid;

use crate::ServeState;
use crate::realtime_turn::{LiveSession, SessionTurn, send_json};
use crate::realtime_types::{
    RealtimeSessionConfig, ev_error, ev_fn_args_done, ev_response_created, ev_text_delta_compat,
    infer_audio_sample_rate,
};
use crate::realtime_video::VadTransition;
use crate::vision_input::{DecodedMedia, VisionPixelBounds};

type Socket = SplitSink<WebSocket, Message>;
const MODE: &str = "minicpmo_duplex";
// Two CNN lookahead frames plus the centered STFT's right edge, aligned to 10ms hops.
const FIRST_BYTES: usize = 16_480 * 2;
const UNIT_BYTES: usize = 16_000 * 2;

// Identical PCM (especially silence) does not imply identical context-dependent embeddings.
pub(super) fn embedding_hash(embeds: &[u16]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    embeds.hash(&mut h);
    h.finish()
}

#[derive(Default)]
struct Framer {
    pcm: Vec<u8>,
    index: u64,
}

impl Framer {
    fn take(&mut self) -> Option<Vec<u8>> {
        let n = if self.index == 0 {
            FIRST_BYTES
        } else {
            UNIT_BYTES
        };
        if self.pcm.len() < n {
            return None;
        }
        self.index += 1;
        Some(self.pcm.drain(..n).collect())
    }
}

struct Unit {
    index: u64,
    epoch: u64,
    interrupted: bool,
    pcm: Vec<u8>,
    frame: Option<DecodedMedia>,
    events: Vec<SessionTurn>,
}

pub(super) enum Event {
    Ack(Value),
    Delta(u64, String),
    Call(u64, String, String, oneshot::Sender<()>),
    End(u64),
    Failed(String),
}

pub(super) struct Duplex {
    units: mpsc::Sender<Unit>,
    events: mpsc::Receiver<Event>,
    task: tokio::task::JoinHandle<()>,
    framer: Framer,
    epoch: watch::Sender<u64>,
    response: Option<String>,
    interrupted: bool,
    tool_window: Option<u64>,
}

impl Drop for Duplex {
    fn drop(&mut self) {
        self.task.abort();
    }
}

impl Duplex {
    async fn start(state: &ServeState, cfg: &RealtimeSessionConfig) -> Result<Self> {
        let (units, mut input) = mpsc::channel(3);
        let (output, events) = mpsc::channel(64);
        let (epoch, mut current) = watch::channel(0);
        let state = state.clone();
        let cfg = cfg.clone();
        // Build cold tokenizer/grammar caches before acknowledging the session.
        // The first action must not stall audio decoding past its tool window.
        let mut decoder = tokio::task::spawn_blocking(move || decode::Decoder::new(&state, &cfg))
            .await
            .context("duplex initialization failed")??;
        let task = tokio::spawn(async move {
            while let Some(unit) = input.recv().await {
                if let Err(err) = decoder.run(unit, &output, &mut current).await {
                    let _ = output.send(Event::Failed(err.to_string())).await;
                    break;
                }
            }
        });
        Ok(Self {
            units,
            events,
            task,
            framer: Framer::default(),
            epoch,
            response: None,
            interrupted: false,
            tool_window: None,
        })
    }

    async fn finish(&mut self, ws: &mut Socket, status: &str) -> bool {
        let Some(id) = self.response.take() else {
            return true;
        };
        send_json(
            ws,
            &json!({"type":"response.done", "response":{
                "object":"realtime.response", "id":id, "status":status, "output":[]
            }}),
        )
        .await
    }

    async fn interrupt(&mut self, ws: &mut Socket) -> bool {
        self.interrupted |= self.response.is_some();
        self.epoch.send_modify(|e| *e = e.wrapping_add(1));
        self.tool_window = None;
        self.finish(ws, "cancelled").await
    }
}

pub(super) async fn next_event(stream: &mut Option<Duplex>) -> Event {
    match stream {
        None => std::future::pending().await,
        Some(d) => d
            .events
            .recv()
            .await
            .unwrap_or_else(|| Event::Failed("duplex worker closed".into())),
    }
}

fn tool_block_reason(window: Option<u64>, index: u64, speaking: bool) -> Option<&'static str> {
    match window {
        _ if speaking => Some("user_speaking"),
        None => Some("no_pending_utterance"),
        Some(last) if index > last => Some("expired"),
        Some(_) => None,
    }
}

pub(super) async fn emit(session: &mut LiveSession, ws: &mut Socket, event: Event) -> bool {
    let Some(d) = &mut session.duplex else {
        return false;
    };
    let epoch = match &event {
        Event::Ack(msg) => return send_json(ws, msg).await,
        Event::Failed(err) => {
            send_json(ws, &ev_error("duplex_failed", err)).await;
            return false;
        }
        Event::Delta(e, _) | Event::Call(e, ..) | Event::End(e) => *e,
    };
    if epoch != *d.epoch.borrow() {
        return true;
    }
    if matches!(event, Event::End(_)) {
        return d.finish(ws, "completed").await;
    }
    if let Event::Call(_, name, ..) = &event {
        if let Some(reason) = tool_block_reason(
            d.tool_window,
            d.framer.index,
            session.audio_buf.is_in_speech(),
        ) {
            // Never forward rejected arguments. A late promise must be distinguishable
            // from an action actually submitted to the client.
            return send_json(
                ws,
                &json!({
                    "type": "duplex.tool.skipped", "name": name, "reason": reason,
                    "response_id": d.response, "unit_index": d.framer.index
                }),
            )
            .await;
        }
        d.tool_window = None;
    }
    if d.response.is_none() {
        let id = format!("resp_{}", Uuid::new_v4().simple());
        if !send_json(ws, &ev_response_created(&id)).await {
            return false;
        }
        d.response = Some(id);
    }
    let Some(id) = &d.response else { return false };
    let item_id = format!("item_{id}");
    let msg = match event {
        Event::Delta(_, s) => ev_text_delta_compat(id, &item_id, &s, false),
        Event::Call(_, name, args, delivered) => {
            let call = ev_fn_args_done(
                id,
                &item_id,
                &format!("call_{}", Uuid::new_v4().simple()),
                &name,
                &args,
            );
            let sent = send_json(ws, &call).await;
            if sent {
                let _ = delivered.send(());
            }
            return sent;
        }
        _ => return true,
    };
    send_json(ws, &msg).await
}

fn validate(patch: &Value) -> Result<()> {
    ensure!(
        infer_audio_sample_rate(patch) == Some(16000)
            && patch.get("input_audio_format").and_then(Value::as_str) == Some("pcm16"),
        "minicpmo_duplex requires 16000 Hz mono pcm16"
    );
    ensure!(
        patch
            .pointer("/turn_detection/type")
            .and_then(Value::as_str)
            == Some("server_vad"),
        "minicpmo_duplex requires server_vad for interruption events"
    );
    let vad: crate::realtime_types::TurnDetectionConfig =
        serde_json::from_value(patch["turn_detection"].clone())
            .context("invalid server_vad settings")?;
    ensure!(
        (0.0..=1.0).contains(&vad.threshold) && vad.interrupt_response,
        "expected server_vad with interruption enabled and threshold in [0,1]"
    );
    ensure!(
        patch["modalities"] == json!(["text"]),
        "minicpmo_duplex outputs text and tool events only"
    );
    Ok(())
}

async fn enable(state: &ServeState, session: &mut LiveSession, patch: &Value) -> Result<()> {
    ensure!(
        state.minicpmo_audio.is_some(),
        "native MiniCPM-o audio input is unavailable"
    );
    ensure!(
        session.history.is_empty()
            && session.active.is_none()
            && session.stream_slot.is_none()
            && session.audio_buf.is_empty(),
        "start duplex in a fresh session"
    );
    validate(patch)?;
    let mut cfg = session.cfg.clone();
    cfg.apply_patch(patch);
    let permit = state
        .minicpmo_audio
        .as_ref()
        .context("audio input unavailable")?
        .claim_stream()?;
    session.duplex = Some(Duplex::start(state, &cfg).await?);
    session.stream_slot = Some(permit);
    Ok(())
}

pub(super) async fn route(
    state: &ServeState,
    session: &mut LiveSession,
    ws: &mut Socket,
    val: &Value,
    kind: &str,
) -> Option<bool> {
    if session.duplex.is_none() {
        if kind == "session.update"
            && val["session"]["audio_input_mode"] == MODE
            && let Err(err) = enable(state, session, &val["session"]).await
        {
            send_json(ws, &ev_error("duplex_unavailable", err.to_string())).await;
            return Some(false);
        }
        return None;
    }
    let d = session.duplex.as_mut()?;
    Some(match kind {
        "input_audio_buffer.append" => match append(session, ws, val).await {
            Ok(ok) => ok,
            Err(e) => {
                send_json(ws, &ev_error("duplex_input_failed", e.to_string())).await;
                false
            }
        },
        "input_audio_buffer.clear" => {
            if !d.interrupt(ws).await {
                return Some(false);
            }
            session.audio_buf.clear();
            session.history.clear();
            session.video_buf.clear();
            match Duplex::start(state, &session.cfg).await {
                Ok(new) => {
                    session.duplex = Some(new);
                    send_json(ws, &json!({"type":"input_audio_buffer.cleared"})).await
                }
                Err(e) => {
                    send_json(ws, &ev_error("duplex_unavailable", e.to_string())).await;
                    false
                }
            }
        }
        "response.cancel" => d.interrupt(ws).await,
        // Carry standalone events and completed tool results into the next audio unit.
        "response.create" => true,
        "session.update" | "input_audio_buffer.commit" => {
            send_json(
                ws,
                &ev_error(
                    "duplex_mode_conflict",
                    "native duplex consumes continuous PCM; open a fresh session to change modes",
                ),
            )
            .await
        }
        _ => return None,
    })
}

async fn append(session: &mut LiveSession, ws: &mut Socket, val: &Value) -> Result<bool> {
    let d = session.duplex.as_mut().context("duplex not initialized")?;
    let raw = val["audio"].as_str().context("missing audio")?;
    ensure!(raw.len() <= 48_000, "send at most one second per append");
    let bytes = base64::engine::general_purpose::STANDARD.decode(raw)?;
    ensure!(
        !bytes.is_empty() && bytes.len().is_multiple_of(2) && bytes.len() <= UNIT_BYTES,
        "invalid PCM16 chunk length"
    );
    let (_, transition) = session
        .audio_buf
        .append_pcm_chunk(&bytes, session.cfg.turn_detection.as_ref())?;
    match transition {
        VadTransition::SpeechStarted => {
            if !d.interrupt(ws).await
                || !send_json(ws, &json!({"type":"input_audio_buffer.speech_started"})).await
            {
                return Ok(false);
            }
        }
        VadTransition::SpeechStopped | VadTransition::SpeechDiscarded => {
            session.audio_buf.clear();
            // One short-lived tool opportunity per utterance. Silence, passive
            // screen updates and late tokens cannot repeatedly trigger a task.
            d.tool_window = matches!(transition, VadTransition::SpeechStopped)
                .then_some(d.framer.index.saturating_add(3));
            if !send_json(ws, &json!({"type":"input_audio_buffer.speech_stopped"})).await {
                return Ok(false);
            }
        }
        VadTransition::None => {}
    }
    d.framer.pcm.extend_from_slice(&bytes);
    if let Some(pcm) = d.framer.take() {
        let bounds = VisionPixelBounds {
            min_pixels: session.cfg.video.min_pixels,
            max_pixels: session.cfg.video.max_pixels,
        };
        let frame = session
            .video_buf
            .drain_frames(bounds)
            .pop()
            .map(|(_, item)| item);
        let events = std::mem::take(&mut session.history);
        let unit = Unit {
            index: d.framer.index,
            epoch: *d.epoch.borrow(),
            interrupted: std::mem::take(&mut d.interrupted),
            pcm,
            frame,
            events,
        };
        d.units.try_send(unit).map_err(|_| {
            anyhow::anyhow!("duplex queue full or closed; reconnect to reset the audio stream")
        })?;
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn late_tools_are_distinct_from_interruptions_and_duplicates() {
        assert_eq!(tool_block_reason(Some(11), 11, false), None);
        assert_eq!(tool_block_reason(Some(11), 15, false), Some("expired"));
        assert_eq!(tool_block_reason(Some(11), 10, true), Some("user_speaking"));
        assert_eq!(
            tool_block_reason(None, 9, false),
            Some("no_pending_utterance")
        );
    }

    #[test]
    fn arbitrary_packet_boundaries_preserve_every_sample() {
        let mut buf = Framer::default();
        let pcm: Vec<u8> = (0..FIRST_BYTES + UNIT_BYTES * 3)
            .map(|i| (i % 251) as u8)
            .collect();
        let mut out = Vec::new();
        for pkt in pcm.chunks(1280) {
            buf.pcm.extend_from_slice(pkt);
            if let Some(unit) = buf.take() {
                assert_eq!(
                    unit.len(),
                    if out.is_empty() {
                        FIRST_BYTES
                    } else {
                        UNIT_BYTES
                    }
                );
                out.extend(unit);
            }
        }
        assert_eq!(out, pcm);
        assert_eq!(buf.index, 4);
    }

    #[test]
    fn explicit_pcm_contract() {
        let mut cfg = json!({"input_audio_sample_rate":16000,"input_audio_format":"pcm16","modalities":["text"],"turn_detection":{"type":"server_vad"}});
        assert!(validate(&cfg).is_ok());
        cfg["turn_detection"]["threshold"] = json!("invalid");
        assert!(validate(&cfg).is_err());
        cfg["turn_detection"] = json!({"type":"server_vad","interrupt_response":false});
        assert!(validate(&cfg).is_err());
        cfg["turn_detection"] = json!({"type":"server_vad"});
        cfg["input_audio_sample_rate"] = json!(24000);
        assert!(validate(&cfg).is_err());
    }
}
