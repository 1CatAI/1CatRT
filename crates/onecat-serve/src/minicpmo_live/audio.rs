// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! One GPU-owned encoder and one ordered input stream per worker.
use crate::realtime_audio::AudioBridgeConfig;
use anyhow::{Context, Result, ensure};
use onecat_engine::OnecatEngine;
use onecat_vision::{MiniCpmOAudioTower, MiniCpmOStreamingMel, VisionArch};
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc, oneshot};

#[derive(Clone)]
pub(crate) struct AudioWorker {
    tx: mpsc::Sender<Job>,
    slot: Arc<Semaphore>,
}

struct Job {
    id: String,
    pcm: Vec<u8>,
    result: oneshot::Sender<Result<Encoded>>,
}

pub(super) struct Encoded {
    pub embeds_fp16: Arc<Vec<u16>>,
    pub num_tokens: usize,
    pub encode_ms: f64,
}

impl AudioWorker {
    pub(crate) fn load(
        cfg: &AudioBridgeConfig,
        engine: &OnecatEngine,
        arch: VisionArch,
    ) -> Result<Option<Self>> {
        let Some(dir) = cfg.minicpmo_omni_dir.clone() else {
            return Ok(None);
        };
        ensure!(
            arch == VisionArch::MiniCpmO && engine.has_vision_tower(),
            "MiniCPM-o duplex requires a MiniCPM-o pack with its vision tower"
        );
        let device = cfg
            .audio_device_id
            .or_else(|| engine.plan().devices.last().copied())
            .context("missing audio device")?;
        let hidden = engine.model_config().hidden_size;
        let (tx, mut rx) = mpsc::channel::<Job>(1);
        let (ready, init) = std::sync::mpsc::sync_channel(1);
        std::thread::Builder::new()
            .name("minicpmo-audio".into())
            .spawn(move || {
                let mut tower = match MiniCpmOAudioTower::load(device, &dir) {
                    Ok(tower) => tower,
                    Err(err) => {
                        let _ = ready.send(Err(err));
                        return;
                    }
                };
                if ready.send(Ok(tower.text_hidden())).is_err() {
                    return;
                }
                let mut mel = MiniCpmOStreamingMel::default();
                let mut active = None;
                while let Some(job) = rx.blocking_recv() {
                    if job.result.is_closed() {
                        continue;
                    }
                    if active.as_ref() != Some(&job.id) {
                        mel.reset();
                        tower.reset_cache();
                        active = Some(job.id);
                    }
                    let _ = job.result.send(encode_unit(&mut tower, &mut mel, &job.pcm));
                }
            })?;
        ensure!(
            init.recv()
                .context("audio worker exited during initialization")??
                == hidden,
            "audio projector width does not match the language model"
        );
        Ok(Some(Self {
            tx,
            slot: Arc::new(Semaphore::new(1)),
        }))
    }

    pub(super) fn claim_stream(&self) -> Result<OwnedSemaphorePermit> {
        self.slot
            .clone()
            .try_acquire_owned()
            .context("native audio stream already in use")
    }

    pub(super) async fn encode(&self, id: String, pcm: Vec<u8>) -> Result<Encoded> {
        let (result, rx) = oneshot::channel();
        self.tx
            .send(Job { id, pcm, result })
            .await
            .context("audio worker closed")?;
        rx.await.context("audio worker exited")?
    }
}

fn encode_unit(
    tower: &mut MiniCpmOAudioTower,
    mel: &mut MiniCpmOStreamingMel,
    bytes: &[u8],
) -> Result<Encoded> {
    let start = Instant::now();
    ensure!(
        bytes.len() == 2 * mel.required_chunk_samples(),
        "invalid audio unit size"
    );
    let pcm: Vec<_> = bytes
        .chunks_exact(2)
        .map(|b| f32::from(i16::from_le_bytes([b[0], b[1]])) / 32768.0)
        .collect();
    let (m, frames, prefix, suffix) = mel.push_chunk(&pcm, false)?;
    let (embeds, num_tokens) = tower.encode_mel_chunk(&m, frames, prefix, suffix, true)?;
    Ok(Encoded {
        embeds_fp16: Arc::new(embeds),
        num_tokens,
        encode_ms: start.elapsed().as_secs_f64() * 1000.0,
    })
}
