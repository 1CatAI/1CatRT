// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Engram Graft Layer-1 host configuration.

use std::path::PathBuf;
use std::sync::Arc;

use crate::ModelConfig;
use crate::model_config::ModelSources;

/// Engram Graft (Layer-1) host configuration. Carried on `ModelSources` so no
/// field needs to be added to the 25-field `EngineConfig`.
#[derive(Debug, Clone, PartialEq)]
pub struct EngramGraftConfig {
    pub adapter_path: PathBuf,
    pub tables_dir: PathBuf,
    pub alpha: f32,
}

impl ModelConfig {
    /// Attaches an Engram Graft config, preserving existing source dirs.
    pub fn with_engram_graft(&mut self, cfg: EngramGraftConfig) {
        self.sources = Arc::new(ModelSources {
            model_dir: self.sources.model_dir.clone(),
            pack_dir: self.sources.pack_dir.clone(),
            engram_graft: Some(cfg),
        });
    }
}
