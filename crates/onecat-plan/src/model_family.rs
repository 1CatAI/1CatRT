// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
use super::ModelFamily;

pub fn is_minicpmo(arch: &str, model_type: &str) -> bool {
    arch.eq_ignore_ascii_case("MiniCPMO") || model_type.eq_ignore_ascii_case("minicpmo")
}

/// Align local LM head rows to the projection tiles through TP8.
pub fn aligned_vocab_size(rows: usize) -> anyhow::Result<usize> {
    rows.checked_next_multiple_of(256)
        .filter(|&n| n > 0 && n <= i32::MAX as usize)
        .ok_or_else(|| anyhow::anyhow!("invalid vocabulary size {rows}"))
}

pub(super) fn detect_family(arch: &str, model_type: &str, num_experts: usize) -> ModelFamily {
    let a = arch.to_ascii_lowercase();
    let m = model_type.to_ascii_lowercase();
    if a.contains("mistral5")
        || m.contains("mistral5")
        || a.contains("nemochonk")
        || m.contains("nemochonk")
    {
        ModelFamily::Mistral5
    } else if a.contains("gemma4") || m.contains("gemma4") {
        ModelFamily::Gemma4
    } else if a.contains("muse_glimmer")
        || a.contains("museglimmer")
        || m.contains("muse_glimmer")
        || m.contains("museglimmer")
    {
        ModelFamily::MuseGlimmer
    } else if a.contains("qwen4")
        || m.contains("qwen4")
        || ((is_minicpmo(arch, model_type)
            || a.contains("qwen3_5")
            || a.contains("qwen3_6")
            || m.contains("qwen3_5")
            || m.contains("qwen3_6"))
            && num_experts > 0)
    {
        ModelFamily::Qwen4Moe
    } else if a.contains("glm_loop") || a.contains("glmloop") || m.contains("glm_loop") {
        ModelFamily::GlmLoop
    } else if a.contains("deepseek") || m.contains("deepseek") {
        ModelFamily::DeepseekV41
    } else if a.contains("inkling") || m.contains("inkling") {
        ModelFamily::Inkling2
    } else {
        ModelFamily::Qwen35Dense
    }
}
