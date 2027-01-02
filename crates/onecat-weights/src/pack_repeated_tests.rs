// SPDX-License-Identifier: LicenseRef-MITNC-1.0

use std::fs;

use serde_json::json;

use super::*;
use crate::auto_pack::{HfPackOptions, pack_hf_safetensors_with_options};
use crate::onecw_writer::OnecwFile;
use crate::pack_qwen4::tests::{TmpGuard, bf16, write_st};

/// A model of six layers that differ by `seeds`.
fn checkpoint(dir: &std::path::Path, seeds: [f32; 6]) {
    fs::create_dir_all(dir).unwrap();
    let cfg = json!({
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "text_config": {
            "hidden_size": 16, "vocab_size": 32, "num_hidden_layers": 6, "num_attention_heads": 2,
            "num_key_value_heads": 2, "head_dim": 8, "num_experts": 2, "moe_intermediate_size": 16,
            "shared_expert_intermediate_size": 8, "layer_types": vec!["full_attention"; 6],
            "eos_token_id": 248044
        }
    });
    fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
    let values = |n: usize, seed: f32| {
        bf16(
            &(0..n)
                .map(|i| seed * (i % 7 + 1) as f32)
                .collect::<Vec<f32>>(),
        )
    };
    let mut t = vec![
        (
            "model.embed_tokens.weight".to_string(),
            vec![32, 16],
            values(512, 1.0),
        ),
        ("model.norm.weight".to_string(), vec![16], values(16, 1.0)),
        ("lm_head.weight".to_string(), vec![32, 16], values(512, 1.0)),
    ];
    for (i, seed) in seeds.into_iter().enumerate() {
        for name in ["input_layernorm", "post_attention_layernorm"] {
            t.push((
                format!("model.layers.{i}.{name}.weight"),
                vec![16],
                values(16, 1.0),
            ));
        }
        for name in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            let n = format!("model.layers.{i}.self_attn.{name}.weight");
            t.push((n, vec![16, 16], values(256, 1.0)));
        }
        t.push((
            format!("model.layers.{i}.mlp.gate.weight"),
            vec![2, 16],
            values(32, 1.0),
        ));
        for e in 0..2 {
            for (name, shape) in [
                ("gate_proj", vec![16, 16]),
                ("up_proj", vec![16, 16]),
                ("down_proj", vec![16, 16]),
            ] {
                // Only the last expert tells two layers apart.
                let s = if e == 1 && name == "down_proj" {
                    seed
                } else {
                    1.0
                };
                let n = format!("model.layers.{i}.mlp.experts.{e}.{name}.weight");
                t.push((n, shape, values(256, s)));
            }
        }
    }
    let items: Vec<_> = t
        .iter()
        .map(|(n, s, b)| (n.as_str(), "BF16", s.clone(), b.clone()))
        .collect();
    write_st(&dir.join("model.safetensors"), &items);
}

#[test]
fn a_layer_with_the_same_bytes_is_found_and_one_that_differs_is_not() {
    let tmp = TmpGuard::new("repeat_find");
    let dir = tmp.0.join("model");
    checkpoint(&dir, [1.0, 2.0, 3.0, 2.0, 2.0, 1.5]);
    let store = RawSafetensorsStore::open(&dir).unwrap();
    let all = repeated_layers(&store, "model", 6, |_, _| true).unwrap();
    assert_eq!(all, [None, None, None, Some(1), Some(1), None]);
    // Layers of another kind are never taken for the same.
    let kinds = repeated_layers(&store, "model", 6, |a, b| a % 2 == b % 2).unwrap();
    assert_eq!(kinds, [None, None, None, Some(1), None, None]);
}

#[test]
fn repeated_layers_take_no_room_and_read_the_first_ones_bytes() {
    let tmp = TmpGuard::new("repeat_pack");
    let pack = |name: &str, seeds| {
        let (dir, out) = (tmp.0.join(name), tmp.0.join(format!("{name}_out")));
        checkpoint(&dir, seeds);
        let opts = HfPackOptions {
            tp_size: 2,
            ..Default::default()
        };
        pack_hf_safetensors_with_options(&dir, &out, &opts).unwrap();
        OnecwFile::read_metadata(&out.join("rank1.1cw")).unwrap().2
    };
    let plain = pack("plain", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let twice = pack("twice", [1.0, 2.0, 3.0, 2.0, 5.0, 6.0]);
    assert_eq!(plain.tensors.len(), twice.tensors.len());
    assert!(twice.arena_bytes < plain.arena_bytes);

    let (first, again) = first_and_again(&twice.tensors);
    assert_eq!(first.len() + again.len(), twice.tensors.len());
    assert!(!again.is_empty());
    for (name, of) in &again {
        assert_eq!(name.replace("layers.3.", "layers.1."), *of);
        let get = |n: &str| twice.tensors.iter().find(|t| t.name == n).unwrap();
        let (a, b) = (get(name), get(of));
        assert_eq!(
            (a.offset, a.nbytes, &a.shape, &a.layout),
            (b.offset, b.nbytes, &b.shape, &b.layout)
        );
    }
    let sharded = |n: usize| {
        let head = format!("layers.{n}.");
        twice
            .tensors
            .iter()
            .filter(|t| !t.replicated && t.name.starts_with(&head))
            .count()
    };
    assert_eq!(again.len(), sharded(1));
    assert!(first_and_again(&plain.tensors).1.is_empty());
}
