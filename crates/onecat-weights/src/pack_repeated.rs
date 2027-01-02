// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Layers that a checkpoint holds more than once. Some models run a block of layers several times and
//! ship every pass as layers of its own (Agnes 3.1: three times the same four). Their weights are
//! packed once; the later layers are entries of the manifest that point to the first one's bytes, so
//! they take no room on disk or in the weight arena. Nothing else about such a layer is shared: it has
//! its own place in the model, its own KV pages and its own recurrent state.

use std::collections::{BTreeMap, HashMap};

use anyhow::Result;

use crate::format::OnecwTensorMeta;
use crate::loader::LoadedTensor;
use crate::st_reader::RawSafetensorsStore;

/// Bytes compared at a time.
const BLOCK: u64 = 4 << 20;

/// The tensors of one layer: name behind `layers.N.`, and the whole key.
type LayerKeys<'a> = Vec<(&'a str, &'a str)>;

/// For every layer the first earlier one with the same tensors, byte for byte, or `None`. A layer
/// that differs is found out by its first block, so a checkpoint without repeats costs a few reads.
pub(crate) fn repeated_layers(
    store: &RawSafetensorsStore,
    prefix: &str,
    num_layers: usize,
    same_kind: impl Fn(usize, usize) -> bool,
) -> Result<Vec<Option<usize>>> {
    let head = format!("{prefix}.layers.");
    let mut layers: BTreeMap<usize, LayerKeys> = BTreeMap::new();
    for key in store.keys() {
        let Some((n, name)) = key.strip_prefix(&head).and_then(|k| k.split_once('.')) else {
            continue;
        };
        if let Ok(n) = n.parse::<usize>() {
            layers.entry(n).or_default().push((name, key));
        }
    }
    layers.values_mut().for_each(|l| l.sort_unstable());
    let mut first_of: Vec<Option<usize>> = vec![None; num_layers];
    for i in 1..num_layers {
        let Some(mine) = layers.get(&i) else { continue };
        for j in (0..i).filter(|&j| first_of[j].is_none() && same_kind(i, j)) {
            if let Some(other) = layers.get(&j)
                && same_tensors(store, mine, other)?
            {
                first_of[i] = Some(j);
                break;
            }
        }
    }
    Ok(first_of)
}

fn same_tensors(store: &RawSafetensorsStore, a: &LayerKeys, b: &LayerKeys) -> Result<bool> {
    if a.len() != b.len() {
        return Ok(false);
    }
    for (&(name_a, key_a), &(name_b, key_b)) in a.iter().zip(b) {
        let (Some(x), Some(y)) = (store.meta(key_a), store.meta(key_b)) else {
            return Ok(false);
        };
        if name_a != name_b || x.dtype != y.dtype || x.shape != y.shape || x.byte_len != y.byte_len
        {
            return Ok(false);
        }
    }
    for (&(_, key_a), &(_, key_b)) in a.iter().zip(b) {
        let len = store.meta(key_a).map_or(0, |m| m.byte_len as u64);
        let mut at = 0;
        while at < len {
            let n = BLOCK.min(len - at) as usize;
            if store.read_part(key_a, at, n)? != store.read_part(key_b, at, n)? {
                return Ok(false);
            }
            at += n as u64;
        }
    }
    Ok(true)
}

/// The tensors of a manifest without those that lie where an earlier one does, and for each of these
/// its name with the earlier one's. What converts weights in place must see every place once.
pub(crate) fn first_and_again(
    tensors: &[OnecwTensorMeta],
) -> (Vec<OnecwTensorMeta>, Vec<(String, String)>) {
    let mut at: HashMap<u64, &str> = HashMap::new();
    let (mut first, mut again) = (Vec::with_capacity(tensors.len()), Vec::new());
    for t in tensors {
        match at.get(&t.offset).filter(|_| t.nbytes > 0) {
            Some(&of) => again.push((t.name.clone(), of.to_string())),
            None => {
                if t.nbytes > 0 {
                    at.insert(t.offset, &t.name);
                }
                first.push(t.clone());
            }
        }
    }
    (first, again)
}

/// Gives the repeated tensors the layout and shape that loading gave their first ones.
pub(crate) fn take_over(again: &[(String, String)], tensors: &mut HashMap<String, LoadedTensor>) {
    for (name, of) in again {
        if let Some(mut t) = tensors.get(of).cloned() {
            t.name.clone_from(name);
            tensors.insert(name.clone(), t);
        }
    }
}

#[cfg(test)]
#[path = "pack_repeated_tests.rs"]
mod tests;
