// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! A long prompt pass in two parts of its rows, half a layer apart.
//!
//! Behind attention and behind the MLP every row travels twice between the GPUs: its partial sums go
//! to the rank that finishes the row, and the finished row goes to all ranks. With kernels that load
//! and store over NVLink no SM computes meanwhile, a fifth of a pass of 4,096 tokens on four V100s.
//! Here the copy engines carry the rows of one part (`onecat_ops::comm::rows_to_owners`,
//! `rows_to_all`) while the other part computes.
//!
//! All kernels run on one stream, in the order of `run_in_two_parts`: the same in every pass and on
//! every rank. The second part writes and reads its KV and its recurrent state of a block after the
//! first one, as a second pass would.

use std::cell::Cell;

use anyhow::Result;

/// The first part's rows are a multiple of this: full tiles, and full shares for the ranks.
const TILE: usize = 128;
/// The tiles that a V100 has room for at a time.
const WAVE: usize = 160;

/// What the dense matrices of a layer take for a number of rows. cuBLASLt cuts a product into tiles
/// of 128 rows by 128 columns, and the time goes by full waves of them: 2,176 rows of a matrix with
/// 2,304 columns take 0.71 ms, 2,304 rows take 1.03.
#[derive(Clone, Debug, Default)]
pub struct DenseCost {
    /// Tiles in 128 rows, and what a wave costs, in products summed up for one output and some more
    /// to begin and end.
    matrices: Vec<(usize, usize)>,
}

impl DenseCost {
    /// `matrices` are `(columns out, columns in)`.
    pub fn of(matrices: &[(usize, usize)]) -> Self {
        Self {
            matrices: matrices
                .iter()
                .map(|&(n, k)| (n.div_ceil(TILE), k + 264))
                .collect(),
        }
    }

    fn at(&self, rows: usize) -> usize {
        self.matrices
            .iter()
            .map(|&(tiles, wave)| (rows.div_ceil(TILE) * tiles).div_ceil(WAVE) * wave)
            .sum()
    }
}

/// Where a pass of `rows` rows is cut in two: where the dense matrices take least, and among such
/// rows nearest the middle. Neither part has less than a third of the rows, for its blocks have to
/// cover the other one's way. `None` below `min_rows`.
pub fn cut_row(rows: usize, min_rows: usize, dense: &DenseCost) -> Option<usize> {
    if rows < min_rows {
        return None;
    }
    (rows.div_ceil(3)..=rows * 2 / 3)
        .filter(|cut| cut.is_multiple_of(TILE))
        .min_by_key(|&cut| (dense.at(cut) + dense.at(rows - cut), rows.abs_diff(2 * cut)))
}

/// The most rows that `cut_row` gives a part of a pass of up to `max_rows` rows.
pub fn most_rows_of_a_part(max_rows: usize, dense: &DenseCost) -> usize {
    if dense.matrices.is_empty() {
        max_rows / 2 + TILE / 2
    } else {
        max_rows * 2 / 3
    }
}

/// The fewest rows a pass takes in two parts, `default` as measured for a model.
pub fn min_rows_in_parts(default: usize) -> usize {
    // EXPERIMENT ONLY: `ONECAT_PARTS_MIN=ROWS` moves it, 0 turns the parts off.
    static MIN: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    match *MIN.get_or_init(|| std::env::var("ONECAT_PARTS_MIN").ok()?.parse().ok()) {
        Some(0) => usize::MAX,
        Some(rows) => rows,
        None => default,
    }
}

/// What a model does with part `p` (0 or 1) of a pass. A block is what lies between two exchanges:
/// the attention or the MLP of a layer.
pub trait InTwoParts {
    /// Launches block `block` on the part's rows, down to their partial sums. Calls `middle` once
    /// between two launches, best where a third of the block has run: the other part's `finish`.
    fn compute(&self, p: usize, block: usize, middle: &dyn Fn() -> Result<()>) -> Result<()>;
    /// Sends the partial sums of the part's rows to their owners.
    fn send_sums(&self, p: usize) -> Result<()>;
    /// Waits for the peers' partial sums, finishes the own rows behind block `block` and sends them
    /// to all ranks.
    fn finish(&self, p: usize, block: usize) -> Result<()>;
    /// Waits until all rows of the part are in.
    fn arrive(&self, p: usize) -> Result<()>;
}

/// Runs blocks `0..blocks` of both parts. The input of the first block has arrived, or is on its way
/// (`arrive`). `before` is asked before the first part's block, from the second one on and once
/// behind the last: `true` gives the pass up, and `false` comes back.
pub fn run_in_two_parts(
    pass: &impl InTwoParts,
    blocks: usize,
    mut before: impl FnMut(usize) -> Result<bool>,
) -> Result<bool> {
    let compute = |p: usize, block: usize, finish: &dyn Fn() -> Result<()>| -> Result<()> {
        let done = Cell::new(false);
        let middle = || {
            if done.replace(true) { Ok(()) } else { finish() }
        };
        pass.compute(p, block, &middle)?;
        middle()
    };
    let (first, second) = (0, 1);
    pass.arrive(first)?;
    pass.arrive(second)?;
    for block in 0..blocks {
        if block > 0 && before(block)? {
            // Nothing may arrive in the buffers once the next pass uses them.
            pass.finish(second, block - 1)?;
            pass.arrive(second)?;
            return Ok(false);
        }
        // The first part computes while the second one's rows travel, then the other way round.
        compute(first, block, &|| match block {
            0 => Ok(()),
            _ => pass.finish(second, block - 1),
        })?;
        pass.send_sums(first)?;
        if block > 0 {
            pass.arrive(second)?;
        }
        compute(second, block, &|| pass.finish(first, block))?;
        pass.send_sums(second)?;
        pass.arrive(first)?;
    }
    if blocks > 0 {
        let given_up = before(blocks)?;
        pass.finish(second, blocks - 1)?;
        pass.arrive(second)?;
        return Ok(!given_up);
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use super::*;

    /// Writes down what is launched; `middle` is called in the blocks of `calls_middle` only.
    struct Log {
        launched: RefCell<Vec<String>>,
        calls_middle: fn(usize) -> bool,
    }

    impl Log {
        fn new(calls_middle: fn(usize) -> bool) -> Self {
            Self {
                launched: RefCell::default(),
                calls_middle,
            }
        }

        fn add(&self, what: String) -> Result<()> {
            self.launched.borrow_mut().push(what);
            Ok(())
        }
    }

    impl InTwoParts for Log {
        fn compute(&self, p: usize, block: usize, middle: &dyn Fn() -> Result<()>) -> Result<()> {
            self.add(format!("{p} begins {block}"))?;
            if (self.calls_middle)(block) {
                middle()?;
                middle()?;
            }
            self.add(format!("{p} ends {block}"))
        }
        fn send_sums(&self, p: usize) -> Result<()> {
            self.add(format!("{p} sends"))
        }
        fn finish(&self, p: usize, block: usize) -> Result<()> {
            self.add(format!("{p} finishes {block}"))
        }
        fn arrive(&self, p: usize) -> Result<()> {
            self.add(format!("{p} arrives"))
        }
    }

    #[test]
    fn a_pass_is_cut_in_the_middle_at_a_full_tile() {
        let any = DenseCost::default();
        assert_eq!(cut_row(4096, 1024, &any), Some(2048));
        assert_eq!(cut_row(4000, 1024, &any), Some(2048));
        assert_eq!(cut_row(1024, 1024, &any), Some(512));
        assert_eq!(cut_row(1023, 1024, &any), None);
        assert_eq!(cut_row(128, 1, &any), None);
        assert_eq!(cut_row(4096, usize::MAX, &any), None);
    }

    /// The four matrices of Muse Glimmer 1.5 30B on four cards.
    const GLIMMER: [(usize, usize); 4] = [(9984, 6656), (6656, 4992), (2304, 6656), (6656, 1024)];

    #[test]
    fn a_product_costs_what_its_full_waves_cost() {
        let qkvg = DenseCost::of(&GLIMMER[2..3]);
        // 18 tiles a row of tiles: 17 rows of them are two waves, 18 are three.
        assert_eq!(qkvg.at(2049), qkvg.at(2176));
        assert_eq!(2 * qkvg.at(2304), 3 * qkvg.at(2176));
        // Measured for all four, in microseconds.
        let all = DenseCost::of(&GLIMMER);
        for (rows, us) in [
            (768, 2171),
            (1024, 2847),
            (1536, 4242),
            (2560, 7072),
            (4096, 11050),
        ] {
            let off = all.at(rows) as f64 * 0.0511 / us as f64;
            assert!((0.95..1.01).contains(&off), "{rows} rows: {off}");
        }
    }

    #[test]
    fn a_cut_leaves_full_waves_and_covers_the_other_part() {
        let dense = DenseCost::of(&GLIMMER);
        // 1,024 and 1,536 rows take 7.1 ms a layer, twice 1,280 take 7.7.
        assert_eq!(cut_row(2560, 1024, &dense), Some(1024));
        assert_eq!(cut_row(3328, 1024, &dense), Some(1536));
        assert_eq!(cut_row(4096, 1024, &dense), Some(2048));
        for cost in [&dense, &DenseCost::default()] {
            for rows in 1024..=4096 {
                let cut = cut_row(rows, 1024, cost).expect("long enough");
                let most = most_rows_of_a_part(4096, cost);
                assert!(
                    cut.is_multiple_of(128) && cut <= most && rows - cut <= most,
                    "{rows}"
                );
                assert!(3 * cut >= rows && 3 * (rows - cut) >= rows, "{rows}");
            }
        }
    }

    #[test]
    fn one_part_computes_while_the_other_ones_rows_travel() {
        let log = Log::new(|_| true);
        assert!(run_in_two_parts(&log, 2, |_| Ok(false)).expect("runs"));
        assert_eq!(
            *log.launched.borrow(),
            [
                "0 arrives",
                "1 arrives",
                "0 begins 0",
                "0 ends 0",
                "0 sends",
                "1 begins 0",
                "0 finishes 0",
                "1 ends 0",
                "1 sends",
                "0 arrives",
                "0 begins 1",
                "1 finishes 0",
                "0 ends 1",
                "0 sends",
                "1 arrives",
                "1 begins 1",
                "0 finishes 1",
                "1 ends 1",
                "1 sends",
                "0 arrives",
                "1 finishes 1",
                "1 arrives",
            ]
        );
    }

    /// Whatever the blocks do, a part's block begins only when the part has all rows of the block
    /// before, and its sums leave once.
    #[test]
    fn each_part_goes_through_its_blocks_in_order() {
        for calls_middle in [|_| true, |_| false, |b| b % 2 == 0] as [fn(usize) -> bool; 3] {
            for blocks in 0..5 {
                let log = Log::new(calls_middle);
                assert!(run_in_two_parts(&log, blocks, |_| Ok(false)).expect("runs"));
                for p in 0..2 {
                    let mine: Vec<_> = log
                        .launched
                        .borrow()
                        .iter()
                        .filter_map(|l| l.strip_prefix(&format!("{p} ")).map(str::to_owned))
                        .collect();
                    let mut want = vec!["arrives".to_owned()];
                    for b in 0..blocks {
                        want.push(format!("begins {b}"));
                        want.push(format!("ends {b}"));
                        want.push("sends".to_owned());
                        want.push(format!("finishes {b}"));
                        want.push("arrives".to_owned());
                    }
                    assert_eq!(mine, want, "part {p} of {blocks} blocks");
                }
            }
        }
    }

    #[test]
    fn a_pass_that_is_given_up_leaves_nothing_on_its_way() {
        let log = Log::new(|_| true);
        let asked = RefCell::new(Vec::new());
        let done = run_in_two_parts(&log, 4, |b| {
            asked.borrow_mut().push(b);
            Ok(b == 2)
        });
        assert!(!done.expect("ends well"));
        assert_eq!(*asked.borrow(), [1, 2]);
        let launched = log.launched.borrow();
        assert_eq!(launched.last().map(String::as_str), Some("1 arrives"));
        for p in 0..2 {
            let count = |what: &str| {
                let what = format!("{p} {what}");
                launched.iter().filter(|l| l.starts_with(&what)).count()
            };
            assert_eq!((count("sends"), count("finishes")), (2, 2));
            assert_eq!(count("arrives"), 3);
        }
    }
}
