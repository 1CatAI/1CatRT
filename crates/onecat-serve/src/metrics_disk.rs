// SPDX-License-Identifier: LicenseRef-MITNC-1.0
use super::*;
pub(super) fn append(out: &mut String, stats: &EngineStats, escaped: &str) {
    for (name, kind, value) in [
        ("read_bytes_total", "counter", stats.disk.io.bytes_read),
        (
            "written_bytes_total",
            "counter",
            stats.disk.io.bytes_written,
        ),
        (
            "commit_batches_total",
            "counter",
            stats.disk.io.commit_batches,
        ),
        ("committed_records_total", "counter", stats.disk.io.writes),
        (
            "largest_commit_batch_records",
            "gauge",
            stats.disk.io.max_batch_records,
        ),
        ("rejected_records_total", "counter", stats.disk.io.rejected),
        ("dropped_rank_writes_total", "counter", stats.disk.dropped),
        ("failed_writes_total", "counter", stats.disk.failed_writes),
        ("orphan_records_total", "counter", stats.disk.orphan_records),
        (
            "unmapped_rank_captures_total",
            "counter",
            stats.disk.unmapped,
        ),
        (
            "reserved_kv_write_bytes",
            "gauge",
            stats.disk.reserved_kv_bytes,
        ),
        (
            "reserved_state_write_bytes",
            "gauge",
            stats.disk.reserved_state_bytes,
        ),
        ("lookup_busy_total", "counter", stats.disk.lookup.busy),
        (
            "lookup_missing_chain_total",
            "counter",
            stats.disk.lookup.chain,
        ),
        (
            "lookup_missing_boundary_total",
            "counter",
            stats.disk.lookup.boundary,
        ),
        ("lookup_budget_total", "counter", stats.disk.lookup.budget),
        (
            "lookup_not_better_total",
            "counter",
            stats.disk.lookup.not_better,
        ),
        (
            "lookup_read_failure_total",
            "counter",
            stats.disk.lookup.read,
        ),
        (
            "lookup_verified_total",
            "counter",
            stats.disk.lookup.verified,
        ),
        (
            "lookup_last_requested_blocks",
            "gauge",
            stats.disk.lookup.last_requested_blocks,
        ),
        (
            "lookup_last_contiguous_blocks",
            "gauge",
            stats.disk.lookup.last_contiguous_blocks,
        ),
        (
            "lookup_last_boundary_blocks",
            "gauge",
            stats.disk.lookup.last_boundary_blocks,
        ),
        ("used_bytes", "gauge", stats.disk.used),
    ] {
        let _ = writeln!(
            out,
            "# TYPE onecat_prefix_disk_{name} {kind}\nonecat_prefix_disk_{name}{{model=\"{escaped}\"}} {value}"
        );
    }
    for (name, values) in [
        ("rank_restored_blocks_total", stats.disk.restored_blocks),
        ("rank_restored_boundaries_total", stats.disk.restored_states),
    ] {
        let _ = writeln!(out, "# TYPE onecat_prefix_disk_{name} counter");
        for (rank, value) in values.iter().enumerate() {
            let _ = writeln!(
                out,
                "onecat_prefix_disk_{name}{{model=\"{escaped}\",rank=\"{rank}\"}} {value}"
            );
        }
    }
}
