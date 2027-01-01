# Experimental file-backed text prefixes (single-node Qwen4 MoE TP2)

This is an opt-in extension to the normal serving scheduler, not the compiled-DP
L3 transfer planner. Pass the following in addition to your existing model, TP,
quantization, speculation and placement flags:

    --hicache-gb 4 --l3-nvme-gb 16 --l3-nvme-dir /srv/prefix-volume --l3-nvme-revision MODEL-KERNEL-DEPLOYMENT-ID

Those sizes are examples, not measured recommendations. The absolute directory must
already exist on a trusted local filesystem. Verify the device with `findmnt -T` and
configure your service manager to require the intended mount (e.g. RequiresMountsFor
plus an explicit expected UUID check): an empty directory underneath a missing
mount is still a directory. Use a private dedicated mount. Data are **not encrypted**:
access to the service account or backing device grants access to cached material.
Disable for multi-tenant data unless cache sharing is explicitly acceptable.
To roll back, remove all `--l3-nvme-*` options; leave the directory intact.

## Choose the backing medium explicitly

`--l3-nvme-io-profile ssd` (default when enabled) uses 128 KiB userspace buffers
and a single background writer. Up to 16 completed records share one directory
sync: commit on reaching 16 records, about 2 MiB staged, or 2 ms since the
first complete record, whichever comes first. This batches small header/payload
writes and namespace barriers; independent files need not be physically contiguous.
The timer is a batching target, not an admission latency guarantee.

`--l3-nvme-io-profile optane` keeps the same single writer but uses 8 KiB buffers
and commits each complete record immediately, without waiting for peers of other
records to accumulate. Both profiles reserve complete rank cohorts; overload drops
optional writes rather than waiting for file I/O. These are application queue
and buffering policies, not promises about the device's hardware queue depth.
Choose explicitly: virtual device names cannot reliably distinguish Optane from NAND.

Both profiles sync each data file before its rename and sync the parent directory
before publishing successful-write counters. The record format, checksums and
read verification are identical, so changing only the profile on restart does
not invalidate records. Compare deltas of `committed_records_total` and
`commit_batches_total`; `largest_commit_batch_records` reports the largest
completed group in this run. Measure cold/warm TTFT p50/p95/p99, per-rank
restores, drop rate, device await and writes for both policies on the same fixed
workload. No hardware speedup is asserted by the filesystem tests.

## What reaches disk

The writer snapshots a real L1-to-L2 eviction after the host copy completes; it does not wait for the host L2 slot itself to be evicted. Independent L1-to-L2 state demotions are also captured after D2H completion,
at the next join or before state-slot reuse. State attachment to already resident
L2 KV retries that exact KV block. Both rank slices must
arrive before a block or a recurrent-state record is written. **A short warm prompt
that never evicts may write nothing.** This does not flush every active prefix at
shutdown; zero disk hits after such a restart are correct. KV and hybrid boundaries
are separate records. A valid boundary plus its contiguous KV chain are required,
including the compatible MTP lookahead for a block. A new process rebuilds the
index independently. The writer checks lengths and per-rank checksums, enforces a
total record-byte quota (filesystem metadata is extra), uses one exclusive writer
per directory, and publishes only fully written records via rename. Damaged,
missing or partial records fall back to normal prefill. Snapshots are performance
hints, not backups.

The normal host cache, not a disk cache slot number, defines the Qwen4 serialized
layout (KV including QSA and active draft fields; recurrent GDN/QSA rings and
PLE history). A verified file record is copied through bounded, rank-private
pinned buffers and existing runner restore operations before the model step. On a
tiered active-pool layout some KV is first restored to the rank's virtual pool;
rank counters measure transfers completed by the runner, not every byte resident
permanently on the device.

Non-base LoRA and vision requests use existing non-disk paths. A custom text
position schedule is rejected when persistence is enabled because the regular
text key does not encode it. Not a verified path for TP1/4, PP, DP, non-Qwen4
families, or DCP. The current implementation refuses shared-replica host slabs.
The namespace includes the binary, top-level pack files, configuration and rank
layout; **change the explicit revision** whenever kernels, libraries, externally
resolved weights, deployment trust domain or effective settings change.
Lookup counters disambiguate busy, missing chain, missing boundary, read budget,
non-improving prefix and verification failure. Last requested/contiguous/boundary
block gauges are diagnostic, not accepted token counts. Unmapped captures lack a
registered text key; orphan records never got both ranks. Filesystem counters
describe verified whole records / successfully published files. Dropped writes and busy reads are normal under pressure. A single writer,
separate 512 MiB / 8192-record KV and 256 MiB / 64-record state reservations,
and at most 1 GiB of concurrently held read payloads bound memory. The first rank
reserves both rank slices; its peer completes the record even at full capacity.
Incomplete records expire after 30 seconds. Eviction waves prioritize ancestors.
Large or sustained waves may still leave gaps. A long chain may restore only a shorter complete checkpoint
within this cap, otherwise it cold-prefills. Reads happen during admission:
measure queueing and TTFT under real load, not just hit rate.

## Qualification on a disposable two-V100 staging service

1. Use the **same** pinned executable, kernel plugin, Qwen4 hybrid pack, tokenizer,
   TQ4-NC, MTP, TP2/DCP1 placement and PLE sidecar for all runs. Record these IDs,
   GPU model/clock, mount UUID, startup plan, fixed seed, greedy short/long prompts.
   Start with an empty **scratch** cache (not production), first with disk disabled
   to collect baseline token IDs/logprobs, TTFT and throughput. Include same-prefix
   different-suffix, MTP next-token boundary, block-size neighbors, concurrent
   long conversations and a continuation sensitive to older context.
2. Start with file cache enabled; retain realistic L2 but bound staging L1/L2 so
   disjoint synthetic prompts force the chosen prefix and its terminal hybrid
   checkpoint from GPU into physical host HiCache on both ranks. On the mount check for
   nonzero-size records of both kinds (files ending in k and s). Compare the two
   per-rank tensor slices to known buffer bytes when instrumenting the runner.
   Check `onecat_prefix_disk_written_bytes_total` and `used_bytes` rise; writes
   alone do not show any saved prefill. Avoid interpreting truncation/corruption
   experiments on a running or production store.
3. Fully stop/restart the **staging** process without deleting its scratch volume
   or changing revision. Replay the same prompt first, without warming RAM.
   Require `read_bytes_total`, both ranks' `rank_restored_blocks_total` **and**
   `rank_restored_boundaries_total` to increase and the server's actual
   `usage.prompt_tokens_details.cached_tokens` to agree with shortened prefill.
   Compare generated token IDs, bounded logprob differences/full continuation,
   TTFT and disk/host pressure with baseline. Repeat fixed-K (Track A,
   --no-spec-dynamic) and default dynamic speculation (Track B) separately.
4. With a stopped clone of the scratch directory, omit/truncate one rank-bearing
   record or the matched boundary. The damaged portion must never be claimed.
   Replaying may use a shorter intact checkpoint; otherwise cold-prefill.
   Change the revision and check complete isolation. Constrain capacity and check
   LRU eviction/no oversized staging or filesystem exhaustion. Start two writers
   and confirm exclusive access. Disable the optional tier and repeat baseline.
   Do not deploy unless both ranks and output parity pass on the actual hardware.
