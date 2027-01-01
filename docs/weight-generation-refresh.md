# Experimental native weight-generation refresh

The native single-process Qwen4 runtime can prepare a compatible local weight
generation while the old generation serves. Activation drains requests and
reinitializes the existing TP ranks using the ordinary sleep/wake lifecycle.
This is not a zero-downtime model swap, nor an arbitrary-model loader.

## Opt in

Disabled by default. Configure a trusted local alias manifest at server startup
with `onecat serve ... --api-key ... --weight-refresh-manifest /admin/catalog.json`.
Use an administratively protected manifest and immutable model/pack storage;
the inference clients must not have write access to either. Example schema:

    {
      "max_file_bytes": 50000000000,
      "packs": [
        {
          "alias": "cyber-old",
          "path": "/models/cyber-old",
          "sha256": ["<64 hex chars for rank0.1cw>", "<64 hex chars for rank1.1cw>"]
        },
        {
          "alias": "cyber-new",
          "path": "/models/cyber-new",
          "sha256": ["<64 hex chars for rank0.1cw>", "<64 hex chars for rank1.1cw>"]
        }
      ]
    }

The administrator must obtain the exact SHA-256 digests of the completed rank
files before making the catalog available. The manifest cannot be uploaded or
edited over this API, and clients submit only a configured alias, not a file
path, URL, or digest. Include both packs if returning to the original generation
is desired. Exactly one configured digest per local TP rank is required.

Use the configured API key to call:

* GET /v1/1cat/weight_refresh: current committed generation, alias, sleeping
  status, allowed aliases and whether preparation/activation is busy.
* POST /v1/1cat/weight_refresh/prepare with JSON {"alias":"cyber-new"}:
  validate layout/sidecars and stream-verify all candidate rank files. The old
  engine keeps serving; the response reports bytes verified, not OS cache hits.
* POST /v1/1cat/weight_refresh/activate with the same alias: activate the
  prepared candidate for the exact previously observed generation. Only one
  preparation/activation may run at a time. On client interruption, check status
  before retrying; a blocking operation can finish independently of the client.

## Compatibility and lifecycle

Only native Qwen4 with single-node TP, DCP=1, no live LoRA adapters or external
audio tower is supported. Layout/quantization/shape/scale and advertised vision
capability must remain unchanged. The pack directories must be flat and every
non-rank entry must reference the same immutable regular file inode across
packs. Embedded PLE table addressing and mapping metadata must be identical and the
active PLE table must resolve to the same canonical path (so the existing mmap
cache can be reused). Trusted PLE symlinks resolving to that file can be used, while rank
shard symlinks and other non-regular entries are rejected. External model sources
must remain unchanged. File stamps detect accidental mutation; they are not a
security boundary against a hostile filesystem writer.

Standard Qwen packers omit per-tensor FNV hashes, so preparation verifies whole
rank files with configured SHA-256 in a single streaming pass within the explicit
byte budget. Preparation can populate the OS page cache but cannot
guarantee residency. It creates no copy of the model and does not replace GPU
weights. It can compete with serving for I/O; use a suitable storage/usage window.

Activation holds the existing lifecycle lock, validates stamps, drains requests,
releases old GPU resources, and reloads the candidate, reconstructing the
scheduler, graph and peer buffers, KV/recurrent state and vision runner.
A generation is committed only once rank wake and required capability checks
succeed, before reopening admissions. If candidate load fails, the runtime
attempts to restore the unchanged old pack; if rollback fails it stays unavailable.
Returning to the old pack following a failed activation does not increment the
generation. EngineConfig remains boot configuration; weight_generation() gives
the committed runtime generation.

Do not combine with a persistent/disk KV tier until generation-specific cache
namespaces are integrated and verified. This branch is based on an upstream
version without disk KV persistence. It cannot keep two GPU weight sets loaded:
new weight bytes still need to be read and transferred and graphs rebuilt.

## Validation boundary

CPU tests use simulated TP ranks and tokens, not physical GPUs. Prior to
production enablement require physical TP2 real inference A -> B -> A after
each transition, injected failure and rollback, vision behavior (if enabled),
prefix-cache invalidation, VRAM usage, service unavailability and measured
physical reads versus ordinary cold wake. Existing collective failure/watchdog
limitations remain. No production deployment or GPU proof is implied here.
