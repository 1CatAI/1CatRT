# Online runtime controls

These controls do not reload weights. Mutations require a configured serving
`--api-key` and the normal authenticated API request. They are process-local:
restarting the server restores its boot options and model-provided sampling defaults.

## Sampling defaults

`GET /v1/1cat/sampling_defaults` returns the effective defaults.
`POST /v1/1cat/sampling_defaults` takes an explicit full replacement or reset:

```json
{"mode":"replace","defaults":{"temperature":0.7,"top_p":0.95,"top_k":40,"min_p":0.05}}
```
```json
{"mode":"reset"}
```

Replacement omits rather than inherits absent fields; reset restores the model's
boot defaults. The existing request sampling validator rejects invalid values
and unknown fields. Each inference request resolves a snapshot, and explicit
per-request fields (including greedy temperature=0) retain their existing
precedence. In-flight sampling parameters are not mutated.

## Speculation policy

`POST /v1/1cat/speculation` accepts `{"dynamic":false}` (fixed configured K)
or `{"dynamic":true}` (dynamic policy). This is not a new K or a new model:
the engine must already have started native single-node MTP with dynamic
multitier graph capabilities and every eligible bucket must include max K.
The coordinator accepts the change only at an idle request boundary, returning
409 if busy or unsupported. This avoids changing the semantics of active
requests or rank-local scheduler state. Normal lazy capture of previously
planned graph shapes is unchanged. Metrics and status describe the effective
policy; startup plan remains the graph-capability contract. A sleep/wake
cycle rebuilds the initial policy and clears the override. PP, compiled
backends, fixed-only startup and bucket-capped models are not supported.

Model weights, model family, quantized layout, KV codec and allocated context
are deliberately not hot-swappable by these endpoints. A weight refresh must
establish a new model/cache generation, prevent use of old KV/state with new
weights, and have a safe rollback or staging plan. Changing defaults or the
speculation policy does not require such a generation change.
