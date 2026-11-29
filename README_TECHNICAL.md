# raven-memory: technical guide

The [architecture and recall path](README.md#architecture) explain the field, graph expansion, scoring, and audit chain. The [mechanism details](README.md#the-mechanisms-in-depth) cover states, links, STDP, and the rescue rule.

For implementation and operating details, see [hyperparameter measurements](docs/HYPERPARAMS.md), [deployment](docs/DEPLOY.md), [technical limitations](README.md#technical-notes-the-honest-boundary), and the [core engine](raven/memory_engine.py). The [tests](tests/) and [benchmarks](benchmarks/) are the reproducible evidence for behavior and performance claims.

## Provider boundary

The deterministic memory engine does not call an LLM. `raven/qwen_client.py`
contains optional provider adapters and keeps their output beside the sealed
recall result. Select `RAVEN_LLM_PROVIDER=claude`, `codex`, `qwen`, or
`offline`. Claude uses the Anthropic Messages API. Codex uses an
OpenAI-compatible `/chat/completions` endpoint, configurable with
`RAVEN_CODEX_BASE_URL`, `CODEX_API_KEY`, and `RAVEN_CODEX_MODEL`.

The provider is a narrator and responder. It cannot alter the embedding,
ranking, state transition, audit hash, or verdict. The `assistant_response`
field is provider-neutral; `qwen_response` remains as a compatibility alias
for existing clients.
