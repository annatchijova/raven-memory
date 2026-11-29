# raven-memory: technical guide

The [architecture and recall path](README.md#architecture) explain the field, graph expansion, scoring, and audit chain. The [mechanism details](README.md#the-mechanisms-in-depth) cover states, links, STDP, and the rescue rule.

For implementation and operating details, see [hyperparameter measurements](docs/HYPERPARAMS.md), [deployment](docs/DEPLOY.md), [technical limitations](README.md#technical-notes-the-honest-boundary), and the [core engine](raven/memory_engine.py). The [tests](tests/) and [benchmarks](benchmarks/) are the reproducible evidence for behavior and performance claims.
