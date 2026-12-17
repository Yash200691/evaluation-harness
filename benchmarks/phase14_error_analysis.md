# Phase 14 evaluator findings and error analysis

## Evidence available

The current benchmark has 30 constructed synthetic trajectories and zero human annotations. The synthetic categories are scenario metadata, not ground-truth labels. Therefore they cannot support claims about evaluator accuracy, precision, recall, F1, or human disagreement. Those fields correctly remain unavailable in `reports/benchmark-report.json`.

The live experiment contains 18 actual shopping-agent executions and 18 successful structured judge responses. Its rule-versus-judge comparison is useful for finding likely rule gaps, but it is not human validation. For example, a checkout request with no recorded cart history initially looked like incorrect tool selection and invalid order. The user request justified selecting checkout, while order was unobservable from that trajectory. The rules were corrected so registered tool choice is separated from dependencies, and an isolated checkout has unavailable order score.

The experiment also revealed that recorded tool results may be serialized LangChain `ToolMessage` objects with JSON encoded under `content`. The shared parser now unwraps JSON content so tool effectiveness can inspect the actual result. Without this, all live-run tool-effectiveness scores were unavailable despite structured results being present.

## Changes made from findings

- Added configurable overall dimension weights. The default remains an equal weighted mean over available scores.
- Added a small per-environment tool registry for schemas, dependencies, useful result evidence, and repeated-use policy.
- Separated registered tool selection from dependency ordering; an isolated checkout no longer receives an unsupported order penalty.
- Decoded LangChain serialized JSON tool result content for existing rule evaluators.
- Added a deterministic local document-research environment to exercise the same evaluator with another registry.
- Added saved-run reanalysis so deterministic metrics can be recomputed without repeating external calls.

## Live comparison snapshot

See the generated [`method-comparison.json`](../reports/real_agent_evaluations/method-comparison.json) and [`summary.json`](../reports/real_agent_evaluations/summary.json). The report records paired counts, skipped unavailable dimensions, disagreements, latencies, and limitations. Agreement with one live judge run is only a debugging signal. Do not describe it as evaluator accuracy.

## Next validation step

Have independent reviewers annotate a representative subset of the synthetic trajectories and a sample of real runs. Measure reviewer agreement, adjudicate ambiguous cases, then report per-dimension metrics and error examples. Keep task completion labels distinct from trajectory quality labels.
