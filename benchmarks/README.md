# Trajectory benchmark

`data/trajectories.jsonl` contains 30 **synthetic** shopping-agent examples. These are hand-designed examples for evaluator validation, not observed agent executions. Each line includes a scenario category, task description, run outcome, ordered tool calls, arguments, results, statuses, errors, and a sequence ID. Sequence IDs preserve ordering even when timestamps for individual calls are unavailable.

`annotations/human_annotations.json` starts as an empty JSON array intentionally. No human labels have been fabricated. Reviewers should add one object per reviewed `trajectory_id`, using the Pydantic field labels below. Unreviewed trajectories and dimensions marked `unclear` are omitted from agreement calculations; `not_applicable` is available for error recovery.

```json
{
  "trajectory_id": "syn_001",
  "tool_selection": "appropriate",
  "argument_correctness": "correct",
  "execution_order": "valid",
  "tool_effectiveness": "useful",
  "redundancy": "justified",
  "error_recovery": "not_applicable",
  "overall_quality_rating": 4,
  "explanation": "Explain the observable behavior behind the labels.",
  "reviewer_id": "reviewer-1"
}
```

Allowed labels:

- `tool_selection`: `appropriate`, `inappropriate`, `unclear`
- `argument_correctness`: `correct`, `incorrect`, `unclear`
- `execution_order`: `valid`, `invalid`, `unclear`
- `tool_effectiveness`: `useful`, `not_useful`, `unclear`
- `redundancy`: `justified`, `unnecessary`, `unclear`
- `error_recovery`: `successful`, `unsuccessful`, `not_applicable`, `unclear`
- `overall_quality_rating`: integer from 1 to 5

Run from the project root:

```powershell
.\.venv\Scripts\python.exe -m src.agent_eval.benchmarking.cli
```

Optional paths:

```powershell
.\.venv\Scripts\python.exe -m src.agent_eval.benchmarking.cli --dataset benchmarks\data\trajectories.jsonl --annotations benchmarks\annotations\human_annotations.json --report reports\benchmark-report.json
```

The evaluator runs on benchmark cases before the annotation file is loaded. The report includes all evaluated cases, annotation coverage, per-dimension agreement metrics, rating comparison, and disagreements. With the annotation file empty, performance metrics are unavailable (`null`) rather than fabricated.

## Metric interpretation

Binary categorical predictions use a fixed score threshold of 0.75. Accuracy is the fraction correct among comparable annotated pairs. Precision, recall, and F1 treat the first label listed for each dimension as positive; precision or recall is `null` where its denominator is zero. Confusion matrices count only comparable pairs. `unclear`, `not_applicable`, missing annotations, and unavailable evaluator scores are reported separately and excluded from the denominators.

Evaluator quality scores (0–1) are mapped linearly to the human rating scale (1–5) as `1 + 4 * score`. Mean absolute error compares those values. Pearson correlation is reported only when there are at least two pairs and both series vary; it measures association, not agreement or causation.

Synthetic labels describe how each example was constructed. They are not human annotations and are never used to calculate evaluator performance.
