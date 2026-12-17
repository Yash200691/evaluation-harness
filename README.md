# Agent Trajectory Evaluation Harness

A Python harness for recording agent tool use, evaluating observable trajectory quality, comparing methods, and saving JSON reports. It currently includes a LangGraph shopping agent and a simulated document-research environment. The evaluator does not require an LLM; a live Groq judge is optional.

## Current implementation

- Ordered tool-call recording with arguments, results, status, timestamps, sequence IDs, and run metadata.
- Six deterministic dimensions: tool selection, argument correctness, execution order, tool effectiveness, redundancy, and error recovery.
- Missing evidence remains `null`; overall scores average available dimensions using configurable weights.
- Context-aware redundancy rules distinguish an immediate repeated useful read from failed retries and state-changing cart operations.
- Trajectory comparison supports configurable weights and does not penalize raw call count by itself.
- Optional structured LLM judging with findings, per-dimension labels, and an overall rating.
- JSON run reports, synthetic benchmark reports, saved real-agent experiment runs, and rule-versus-judge comparison.
- Environment-specific declarative tool registry, used by both the shopping tools and the local document-research tools.

## Setup

Use the existing virtual environment from the project root:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The test suite uses mocked LLM responses and makes no external API requests.

## Run the sample shopping task

Rule-only run:

```powershell
.\.venv\Scripts\python.exe -m src.agent_eval.main --report reports\trajectory-report.json
```

To add a live Groq judgment, set `GROQ_API_KEY` and optionally `MODEL_NAME_A` in `.env`, then run:

```powershell
.\.venv\Scripts\python.exe -m src.agent_eval.main --llm-judge --report reports\trajectory-report.json
```

The judge result is kept separate from deterministic scores. Live calls can incur provider latency or cost; unit tests do not make them.

## Evaluation semantics

Each dimension is normalized to 0–1 when observable and `null` when evidence is insufficient. The overall trajectory score is a weighted mean over available, positively weighted dimensions. Defaults assign equal weight. For example:

```python
from src.agent_eval.evaluation.trajectory_evaluator import TrajectoryEvaluator

evaluator = TrajectoryEvaluator(dimension_weights={
    "tool_selection": 1.0,
    "argument_correctness": 2.0,
    "execution_order": 1.0,
    "tool_effectiveness": 1.0,
    "redundancy": 0.5,
    "error_recovery": 1.0,
})
```

Tool selection checks whether a tool is registered for the environment. Argument correctness checks recorded arguments and known constraints. Execution order checks declared dependencies when the trajectory provides evidence; for example, a checkout with no cart history has indeterminate order. Tool effectiveness reads structured results, including serialized LangChain `ToolMessage` content. Redundancy only penalizes an immediate identical repeat after a useful result unless a registry declares repeated use allowed. Error recovery requires observable failures and later progress.

The rule score measures the behavior represented in the trajectory. It does not independently prove the user's semantic goal was achieved. Run execution success means the graph returned successfully, not that the final answer satisfied the request.

## Tool registry and second environment

`src/agent_eval/evaluation/tool_registry.py` describes tool schemas, dependencies, useful result paths, and repeat policies. The original shopping evaluator keeps its domain-specific request checks. Pass another registry to the same evaluator to apply generic schema and dependency checks:

```python
from src.agent_eval.environment.research_environment import RESEARCH_TOOL_REGISTRY
from src.agent_eval.evaluation.trajectory_evaluator import TrajectoryEvaluator

evaluator = TrajectoryEvaluator(registry=RESEARCH_TOOL_REGISTRY)
```

Run the deterministic, in-memory document research demo (no network access):

```powershell
.\.venv\Scripts\python.exe -m src.agent_eval.environment.research_demo
```

It saves a four-call search/read/extract/summarize trajectory and its evaluation to `reports/research-demo-report.json` by default.

## Real shopping-agent experiment

The task set contains 18 shopping requests. Run the agent without a judge:

```powershell
.\.venv\Scripts\python.exe -m src.agent_eval.experiments.real_runs
```

Run with one live judge request per trajectory:

```powershell
.\.venv\Scripts\python.exe -m src.agent_eval.experiments.real_runs --llm-judge
```

Options include `--limit N`, `--tasks path.json`, `--execution-dir path`, and `--report-dir path`. The runner resets the mock store between tasks. Each raw run is saved to `data/executions/`; individual reports and aggregate summary/comparison reports go to `reports/real_agent_evaluations/`.

To recompute deterministic results after changing evaluator rules, without new agent or API calls:

```powershell
.\.venv\Scripts\python.exe -m src.agent_eval.experiments.reanalyze_saved
```

This command updates the saved rule evaluations and aggregate reports using already recorded runs and judge outputs.

## Benchmark and method comparison

The 30-case benchmark is synthetic and checks rule behavior on constructed examples. Human annotations are currently empty, so accuracy, precision, recall, F1, and human rating error remain unavailable. Synthetic scenario categories are not labels. Follow the annotation schema and interpretation in [`benchmarks/README.md`](benchmarks/README.md).

The real-run method report compares rule labels with live LLM labels, not with human truth. It uses a documented rule-score threshold of 0.75. Agreement rates can be sparse when a dimension has no observable evidence, and LLM judgments can vary between calls. Token usage and monetary cost are not reported because the current structured response does not expose usage metadata.

## Phase 14–18 validation snapshot

The completed local experiment ran 18 actual shopping-agent tasks and 18 live judge requests. All 18 graph runs returned; all 18 judge responses contained the six dimension labels, and none raised a recorded judge error. The persisted summary is [`reports/real_agent_evaluations/summary.json`](reports/real_agent_evaluations/summary.json); rule-versus-judge findings are in [`reports/real_agent_evaluations/method-comparison.json`](reports/real_agent_evaluations/method-comparison.json). The reported mean rule score is an evaluator output, not a semantic task-completion rate. The report lists actual invocation/tool issues and metric availability.

The final suite was run with the existing `.venv` and passed. Unit tests mock the judge; the 18 calls above are a separately requested live experiment.

## Known limitations and next work

- Recruit reviewers and annotate benchmark trajectories before claiming evaluator accuracy or tuning thresholds against human agreement.
- Broaden constraint extraction and reference validation beyond the current shopping heuristics; keep ambiguous cases unavailable instead of guessing.
- Improve execution outcome/status consistency between tool callback failures and tool-returned `{success: false}` values.
- Judge-to-rule agreement is not validation of either method. Add human-labeled cases before selecting a preferred judge or calibrating score mappings.
- Track provider usage metadata if cost and token analysis is needed.
- The research environment is a small deterministic local example, not a production document retrieval system or an autonomous research agent.
