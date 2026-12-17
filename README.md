# Agent Trajectory Evaluation Harness

A Python framework for recording tool-using agent runs and evaluating the behavior visible in their trajectories. It includes a LangGraph shopping agent, deterministic evaluation rules, an optional Groq LLM judge, benchmark/reporting tools, and a second simulated document-research environment.

> **Scope:** The harness evaluates recorded actions and results. A high trajectory score does not prove the agent fulfilled the user's request. Human-labeled accuracy is unavailable until reviewers add annotations.

## What it does

Given a task and the agent's ordered tool calls, the harness stores the inputs and observed outputs, then evaluates the run along six dimensions:

| Dimension | What the current evaluator checks |
|---|---|
| Tool selection | Were the tool names supported by this environment? This rule checks registration; it does not fully judge whether a tool was the best choice for the request. |
| Argument correctness | Were arguments the right type and range, and did they preserve constraints the current rules recognize? |
| Execution order | Did required earlier actions happen first? For shopping, the evaluator checks for a successful recorded cart addition before checkout. |
| Tool effectiveness | Did a result show useful progress, such as products found or an action succeeding? |
| Redundancy | Did the agent immediately repeat the same call after it already got a useful result? Failed retries and allowed state changes are treated differently. |
| Error recovery | After an observed failure, did the agent adapt or make later progress? Without an observable failure, this score is unavailable. |

Scores are in the range `0.0`–`1.0`. A dimension is `null` when the trajectory does not provide enough evidence. The overall score is a configurable weighted mean over available dimensions with positive weights; unavailable dimensions are omitted. Defaults use equal weights.

The evaluator also supports comparing multiple trajectories for the same task. The comparison can include quality, execution time, task-success flags, and contextual redundancy. Raw tool-call count is reported as context; a longer trajectory is not automatically penalized.

## Evaluations and metrics

The project has several kinds of evaluation. They answer different questions; do not treat them all as a single accuracy score.

| Evaluation | Simple meaning | Important interpretation |
|---|---|---|
| Run and tool-call metrics | Did the agent graph return? How many tool calls were recorded, how long did the run take, and how many callbacks raised errors? | A returned graph does not prove the user's request was satisfied. Callback success is not the same as a successful business action. |
| Tool efficiency metric | What share of recorded calls ended without a callback exception? | With zero tool calls, the legacy metric uses the graph's returned status. A tool can return `success: false` and still have a successful callback. |
| Six trajectory-quality dimensions | Were tools supported, arguments valid under known rules, dependencies respected, results useful, repeats justified, and errors handled with progress? | These are deterministic rules based on observed evidence, not a complete understanding of the conversation. |
| Overall trajectory score | What is the weighted average of dimensions that could be evaluated? | Missing dimensions are omitted, not silently treated as zero. The default weights are equal. |
| Trajectory comparison | Which of multiple runs for one task scores better across configured quality, time, task-success, and redundancy components? | Weights are configurable; unavailable components are omitted. Call count alone is not a penalty. |
| Optional LLM-as-a-Judge | What contextual findings, dimension labels, and 1–5 quality rating does the Groq model return for a run? | It is an additional model judgment, not ground truth or human validation. It requires a live provider call. |
| Synthetic benchmark against human labels | How often do rule predictions match reviewer labels? | Reports accuracy, precision, recall, F1, confusion counts, and rating error only for comparable labeled cases. There are currently no labels, so these results are unavailable. |
| Rule-versus-LLM comparison | How often do deterministic rules and the live judge agree where both have evidence? | Agreement is not human accuracy. The categorical comparison uses a 0.75 rule-score threshold. |
| Cross-environment demo | Can the same evaluator and registry-based rules score a trajectory from the local document-research tools? | This is a fixed scripted example, not a second autonomous agent or proof of broad generalization. |

In the real-run summary, `tool_failure_rate` counts callback records marked `failure`. It does not count business-level failures returned inside a normal tool result. Read the result and the dimension explanations alongside the summary.

## Architecture

![Architecture diagram showing agent runs, trajectory recording, rule evaluation, optional LLM judging, benchmark annotations, and report generation](docs/architecture.svg)

Key areas of the codebase:

| Path | Responsibility |
|---|---|
| `src/agent_eval/agent/` | Shopping-agent graph, tool definitions, and Groq client setup. |
| `src/agent_eval/logger/` | Thread-safe callback logger and invocation-order sequence IDs. |
| `src/agent_eval/models/` | Run, trajectory, tool-call, and evaluation result models. |
| `src/agent_eval/evaluation/` | Six rule evaluators, tool registry, comparison, LLM judge, and JSON report builder. |
| `src/agent_eval/benchmarking/` | Synthetic/real trajectory loading, annotation schemas, and evaluator-versus-human metrics. |
| `src/agent_eval/experiments/` | Multi-task shopping runs and rule-versus-judge analysis. |
| `src/agent_eval/environment/research_environment.py` | Deterministic local document tools and their registry. |
| `tests/` | Unit tests using mocked judge responses; tests do not make external API calls. |
| `benchmarks/data/` | 30 constructed synthetic trajectories. |
| `benchmarks/annotations/` | Separate reviewer annotation file, currently empty. |
| `data/tasks/` | Reusable 18-task shopping-agent experiment input. |

## Requirements and installation

- Python 3.11 or newer.
- A Groq API key is **not** required to run unit tests, the synthetic benchmark, or the local research demo.
- A Groq API key is required to run the shopping agent. The live judge also uses Groq.

### Windows PowerShell

```powershell
git clone https://github.com/Yash200691/evaluation-harness.git
cd evaluation-harness
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

### macOS or Linux

```bash
git clone https://github.com/Yash200691/evaluation-harness.git
cd evaluation-harness
python3.11 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e '.[dev]'
```

The package and development dependencies are declared in `pyproject.toml`. Runtime libraries are pinned to the versions used for the recorded validation run; pytest is installed by the optional `dev` extra.

## Run the tests

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Or on macOS/Linux:

```bash
.venv/bin/python -m pytest -q
```

The recorded validation result was **64 passed**. Unit tests mock LLM responses, so they do not spend API credits. Tests cover trajectory ordering and callbacks, all six evaluation dimensions, justified and unnecessary repeats, recovery behavior, missing evidence, comparison weights, benchmark metrics, report saving, and judge success/error responses.

## Run without an API key

### Synthetic benchmark

```bash
python -m src.agent_eval.benchmarking.cli --report reports/benchmark-report.json
```

This evaluates the 30 constructed cases and writes a JSON report. Since the human annotation file is currently empty, human agreement metrics remain `null`.

### Document-research demo

```bash
python -m src.agent_eval.environment.research_demo
```

This runs a fixed four-step search/read/extract/summarize path over an in-memory document set. It makes no network or LLM calls and writes `reports/research-demo-report.json` by default. It demonstrates the shared evaluator and generic tool registry; it is not an autonomous research agent.

## Run the shopping agent

The agent calls Groq to decide what to do, even when the separate LLM judge is disabled. Create a local `.env` file from the example and set your key:

```powershell
Copy-Item .env.example .env
```

Set `GROQ_API_KEY` in `.env`. `MODEL_NAME_A` is optional; the current default is `openai/gpt-oss-120b`.

Run one shopping task with deterministic rules only:

```bash
python -m src.agent_eval.main --report reports/trajectory-report.json
```

Run the same task and make an additional live judge request:

```bash
python -m src.agent_eval.main --llm-judge --report reports/trajectory-report.json
```

The report keeps deterministic rule scores and LLM findings as separate fields. The judge receives the request, tool calls/results, final response, and run-success flag. Do not send sensitive task or tool data unless sharing it with the configured Groq service is appropriate.

## Run the 18-task experiment

Run shopping-agent tasks and save each trajectory plus aggregate reports:

```bash
python -m src.agent_eval.experiments.real_runs
```

Add one live judge request per run:

```bash
python -m src.agent_eval.experiments.real_runs --llm-judge
```

The default tasks are in `data/tasks/real_agent_tasks.json`. The runner resets the mock store between sequential tasks. Options:

```text
--tasks PATH          Task JSON file
--limit N             Run only the first N tasks
--execution-dir PATH  Raw per-run execution records (default: data/executions)
--report-dir PATH     Per-run and aggregate JSON reports (default: reports/real_agent_evaluations)
--llm-judge           Enable live judge calls
```

The previous recorded experiment returned from all **18/18 graph runs** and received structured responses from **18/18 judge calls**, with no recorded judge errors. Those counts mean the agent graph and judge returned; they do not mean all tasks were completed correctly. The experiment uses a mock store rather than a real retailer.

Raw executions are ignored by Git because they may contain user requests, tool outputs, and provider responses. Re-run the experiment to produce local records. If saved records exist, deterministic metrics can be recomputed without new model calls:

```bash
python -m src.agent_eval.experiments.reanalyze_saved
```

## Human annotations and benchmark interpretation

The benchmark contains 30 **synthetic** examples. Their scenario categories describe how examples were constructed; they are not ground truth. `benchmarks/annotations/human_annotations.json` is an empty JSON array by design.

To measure evaluator agreement with human judgments:

1. Review a trajectory in `benchmarks/data/trajectories.jsonl` and read its task and ordered tool calls/results.
2. Add a label object using the schema and allowed values in [`benchmarks/README.md`](benchmarks/README.md). Use `unclear` when evidence is insufficient and `not_applicable` for recovery when no failure occurred.
3. Have reviewers label cases independently, then resolve disagreement separately. The current metric code compares one annotation row per trajectory; it does not calculate inter-reviewer agreement.
4. Run the benchmark command again and inspect `compared_count`, skipped counts, accuracy, precision, recall, F1, and rating error.

Until labels are added, the report has **zero human-labeled pairs**, so human accuracy is unavailable. Rule-versus-LLM agreement is not human accuracy either. See [`benchmarks/phase14_error_analysis.md`](benchmarks/phase14_error_analysis.md) for the current findings and cautions.

The benchmark maps dimension scores to positive/negative labels using a `0.75` threshold. Overall rule scores map to the human 1–5 quality scale as `1 + 4 × score`; MAE is reported for paired ratings. These are chosen comparison conventions, not calibrated measures of human perception.

## Reports and Git behavior

All generated report files go under `reports/`, and raw live-run records go under `data/executions/`. Both directories are ignored by `.gitignore` so local output and potentially sensitive request data are not published by accident. The commands above create these directories as needed. Keep the source benchmark, annotation template, and task definitions under version control; review any real annotations before publishing them.

## Known limitations

- Rule heuristics cover only observable evidence and a subset of shopping constraints; they are not a general semantic evaluator.
- Tool callback status indicates whether execution raised an exception. A tool can return a business-level failure without the callback being marked failed.
- The graph's returned status is not an independent task-completion judgment.
- LLM judgments can vary and are not ground truth; token usage and monetary cost are not currently captured.
- There are no human labels yet, so no human-verified evaluator accuracy claim is supported.
- The second environment is deterministic and scripted; it demonstrates registry reuse, not broad cross-domain performance.
- The repository currently has no `LICENSE` file. Add a license before inviting reuse or contributions under specific terms.
