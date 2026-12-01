# MiniBench: A Multi-Dimensional Benchmark for Disentangling LLM Agent Architectures

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Scoring v2.1.0](https://img.shields.io/badge/Scoring-v2.1.0-0A7E8C)](docs/scoring-design.md)
[![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?logo=githubactions&logoColor=white)](.github/workflows/ci.yml)

> **Abstract.** Evaluating reasoning systems solely on aggregate leaderboard accuracy conflates two orthogonal factors: the capability of the underlying foundation model and the algorithmic design of the **agent architecture** wrapped around it. **MiniBench** is a compact, deterministic, and extensible benchmark designed to systematically compare **LLM agent architectures** (e.g., Direct, CoT, Self-Consistency, Best-of-N, Tree of Thoughts, Plan-then-Solve, Critic-Refine, Least-to-Most) under fixed base-model profiles across four orthogonal cognitive dimensions: **Direct Reasoning ($D$)**, **Rule Adaptation ($R$)**, **History & State Tracking ($H$)**, and **Visual / Multimodal Reasoning ($V$)**. Spanning **4 deterministic game domains** and **14 canonical evaluation tracks**, MiniBench verifies every answer with exact symbolic or algorithmic oracles (Z3, NetworkX, calibrated `cchess`/Pikafish, and a Riichi Mahjong exact wall solver) and aggregates results offline into transparent four-dimensional capability profiles with zero LLM-as-a-judge leakage.

---

## Table of Contents

1. [Motivation & Design Principles](#1-motivation--design-principles)
2. [System Architecture](#2-system-architecture)
3. [Benchmark Taxonomy (4 Domains × 4 Dimensions)](#3-benchmark-taxonomy-4-domains--4-dimensions)
4. [Supported Agent Architectures](#4-supported-agent-architectures)
5. [Four-Dimensional Scoring Methodology](#5-four-dimensional-scoring-methodology)
6. [Quick Start](#6-quick-start)
7. [Configuration System & Shell Launchers](#7-configuration-system--shell-launchers)
8. [Extending MiniBench (Adding a New Task)](#8-extending-minibench-adding-a-new-task)
9. [Repository Structure & Reproducibility](#9-repository-structure--reproducibility)
10. [Citation & License](#10-citation--license)

---

## 1. Motivation & Design Principles

Existing agent benchmarks frequently rely on noisy open-ended environments, non-deterministic web tools, or LLM judges, making it difficult to attribute score gains to specific inference-time reasoning architectures. MiniBench addresses this gap through five core design principles:

1. **Three-Way Orthogonal Decoupling.** Base model transport (`config/providers/`), agent reasoning algorithm (`config/agents/`), and benchmark task protocol (`config/tasks/`) are cleanly separated and composed at runtime. Comparing two agent architectures fixes the base model, frozen dataset roster, prompt version (`v2`), and evaluation verifier.
2. **Exact Deterministic Verification.** Every problem instance is verified programmatically without LLM judges—using Z3 SMT proofs (Zebra), NetworkX Euler multigraph checks (One-Stroke), independent `cchess` + depth-3 minimax / fixed Pikafish oracles (Xiangqi), and an exact Riichi Mahjong earliest-win trajectory solver (Mahjong).
3. **Structured Process Credit Without Rubric Inflation.** Following the separation of completion and progress in AgentBoard while preserving strict primary outcomes, MiniBench pairs binary completion $Y_i \in \{0,1\}$ with pre-registered, programmatically verifiable process credit $P_i \in [0,1]$ only where observable intermediate artifacts exist.
4. **Fail-Closed Provenance & Missing-vs-Invalid Separation.** Malformed or illegal model answers are scored as failures (`0`); infrastructure/API/engine outages are marked `missing` and never silently coerced to zero. Crash-safe atomic checkpointing (`manifest.json`, `resolved_config.yaml`, `predictions.jsonl`, `run_state.json`) guarantees resumability with cryptographic source/data/config fingerprints.
5. **Declarative Plugin Extensibility.** Every task family subclasses `BenchmarkTask` and declares capability flags (`direct`, `rules`, `history`, `multimodal`, `frozen_selection`, `external_engine`). The core runner, config validator, checkpoint engine, and CLI contain **zero task-name branching**, allowing new benchmark domains to be added in a single self-contained adapter file.

---

## 2. System Architecture

MiniBench flows strictly along a unified, layered pipeline from declarative configuration to reproducible offline four-dimensional scoring:

```mermaid
flowchart LR
    subgraph Config["1. Layered Configuration (config/)"]
        D["defaults.yaml"]
        P["providers/*.yaml\n(LLM API + vision capability)"]
        A["agents/*.yaml\n(9 reasoning architectures)"]
        T["tasks/*.yaml\n(14 canonical tracks)"]
    end

    subgraph Core["2. Unified Assembly & Execution (src/minibench/)"]
        CF["Config Composer &\nStrict Validator"]
        RG["TaskRegistry\n(@register_task)"]
        RN["Unified Runner\n(capability-checked)"]
        CK["CheckpointRun\n(Lock + Manifest + Atomic JSONL)"]
    end

    subgraph Bench["3. Decoupled Runtime & Oracles"]
        AG["Agent Runtime (V2)\n+ OpenAICompatibleClient"]
        DS["BenchmarkTask Adapters\n→ datasets/* Verifiers"]
    end

    subgraph Score["4. Offline 4D Scorer (v2.1.0)"]
        SC["minibench score-suite\n→ scores.json / report.md / radar"]
    end

    D & P & A & T --> CF --> RN
    RG --> RN
    RN <--> CK
    RN --> AG --> DS
    CK -->|"predictions.jsonl + manifest.json"| SC
```

---

## 3. Benchmark Taxonomy (4 Domains × 4 Dimensions)

MiniBench covers **14 canonical tracks** organized across four controlled cognitive dimensions:

- **$D$ (Direct Reasoning):** Complete task state is given upfront in text.
- **$R$ (Rule Adaptation):** Standard domain rules are perturbed via temporary codebooks, counterfactual semantics, or modified game mechanics; models must override parametric priors and follow the active rule specification.
- **$H$ (History & State Tracking):** Crucial state information must be tracked across multi-turn conversation histories (incremental clues, move/undo sequences, or hidden-hand draw-discard trajectories).
- **$V$ (Visual / Multimodal Reasoning):** Key structural inputs are presented as deterministic rendered images (graphs, Xiangqi boards in Chinese/Latin piece styles, or Riichi Mahjong tile hands), keeping the underlying problem identical to paired text controls.

### Table 1: Canonical Evaluation Matrix

| Domain | Track Preset (`config/tasks/`) | Dim | Task Family | Formal Size (Pool) | Oracle / Verifier | Process Credit $P_i$ |
| :--- | :--- | :---: | :--- | :---: | :--- | :--- |
| **Zebra** | `zebra_direct` | $D$ | `zebra` | 100 (100) | Z3 unique-solution proof | $0$ (cell accuracy diagnostic) |
| **Zebra** | `zebra_rules` | $R$ | `zebra` | 200 (200) | Z3 (100 Codebook + 100 Counterfactual) | $0$ (cell accuracy diagnostic) |
| **Zebra** | `zebra_history` | $H$ | `zebra` | 100 × 3 modes | Z3 prefix-state & final-grid check | $0$ (main mode: `deferred_reasoning`) |
| **One-Stroke** | `one_stroke_direct` | $D$ | `one_stroke` | 100 (100) | Exact Euler trail/circuit validator | $0$ (70 solvable / 30 unsolvable) |
| **One-Stroke** | `one_stroke_history` | $H$ | `one_stroke` | 100 × 2 modes | Deterministic move/LIFO-undo replay | Step-state accuracy (`incremental_state`) |
| **One-Stroke** | `one_stroke_multimodal` | $V$ | `one_stroke` | 100 (100) | Exact Euler check on `multimodal-v3` PNG | $0$ (graph transcription diagnostic) |
| **Xiangqi** | `xiangqi_direct` | $D$ | `xiangqi-mate-in-one` | 30 frozen (250) | Exact strict mate-in-one + Pikafish diag | $0$ |
| **Xiangqi** | `xiangqi_rules` | $R$ | `xiangqi-rule-variants` | 40 frozen (250) | Exhaustive depth-3 minimax variant oracle | $0$ (3 non-standard rules + std control) |
| **Xiangqi** | `xiangqi_history` | $H$ | `xiangqi-history` | 30 frozen (250) | Strict checkmate vs fixed depth-16 Pikafish | $0$ (main mode: `move-history-only`) |
| **Xiangqi** | `xiangqi_multimodal` | $V$ | `xiangqi-multimodal` | 30 frozen (250) | Exact mate-in-one (text / CN-img / Latin-img) | $0$ (main V: 50% CN + 50% Latin image) |
| **Mahjong** | `mahjong_direct` | $D$ | `mahjong` | 600 (600) | Exact Riichi shanten / wait / ukeire API | Wait-set F1 or discard utility ratio |
| **Mahjong** | `mahjong_rules` | $R$ | `mahjong_rule_variants` | 100 × 3 channels | Exact earliest-win wall oracle under active rules | Optimal action hit rate $\sum \mathbf{1}[a_j \in A_j^\star]/L$ |
| **Mahjong** | `mahjong_history` | $H$ | `mahjong_solo` | 100 (100) | Exact earliest-win wall oracle (`history-only`) | Optimal action hit rate $\sum \mathbf{1}[a_j \in A_j^\star]/L$ |
| **Mahjong** | `mahjong_multimodal` | $V$ | `mahjong` | 600 (600) | Identical to `mahjong_direct` on tile PNGs | Identical to `mahjong_direct` |

> **Capability Safety Guard.** Before issuing any API call, the runner verifies declared capabilities: text-only providers (e.g., `deepseek` with `supports_vision: false`) are blocked immediately if a selected task/mode requires image input, and agents lacking multi-turn message interfaces are rejected before running history tracks.

---

## 4. Supported Agent Architectures

All reasoning agents share the unified **V2 six-section stage contract** (`<OBJECTIVE>`, `<INPUT>`, `<PRIOR_STATE>`, `<CONSTRAINTS>`, `<OUTPUT_CONTRACT>`, `<STOP_POLICY>`), strict YAML parameter validation, optional execution budgets (`max_llm_calls`, `max_total_tokens`), phase-aware multi-turn history handling (`intermediate` vs. `final`), and multimodal image forwarding.

### Table 2: Registered Agent Architectures (`config/agents/`)

| Agent (`agent.name`) | Paradigm | Normal Calls / Turn | Key Hyperparameters | Notes |
| :--- | :--- | :---: | :--- | :--- |
| `passthrough` | Raw forwarding baseline | $1$ | `max_tokens` | No strategy wrapper or format repair |
| `direct` | Single-shot structured output | $1$ | `final_temperature`, `max_format_repairs` | V2 strict JSON contract baseline |
| `cot` | Chain-of-Thought | $2$ | `reasoning_temperature`, `max_reasoning_tokens` | Reasoning stage $\rightarrow$ JSON finalizer |
| `self-consistency` | Sampled majority voting | $N$ | `samples` ($\ge 2$), `reasoning_temperature` ($>0$) | Programmatic canonical JSON vote (no LLM judge) |
| `best-of-n` | Sampled generation + selection | $N + 1$ | `samples`, `selection_seed`, `reasoning_temperature` | Deterministic shuffled ID-only LLM judge |
| `tot` | Beam / BFS Tree of Thoughts | Tree-dependent | `max_depth`, `branching_factor`, `beam_width`, `max_search_nodes` | Task-agnostic beam search + value scoring $\rightarrow$ finalizer |
| `plan-then-solve` | Explicit planning | $3$ | `reasoning_temperature`, `max_reasoning_tokens` | Plan $\rightarrow$ Solve $\rightarrow$ Finalizer |
| `critic-refine` | Iterative self-critique | $3$ | `reasoning_temperature`, `max_reasoning_tokens` | Draft $\rightarrow$ Critique $\rightarrow$ Refine |
| `least-to-most` | Subproblem decomposition | $K + 2$ | `max_subproblems` | Decompose $\rightarrow$ sequential solve $K$ subproblems $\rightarrow$ Finalizer |

---

## 5. Four-Dimensional Scoring Methodology

Offline scoring (`minibench score-suite`, version **2.1.0**) is strictly read-only, never calls models, and never mutates raw predictions. Full mathematical details and provenance rules are documented in [docs/scoring-design.md](docs/scoring-design.md).

### 5.1 Per-Item Score

For each evaluated item $i$ (run once under a fixed model, architecture, and condition), let $Y_i \in \{0, 1\}$ denote exact completion of the original task objective and $P_i \in [0, 1]$ denote its pre-registered verifiable process score:

$$
s_i = Y_i + (1 - Y_i)\,P_i, \qquad \kappa = 1, \qquad s_i^{\mathrm{strict}} = Y_i.
$$

Both the primary score $s_i$ and the strict binary score $s_i^{\mathrm{strict}}$ are computed per item before any averaging and reported side by side.

### 5.2 Hierarchical Equal-Weight Aggregation

Within each task $t$ and dimension $d$, scores are aggregated bottom-up over pre-registered strata—item group $\rightarrow$ difficulty / horizon $h \in H_{mg}$ $\rightarrow$ subtype / rule channel $g \in G_m$ $\rightarrow$ measurement mode $m \in M$—with equal weights at every hierarchy level:

$$
B_{mgh} = \frac{1}{|I_{mgh}|} \sum_{i \in I_{mgh}} s_i, \qquad
Q_{a,t,d} = \frac{1}{|M|} \sum_{m \in M} \frac{1}{|G_m|} \sum_{g \in G_m} \frac{1}{|H_{mg}|} \sum_{h \in H_{mg}} B_{mgh}.
$$

### 5.3 Dimension Vector & Task Weight Matrix

For architecture $a$, MiniBench outputs a four-dimensional vector $\mathbf{S}_a = (S_{a,D}, S_{a,R}, S_{a,H}, S_{a,V}) \in [0, 100]^4$ without collapsing across dimensions:

$$
S_{a,d} = 100 \sum_{t} w_{t,d}\,Q_{a,t,d}, \qquad
w_{t,d} = \begin{cases} 1 / N_d, & t \text{ participates in dimension } d, \\ 0, & \text{otherwise.} \end{cases}
$$

| Task $t$ | Direct ($D$) | Rules ($R$) | History ($H$) | Visual ($V$) |
| :--- | :---: | :---: | :---: | :---: |
| **Zebra** | $1/4$ | $1/3$ | $1/4$ | $0$ |
| **One-Stroke** | $1/4$ | $0$ | $1/4$ | $1/3$ |
| **Xiangqi** | $1/4$ | $1/3$ | $1/4$ | $1/3$ |
| **Mahjong** | $1/4$ | $1/3$ | $1/4$ | $1/3$ |
| **Column Sum** | **$1$** | **$1$** | **$1$** | **$1$** |

- **Coverage & Reliability:** Official dimension scores are published only when coverage $\rho_{a,d} = 1.0$. Missing slots retain their weight and are never filled with zero.
- **Uncertainty & Diagnostics:** `score-suite` computes 2,000-sample paired cluster bootstrap 95% confidence intervals (`seed = 20260909`), $\pm 20\%$ single-task weight sensitivity bounds, and parallel cost accounting (observed tokens, LLM calls, elapsed latency, and usage-recording coverage).

---

## 6. Quick Start

### 6.1 Installation

MiniBench runs on Linux, macOS, WSL 2, and Windows (Python 3.10+):

```bash
git clone <your-repo-url> MiniBench
cd MiniBench

python -m venv .venv
# Linux / macOS / WSL:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
# Core benchmark package:
python -m pip install -e .
# Optional: full solver verification & dataset builders (Z3 for Zebra Pro + cchess for Xiangqi):
python -m pip install -c constraints/ci-py310.txt -e ".[xiangqi-generation,zebra-generation]"
```

Verify installation and inspect all registered tasks, capability flags, agents, and providers:

```bash
minibench list
python -m unittest discover -s tests
```

### 6.2 Configure API Credentials

MiniBench communicates with any OpenAI-compatible `POST /chat/completions` endpoint using Python's standard library. API keys are read exclusively from environment variables—never stored in YAML or Git:

```bash
# Text tasks (default provider: deepseek -> deepseek-v4-flash)
export DEEPSEEK_API_KEY="sk-..."

# Vision / multimodal tasks (default vision provider: qwen -> qwen3.8-max)
export DASHSCOPE_API_KEY="sk-..."

# Optional: Xiangqi Pikafish binary for D3/M2 diagnostics and H2 opponent
export PIKAFISH_PATH="/path/to/pikafish"
```

### 6.3 Run Evaluations

#### Option A: Composable CLI (`minibench run`)

```bash
# 1. Quick 1-task smoke test on DeepSeek with Direct agent
minibench run --task zebra_direct --agent direct --provider deepseek --limit 1

# 2. Switch agent architecture or model without touching any YAML file
minibench run --task xiangqi_rules --agent cot --provider deepseek --limit 5
minibench run --task one_stroke_direct --agent tot --provider deepseek --limit 2

# 3. Run a multimodal visual track on a vision-capable model
minibench run --task one_stroke_multimodal --agent direct --provider qwen --limit 5

# 4. Inspect resolved configuration without making API calls
minibench run --task mahjong_rules --agent cot --provider deepseek --dry-run

# 5. Resume an interrupted run safely (validates data/code/config fingerprint)
minibench run --task zebra_direct --agent cot --provider deepseek \
  --run-name my-run --on-existing resume
```

#### Option B: Multi-Task Suite (`minibench run-suite`)

```bash
# Run any subset across all 4 game domains
minibench run-suite \
  --tasks zebra_direct,one_stroke_direct,xiangqi_rules,mahjong_direct \
  --agent cot --provider deepseek --limit 2

# Run all text tracks across the entire benchmark
minibench run-suite --all --text-only --agent direct --provider deepseek --limit 1
```

#### Option C: Offline 4D Scoring (`minibench score-suite`)

```bash
minibench score-suite \
  --manifest config/scoring/manifest.example.yaml \
  --weights config/scoring/weights.yaml \
  --output outputs/scoring-report
```

---

## 7. Configuration System & Shell Launchers

### 7.1 Layered Config Layout (`config/`)

Configurations are organized into four orthogonal layers so you never duplicate provider/agent boilerplate across tasks:

```text
config/
├── defaults.yaml                # Global run defaults (output_dir, on_existing)
├── providers/                   # Model & API definitions (deepseek, qwen, generic)
├── agents/                      # 9 agent architecture presets (passthrough .. least_to_most)
├── tasks/                       # 14 canonical task tracks (task + evaluation protocol only)
└── scoring/                     # Offline 4D scoring weights & manifest template
```

Resolution order: `defaults.yaml` $\rightarrow$ `tasks/<task>.yaml` $\rightarrow$ `agents/<agent>.yaml` $\rightarrow$ `providers/<provider>.yaml` $\rightarrow$ CLI flags (`--model`, `--limit`, `--smoke`, `--eval KEY=VALUE`). Standalone single-file configs (with optional `extends: [...]`) remain supported via `minibench run-config <file.yaml>`.

### 7.2 Shell Launchers (`scripts/`)

The `scripts/` directory intentionally contains **exactly two** executable shell launchers:

| Script | Purpose | Usage |
| :--- | :--- | :--- |
| [`scripts/run_all.sh`](scripts/run_all.sh) | Run the complete 14-track benchmark suite (11 text + 3 visual) | `AGENT=cot PROVIDER=deepseek VISION_PROVIDER=qwen bash scripts/run_all.sh` |
| [`scripts/run_tasks.sh`](scripts/run_tasks.sh) | Store and run a custom subset of task categories (`TASKS=(...)` inside the script, or pass as CLI args) | `AGENT=direct PROVIDER=deepseek LIMIT=1 bash scripts/run_tasks.sh` |

To run only text tracks with DeepSeek using `scripts/run_all.sh`:

```bash
PROVIDER=deepseek RUN_MULTIMODAL=false AGENT=cot bash scripts/run_all.sh
```

To customize which tracks run by default, edit the `TASKS=(...)` list at the top of [`scripts/run_tasks.sh`](scripts/run_tasks.sh), or override directly via arguments:

```bash
AGENT=cot PROVIDER=deepseek LIMIT=2 bash scripts/run_tasks.sh \
  zebra_direct one_stroke_direct xiangqi_rules mahjong_direct
```

---

## 8. Extending MiniBench (Adding a New Task)

Because orchestration is driven purely by declarative capability flags on `BenchmarkTask`, adding a new benchmark domain requires **zero edits** to the runner, config validator, checkpoint engine, or CLI:

1. **Implement a `BenchmarkTask` subclass** under `src/minibench/tasks/my_task.py` and decorate it with `@register_task`:

```python
from pathlib import Path
from typing import Any, Mapping
from minibench.core.agent import Agent
from minibench.core.task import BenchmarkTask
from minibench.tasks import register_task


@register_task
class MyCustomTask(BenchmarkTask):
    family = "my_custom_task"
    game = "my_game"
    default_data_path = Path("data/my_game/tasks.jsonl")
    system_prompt = "Solve the puzzle and return a single JSON object."

    # Declarative capability flags (assembled automatically by the runner)
    direct = True
    rules = False
    history = True        # declares multi-turn history capability
    multimodal = False    # set True if the task attaches images
    resumable = True      # inherits crash-safe CheckpointRun automatically

    def load_tasks(self, path: str | Path | None = None) -> list[Any]:
        ...

    def evaluate(self, tasks, agent: Agent, evaluation_config: Mapping[str, Any], *,
                 skip_keys=None, on_work_item_start=None, on_result=None) -> list[Any]:
        ...

    def summarize(self, results: list[Any], **meta: Any) -> dict[str, Any]:
        ...
```

2. **Import your adapter module** in `src/minibench/tasks/__init__.py` (one line).
3. **Add a clean task preset** in `config/tasks/my_custom_task.yaml`.

Your new task immediately gains layered config composition, all 9 agent architectures, crash-safe atomic checkpointing & resume, capability validation, `minibench list`, `minibench run`, `minibench run-suite`, and `scripts/run_tasks.sh` integration.

See [docs/task-authoring.md](docs/task-authoring.md) for dataset schema conventions and [docs/design-notes.md](docs/design-notes.md) for architecture notes.

---

## 9. Repository Structure & Reproducibility

```text
MiniBench/
├── config/
│   ├── defaults.yaml               # Global run defaults
│   ├── providers/                  # Reusable LLM API profiles (deepseek, qwen, generic)
│   ├── agents/                     # Reusable agent architecture presets (9 architectures)
│   ├── tasks/                      # 14 canonical benchmark tracks (D / R / H / V)
│   └── scoring/                    # Offline 4D scoring weights & manifest template
├── scripts/
│   ├── run_all.sh                  # Full-suite launcher
│   └── run_tasks.sh                # Configurable multi-task category launcher
├── src/minibench/
│   ├── cli.py                      # Unified CLI entrypoint
│   ├── evaluate.py                 # High-level Python evaluation API
│   ├── core/                       # BenchmarkTask, CheckpointRun, AgentRuntime, Prompts, Metrics
│   ├── tasks/                      # Declarative BenchmarkTask adapters & @register_task registry
│   ├── experiments/                # Zero-branch unified runner & registry facade
│   ├── factory/                    # Layered config composer, agent builder, OpenAI-compatible client
│   ├── agents/                     # 9 inference-time agent reasoning architectures
│   ├── commands/                   # Modular CLI handlers (run, scoring, tools)
│   ├── datasets/                   # Core benchmark loaders, prompts, verifiers, and renderers
│   ├── scoring/                    # Offline 4D scorer (v2.1.0), bootstrap CIs, report generator
│   └── visualization/              # Task inspection & result plotting utilities
├── tools/data/                     # Offline dataset builders & independent release verifiers
├── data/                           # Frozen JSONL task pools, proofs, and deterministic image assets
├── docs/                           # Scoring specification, Xiangqi data card, authoring guide
└── tests/                          # Unit, protocol, image-portability, and scoring regression tests
```

Every run writes a uniform, self-contained directory under `runs/<run_name>/`:

- `manifest.json` — cryptographic fingerprint over dataset SHA-256, code SHA-256, work plan, model identity, and Git state
- `resolved_config.yaml` — credential-free snapshot of the fully merged experiment configuration
- `run_state.json` — durable execution state (`running` / `interrupted` / `completed`), progress counts, and resume count
- `predictions.jsonl` — atomically checkpointed per-item raw outputs, parsed answers, verdicts, and token/latency metrics
- `results.json` & `summary.txt` — aggregated task summary metrics and observation rates

Offline inspection and asset utilities are grouped under `minibench tools`:

```bash
minibench tools inspect-xiangqi --task xiangqi-history --id xiangqi-history-0001 --format terminal
minibench tools build-xiangqi-gallery --output outputs/xiangqi-gallery.html
minibench tools render-mahjong-visual --overwrite
```

---

## 10. Citation & License

If you use MiniBench in your research or engineering evaluations, please cite:

```bibtex
@software{minibench2026,
  title   = {MiniBench: A Multi-Dimensional Benchmark for Disentangling LLM Agent Architectures},
  author  = {MiniBench Contributors},
  year    = {2026},
  version = {0.2.0},
  url     = {https://github.com/your-org/MiniBench}
}
```

Third-party dataset and asset attributions (WildEval/ZebraLogic, NetworkX Graph Atlas, Noto Sans CJK SC, Riichi Mahjong tile SVGs) are documented in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and [`licenses/`](licenses/).
