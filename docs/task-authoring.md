# Task Authoring Guide

MiniBench currently has several task families:

- Zebra logic-grid smoke tasks in `data/zebra/tasks.jsonl` and the formal
  evaluation set in `data/zebra/eval.jsonl`.
- Xiangqi schema-v2 tasks under `data/xiangqi/<family>/tasks.jsonl`.
- One-stroke graph puzzles in `data/one_stroke/direct.jsonl`, `history.jsonl`,
  and `multimodal.jsonl`.
- Riichi Mahjong tile-shape tasks in `data/mahjong/tasks.jsonl` and solo draw-discard tasks in `data/mahjong_solo/tasks_win.jsonl`.

## Registering a New Task Family

To integrate a new task family into MiniBench without modifying the core runner, config validator, checkpoint engine, or CLI:

1. Add dataset loader, prompting, and deterministic scoring under `src/minibench/datasets/<name>/`.
2. Subclass `minibench.core.task.BenchmarkTask` under `src/minibench/tasks/<name>.py`, declare capability flags (`direct`, `rules`, `history`, `multimodal`, `resumable`, `frozen_selection`, `external_engine`), and decorate with `@register_task`.
3. Import your module inside `src/minibench/tasks/__init__.py` (`_ensure_builtins_loaded`).
4. Add one canonical task preset YAML under `config/tasks/<preset>.yaml`.

Once registered, `minibench list`, `minibench run`, `minibench run-suite`, `scripts/run_tasks.sh`, all 9 agent architectures, and crash-safe checkpointing work automatically.

## Zebra Tasks

Each JSONL line is one task:

```json
{"id":"lgp-test-2x2-33","size":"2*2","puzzle":"Puzzle text and clues.","solution":{"header":["House","Name","Pet"],"rows":[["1","Eric","cat"],["2","Arnold","dog"]]},"capability":"direct","rule_context":null,"clue_turns":[],"tags":["source:WildEval/ZebraLogic"]}
```

Required fields:

- `id`, `size`, and `puzzle`: ZeroEval-compatible identity, grid size, and text.
- `solution.header` and `solution.rows`: the complete gold grid. The first
  header must be `House`.
- `capability`: `direct`, `rule_condition`, or `history_memory`.
- `tags`: normalized tags for later analysis. Size and difficulty tags are
  derived by the loader.

Optional fields:

- `rule_context`: extra rules inserted into the prompt for rule-condition tasks.
- `clue_turns`: ordered clues for history-memory tasks. These tasks are run with
  both `incremental_state` and `deferred_reasoning` protocols.
- `source_id`: shared id used to pair direct, rule, and history variants.
- `variant`: concrete derived variant name.
- `rule_mode`: `temporary_codebook` or `counterfactual_semantics` for rule tasks.
- `derivation_seed`: fixed seed used to reproduce the derived record.

For a `history_memory` record, `puzzle` must contain only the shared setup and
attribute domains; put every sequential clue exclusively in `clue_turns` so the
initial system message does not reveal future clues.

Do not use the masked `___` solutions from `allenai/ZebraLogicBench` as gold.
Use `scripts/import_zebra_tasks.py`, which imports scoreable records from
`WildEval/ZebraLogic`.

The formal set uses 15 tasks per difficulty. Its fixed-seed sampler covers all
official grid sizes, balances sizes as evenly as possible, balances
low/middle/high within-size clue-count thirds, and excludes the three smoke
ids. See `data/zebra/README.md` for the reproducible import command.

Run `scripts/derive_zebra_variants.py` to derive the temporary-codebook,
history-memory, and counterfactual-candidate files from the same 45 source ids.
Counterfactual candidates have `solution: null` by design and must never be
evaluated until their new unique solutions are independently verified.

## Xiangqi Tasks

Formal Xiangqi records use schema version 2 and persist only FEN, never a second
10×9 matrix. Use one of the four registered family names and an ID with the
same prefix.

```json
{"schema_version":2,"id":"xiangqi-history-0001","family":"xiangqi-history","fen":"5k3/9/9/2R6/9/6C2/1c7/9/3K5/9 w - - 0 1","agent_color":"red","goal":"checkmate","max_plies":20,"difficulty":"long","piece_count":5,"oracle":{"best_move_uci":"d1e1","mate_in_plies":4,"evaluation_cp":null},"tags":[]}
```

`fen` active color must equal `agent_color`; both generals must exist; tags must
be sorted unique non-empty strings. Rule-variant records additionally require
`scenario_id`, `ruleset`, and the normalized structured `rules` list. See
[`xiangqi-data-card.md`](xiangqi-data-card.md) for the complete contract and
human-readable examples.

## One-Stroke Tasks

One-stroke tasks are undirected graph puzzles. The agent must return a vertex
path that traverses every listed edge exactly once; vertices may be revisited.
The formal tracks are direct reasoning, history memory, and multimodal.

```json
{"id":"direct-easy-01","capability":"direct","difficulty":"easy","vertices":["A","B","C","D"],"edges":[["A","B"],["B","C"],["C","D"]],"start":"A","end":"D","solution_exists":true,"solution_path":["A","B","C","D"],"tags":["one-stroke","capability:direct","difficulty:easy"]}
```

Required fields are `id`, unique `vertices`, a non-empty `edges` list, and
normalized `tags`. Formal IDs use `direct-`, `history-`, or `multimodal-`
followed by difficulty and a two-digit sequence number. Capability is `direct`
(the default), `history_memory`, or `multimodal`; difficulty is `easy`,
`medium`, or `hard`.

Optional `start` and `end` constrain path endpoints. `solution_exists`
defaults to true; set it to false for an unsolvable graph and omit the
`solution_path` or set it to null. When supplied, an oracle `solution_path`
must traverse every edge exactly once. The loader verifies solvability under
the endpoint constraints. Repeated edges represent parallel edges; self-loops
are not supported.

History records add ordered `history_events` with move/undo actions and edge
IDs `e01`, `e02`, etc., derived from original edge-list order. The loader
validates history legality, LIFO undo, and whether the remaining graph can be
completed. Evaluation supports `incremental_state` and `step_history_only`.

Multimodal records add `source_task_id`, one `image` path relative to the
JSONL file, and renderer provenance (`renderer_version`, `render_seed`).
Use `images/<task-id>.png` with the clear renderer (`multimodal-v3`).
Evaluation input modes are `text` and `image` (default); CLI `all` selects
both. Graph difficulty is preserved independently of presentation.

The rule-conditioned track and its fields are no longer supported.
See `data/one_stroke/README.md` for generation commands, score definitions,
and migration requirements.

## Mahjong Tasks

Mahjong tasks use Riichi tile notation and are scored with the `mahjong` Python
package. They currently test tile-shape reasoning, not full yaku or score
calculation.

```json
{"id":"mj-example-009","goal":"winning_tiles","hand":["2m","3m","4p","5p","6p","7s","8s","9s","E","E","E","5m","5m"],"tags":["mahjong","riichi","goal:winning_tiles","difficulty:easy"]}
```

Required fields:

- `id`: unique task id. Use `mj-...`.
- `goal`: `winning_tiles` or `tenpai_discard`.
- `hand`: tile list.
- `tags`: normalized tags.

Tile notation:

- `1m`-`9m`: characters/manzu.
- `1p`-`9p`: dots/pinzu.
- `1s`-`9s`: bamboo/souzu.
- `E`, `S`, `W`, `N`: winds.
- `P`, `F`, `C`: white, green, and red dragons.

For `winning_tiles`, the hand should have 13 tiles and the agent must return
`{"winning_tiles":["3m","6m"]}`. For `tenpai_discard`, the hand should have 14
tiles and the agent must return `{"discard":"5m"}`. The loader validates that
each task has at least one correct answer.

## Tag Schema

Use flat tags with a `prefix:value` pattern where useful. Zebra tags include:

- `task:zebra`
- `source:WildEval/ZebraLogic`
- `capability:direct`, `capability:rule_condition`, or `capability:history_memory`
- `size:<N*M>` and `zeroeval-size:<group>`
- `difficulty:easy`, `difficulty:medium`, or `difficulty:hard`

Environment and game tasks can add task-family tags such as:

- `xiangqi`
- `one-stroke`
- `mahjong`
- `riichi`
- `euler-trail`
- `euler-circuit`
- `pikafish-opponent`
- `difficulty:easy`, `difficulty:medium`, or `difficulty:hard`

## Validation

After editing tasks, run:

```bash
export PYTHONPATH=src
python -m unittest discover -s tests
minibench run --task zebra_direct --agent direct --provider deepseek --limit 1 --dry-run
```

Dataset build and release verification scripts live under `tools/data/`:

```bash
python tools/data/build_zebra_release.py --target-total 100 --seed 20261013
python tools/data/validate_xiangqi_data.py --workers 4 --output outputs/xiangqi-validation.json
```
