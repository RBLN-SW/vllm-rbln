# Agent instructions for vllm-rbln

vllm-rbln is a vLLM platform plugin for Rebellions NPUs. Source lives in `vllm_rbln/`, tests in `tests/`.

Two documents own their subjects; read them rather than duplicating them here:

- Environment setup, dependency and lockfile policy: `DEVELOPMENT.md`
- PR process and issue labels: `CONTRIBUTING.md`

## Accountability

A pure agent-authored change is not acceptable. Upstream vLLM states the same rule in its own `AGENTS.md`. The submitting human reads every changed line, runs the tests, and can defend the change without the agent. If you cannot say why a line is there, delete it rather than ship it.

## Commands

Run everything through `uv`. Never use the system `python3` or a bare `pip`.

```bash
uv run --no-sync pytest tests/vllm/v1/worker/test_worker.py::<one test> -x
uvx pre-commit run --files <every file you changed>
```

Use the narrowest test target that covers the change. Start by running the specific affected test, such as `test_file.py::test_name`, and widen to the full test file only when necessary. Do not start by running an entire test directory.

Run `pre-commit` through `uvx`, since it is not a project dependency. Pass `--files` explicitly to avoid depending on the current staging state.

A new `.py` file needs the Apache header that every other file carries; `check-license-header` rejects it otherwise. Copy the header from a neighbouring file.

`tests/vllm/` defines four session options (see its `conftest.py`):

- `--model-compile` — opt into whole-model compiles, minutes per test
- `--num-hidden-layers N` — build only the first N decoder layers
- `--shard-count N` — split selected tests into N deterministic shards
- `--shard-index I` — run zero-based shard I; spawned children do not split again

They do not exist in `tests/optimum/`. The vllm suite always uses device tensors.

## Terms

The codebase already has a word for each of these. Use it, and do not reach for a synonym because the sentence reads better.

- **model impl path**, short form **model path** — which model implementation runs. The two are the **vllm model path** and the **optimum model path**, each named after the implementation it selects, and that name is the word in prose and in identifiers alike: `tests/vllm/` and `tests/optimum/`, `platform/vllm_impl.py` and `platform/optimum_impl.py`. Not "native", which used to be the prose form for the vllm model path and reads as a second concept next to it. Not "backend", not "mode". `torch.compile` describes how the vllm model path works and is not its name.
- **suite** — a top-level test tree: `tests/vllm/`, `tests/optimum/`.
- **lane** — a slice of a suite selected by a flag, a mark, or the device mode: the default lane, the `--model-compile` lane, the cpu and device lanes.

## Two model paths

Upstream's `--model-impl` selects the model path. `vllm` is the vllm model path, `transformers` and `optimum` are the optimum one, and `auto` (the default) leaves it to `resolve_model_impl()`, which takes the path this process was handed, and otherwise the one the model asks for: optimum where optimum-rbln implements the architecture, and vllm where it does not. Anything else is refused. `resolve_model_impl()` reads it before the config exists, and `create_engine_config` hands the field back its default so upstream's own resolution is untouched. A built `additional_config` names the path by being one of the two classes, and disagreeing with the flag is refused. `VLLM_RBLN_USE_VLLM_MODEL=1` still means `vllm`, warns, and goes away in 0.14.0.

| Path         | Owns                                                                        |
| ------------ | --------------------------------------------------------------------------- |
| optimum      | `model_executor/models/optimum/`, `utils/optimum/`, `v1/worker/optimum_*.py`, `platform/optimum_impl.py` |
| vllm         | `models/`, `patches/`, `compilation/`, `v1/worker/` except `optimum_*`, `platform/vllm_impl.py` |
| shared       | everything else, including `config.py`, which holds both paths' config classes |

**`config.py` defines the selector; only `__init__.py` and `platform/__init__.py` branch on it.** Do not branch on the model path anywhere else. Path-specific code belongs in the module that path owns.

- Say which path or paths you changed in the PR description.
- A change to one path must not alter the other. If it appears to need both, stop and ask before writing code.
- A new env var goes in three places in `envs.py`: the `TYPE_CHECKING` block, the `environment_variables` dict, and either `RBLN_COMPILE_ENV` or `RBLN_NON_COMPILE_ENV`. The two sets partition the mega-cache bundle key, and `test_mega_cache.py` asserts they cover every variable.
- Suites carry the path: `tests/vllm/` adopts `vllm` in its conftest and scrubs `VLLM_RBLN_*`; `tests/optimum/` has no suite-level conftest, so the tests there that build an engine name `optimum` themselves. An exported `VLLM_RBLN_USE_VLLM_MODEL` therefore changes what the rest of `tests/optimum/` exercises without failing.
- Do not select the model path inside a test to escape its suite.

## The vllm model path: runner and models

The model runner is shaped after upstream's Model Runner V2 (`vllm/v1/worker/gpu/`): the same module layout, class and method names, and call order. Keep it that way, so an upstream change maps onto ours by name.

- Behavior that belongs to a kind of model goes in its `ModelState` (`v1/worker/model_states/`) or its speculator (`v1/worker/spec_decode/`), not in a branch of the runner.
- A model lives in `vllm_rbln/models/<name>/model.py`: subclass upstream's class and swap in the RBLN layers after `super().__init__`. `vllm_rbln/models/` does not import `vllm_rbln/patches/`, and `model_executor/models/` holds the optimum path only.
- Reuse upstream by inheriting from it or by borrowing its methods. When the upstream implementation is built around the GPU — CUDA graphs, device-side Triton kernels, a flat `[tokens, hidden]` layout, shapes that change every step, streams and events — write the RBLN implementation instead of bending upstream's or patching it, and keep upstream's names and interface so the two stay comparable.
- A feature the runner does not support yet is refused in `refuse_unported`, one RBLN does not support at all in `platform/vllm_impl._validate`. Both fail at start-up with a clear error; neither silently ignores a setting.

### Adding a model

1. Write `vllm_rbln/models/<name>/model.py`. Subclass upstream's class and, after `super().__init__`, make the layers RBLN's. Where upstream builds a layer with no hook to swap it, reassign `__class__` to an RBLN subclass that replaces `forward` only. `models/qwen3/` swaps the attention; `models/qwen3_moe/` also swaps the MoE block. The module docstring says what is swapped and why.
2. Add one line to `SUPPORTED_MODELS` in `vllm_rbln/models/__init__.py`. That line registers the class with upstream's `ModelRegistry` and admits the architecture in `_validate`, which refuses every architecture not listed. A draft model (MTP, EAGLE, DFlash) is listed the same way.
3. Test it. Unit tests for what the model swaps go in `tests/vllm/models/test_<name>.py`. Add the model to `tests/vllm/compile/models.py` for the compile smoke, and to `tests/vllm/basic_correctness/` when its output is compared with HF. Both are `model_compile` lanes.

Code that one model needs lives in its directory, beside `model.py`: its attention (`attention.py`), the HF config upstream does not ship yet (`config.py`), the config hook it registers in `MODELS_CONFIG_MAP`, and a `ModelState` when the default one does not fit, which the model returns from `get_model_state_cls()`. The shared directories hold what a kind of model shares, under upstream's names: `v1/worker/model_states/` (default, Mamba hybrid), `v1/attention/backends/` (flash, MLA, Mamba, GDN), and `v1/worker/spec_decode/<method>/`. A `patches/` module only registers these into upstream's registries, importing them from `models/<name>/`. A model-specific file joins a shared directory only when upstream keeps a same-named one there, as `spec_decode/gemma4/` does.

## Patching upstream vLLM

`vllm_rbln/patches/` adapts upstream vLLM for RBLN. Both mechanisms live in `patches/registry.py`, both take a required `reason`, and only the vllm model path applies them. Registrations go first, then patches.

Two places apply them, and each applies all of them. `register_ops()` covers every process that inherits a resolved model path. It runs before the arguments are parsed, so it cannot cover the process that resolves the path itself; `platform/vllm_impl.patch_upstream()` does, from the post-parse window of `pre_register_and_update()`.

**Avoid patches.** Most RBLN behavior now lives in code RBLN owns — the runner, the model states, the models — so most changes need no patch. Reach for the mechanisms in this order:

1. An upstream extension point, through `@add_registration`: `base_cls.register_oot(...)`, a `PlatformEnum.OOT` entry in a kernel registry, an entry in `MODELS_CONFIG_MAP`, and so on. `patches/oot.py` is the worked example. A registration survives an upstream refactor; a replaced symbol does not.
2. A subclass in `models/`, or an RBLN implementation in the runner (see the section above).
3. **`@register_patch`, which overwrites an upstream symbol, as the last resort.** Make `reason` say what upstream cannot express — not what the replacement does. When you are unsure whether an extension point exists, ask instead of defaulting to a patch.

Owning the code is the default, and a patch has to win on cost. A patch is legitimate when:

- The change is in upstream code RBLN does not own — the engine core, the scheduler base, config resolution — or needs a registration or class swap where upstream offers no hook.
- Owning it would mean copying upstream. Reaching one inner piece means subclassing every class on the way down (the model builds the decoder layer, which builds the attention, which builds the one module to change), or the RBLN class would be an upstream copy with a few lines changed. A copy drifts from upstream without a signal; a patch replaces one symbol, and the registry raises when that symbol moves.
- An upstream bug, or a fix that is not released yet. Cite the upstream issue and give the version that removes the need, such as `TODO(vllm>=0.26.0): delete`. A temporary patch with no removal condition becomes a permanent one.

Judge the cost by the code you would write: if most of a subclass would be lines copied from upstream, patch the one symbol instead. Keep the patch to the smallest symbol that carries the change, not the class or module around it. When both routes are large, ask before writing either.

The registry rules:

- Never `setattr` an upstream symbol from `patches/`. Every replacement here goes through the registry, which verifies that it took. `platform/` is the narrow exception, for the entry points that run before the model path is known and for the optimum path, neither of which the registry reaches; each site says why.
- A new module under `patches/` must be added to the import list in `patches/__init__.py`. A decorator in a module nobody imports registers nothing.
- Duplicate keys and duplicate targets raise. Two patches may share a target only when their `condition` predicates are mutually exclusive.
- `priority` applies `0` first and `100` last, default `50`. Importing a `patches/` module only registers; nothing touches upstream until `apply_registered_patches()` runs.
- `build=True` makes the decorated object a zero-argument factory that the registry calls at apply time. Use it when building the replacement reads a target another patch replaces: give it the later `priority`, and the factory sees the patched value.
- Pass `verify` when "the attribute is now our object" does not prove the patch took effect.

## Language

Everything in the repository is written in English: code, comments, docstrings, log and error messages, test names, docs, commit messages, PR titles and bodies. This extends the English requirement in `CONTRIBUTING.md`.

Conversation with the user is not a repository artifact. Reply in the language the user writes in.

## What not to publish

This repository is public. Absolute measurements stay out of it: throughput, latency, memory footprint, and accuracy from an internal run do not belong in code, comments, tests, docs, commit messages, or PR descriptions. Benchmark scripts live here; their results do not.

A relative change is fine. Say that something got a third faster, not what the two numbers were, and keep the raw figures to an internal channel.

Upstream vLLM asks for eval results in the PR description. That convention does not apply here.

## Scope

- Look for an existing utility or mechanism before writing a significant amount of new code.
- Do not build an abstraction for a single use. Three similar lines beat a premature abstraction.
- Do not create a module to hold a single function. A `patches/` module is the exception: it exists for its registrations, and being imported from `patches/__init__.py` is the whole contract.
- Before adding a file, a class, or a layer of indirection, name the second caller. If there is none, put the code where the one caller already lives.
- Do not add error handling for states that cannot occur.
- Do not create files nobody asked for — docs, examples, scripts, changelogs.
- Delete the scratch files you made while iterating.
- Prefer fixing the underlying problem over a local workaround, even when that means a larger refactor. If the refactor is out of scope, say so and ask.
- Do not refactor, rename, or reformat code that is not part of the fix. A refactor is its own PR.

## Failure handling

Code either succeeds or fails with a clear error.

- Do not catch `Exception` or use a bare `except` to get past a problem.
- `except: pass` and `except: continue` hide the failure. Do not write them.
- Do not route a case that cannot happen into an `else`. Use `assert` or `raise`. An `if` is for two paths that both really occur.
- Do not add a fallback, a default, or a silent recovery that was not asked for.
- Delete removed code completely: no renamed `_var` leftovers, no dead re-exports, no `# removed` comments.

## Comments

- Do not restate what the code says. If a comment narrates the next line, delete it and let the name carry the meaning.
- Do not describe your changes or address the reader in a comment. The commit message and the PR body are for that.
- Do not add or edit comments in code you did not otherwise change.
- Comments are for invariants, non-obvious constraints, and why an unusual approach was taken.
- **One place per fact.** The file carries what a reader must know to change this code safely. The PR description carries how we found out and why the shape is what it is. Do not put the second in the first.
- **A comment block stays at or under 5 lines, a `reason=` at or under 400 characters, and a docstring's text at or under 15 lines; `Args:` and `Returns:` blocks do not count.** Nearly all of the repository is already inside these. When you need more, the surplus belongs in the PR description: leave only the lines a future reader cannot re-derive. The squash merge stamps `(#1234)` on the subject line, so `git blame` reaches the rest on its own. Splitting one long block into two shorter ones is not a fix.
- Do not move the surplus into the commit message instead. The squash merge keeps the subject line and discards the body, so a commit message does not survive the merge.
- Assume the reader knows vLLM and RBLN hardware. The module comments in `vllm_rbln/__init__.py` and `vllm_rbln/envs.py` are the intended level.

## Tests

- A test must fail without the change it covers. Verify that; do not assume it.
- Cover what the change touched. Do not test pre-existing logic, third-party functions, or statically defined values.
- Extend an existing file, `conftest.py` fixture, or `utils.py` helper before adding a new file.
- Do not add a test that is skipped as a placeholder. A test that never runs covers nothing while reading as coverage that exists.
- `--strict-markers` turns a misspelled mark into a collection error, but a mark you leave off is silent. Forgetting `model_compile` is how a whole-model compile ends up in the lane that runs on every PR.
- The `model_compile` and `use_device` marks exist in `tests/vllm/` only.
- `tests/optimum/optimum_correctness/` holds `fire` CLI scripts, not pytest tests. Do not add `test_*.py` there.

## Reporting

- If you cannot finish, do not produce a plausible partial result. Stop and say what blocked you.
- End every task by saying what you did not do: tests you could not run, hardware you do not have, assumptions you could not check.
- Do not state a hypothesis as a fact.
- Tests that break after your change are your regressions. Debug them. Do not stash or revert to check whether they also fail on `main`.

## When a rule is in the way

Some of the rules above cost something to follow. When you believe a case is a real exception — a comment no naming can replace, a workaround whose root fix is out of scope, a change that must touch both model paths — stop and ask before writing the code. Do not decide it alone, and do not work around it quietly.

## Commits and PRs

Follow the existing convention: `type(scope): summary`, for example `fix(mega-cache): key the bundle on the warm-up graph set`.

Explain intent. Summarise what changed in a line or two, then spend the space on what the diff cannot show — the reason behind an unusual approach, a constraint that forced the shape, a tradeoff that was weighed. Do not walk through the diff file by file; that is the part a reader can already see.

The two have different lifetimes. The squash merge keeps the subject line and discards the body, so a commit message is read during review and then gone, while the PR description is what `git log`'s `(#1234)` still points at. Write commit messages for the reviewer. Where both would carry the same explanation, it goes in the PR description and the commit message stays short.

## Skills

Read and follow the matching skill at the point it applies:

- Adding or changing tests under `tests/vllm/`: `.claude/skills/writing-tests/SKILL.md`
- Investigating a bug, a test failure, or unexpected behavior: `.claude/skills/debugging/SKILL.md`
- Before claiming a change is done: `.claude/skills/finishing-a-change/SKILL.md`
