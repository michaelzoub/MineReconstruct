# Qwen3.5-9B pilot

## Release v0.1.14

The [private training environment](https://app.primeintellect.ai/dashboard/environments/kafka/mine-reconstruct-training-pilot)
includes both TOML profiles and the 42 training tasks. The public source checkout
does not include the new reference datasets or benchmark outputs. Local dataset
tests and staging require the matching training and evaluation manifests and
images. Generate the synthetic split with `env/.venv/bin/python rl/build_synthetic.py`
after setting up the local renderer. The preview generator is in
`synthetic_preview/build.py`. Publishing a package does not run training.

The first stage samples four rollouts each on four training references. The selected easy, medium, and hard scenes have distinct IDs and image bytes from the held-out split. They use one reference each because the multi-angle entries visible on disk overlap with the held-out scenes and are excluded from the training manifest.

The diagnostic runner uses the same 10 turns and 24,576 completion tokens per turn as the baseline, with benchmark-derived task bounds and block budgets, a three-second construction program timeout, and four checkpoints. It retains Verifiers trajectories, rendered tool results, terminal renders, schematics, and reward diagnostics under `env/outputs/qwen35-pilot/`.

The hybrid reward maps the mean of Gemma's five axes from 1–10 to 0–1. Scaffold compliance combines existing bounds, budget, schema, multi-block, and support checks. Navigation credit requires the minimum block count and scaffold compliance, then scales with visual fidelity. The minimum-block multiplier applies after the capped violation deduction. The terminal score uses the last build even when the agent does not submit. Failed judge and renderer calls produce missing scores and carry an evaluation failure label.

## Budget and training gate

Once a compatible training backend can share the all-in budget, run diagnostics from the repository root with `env/.venv/bin/python rl/run_diagnostics.py`. It verifies the Prime inference catalog before exposing a loopback gateway. The gateway reserves the maximum full-context and full-output cost for every outbound attempt in one SQLite ledger, including timed-out attempts. Reservations are retained, and requests that could bring the reserved total over the $7.50 cap in `pilot.toml` are rejected before dispatch. Provider token usage is stored separately from the conservative reservations.

Use `summarize_diagnostics.py` with the Verifiers `traces.jsonl` and pilot `budget.sqlite3` to inspect group reward variance, submission and truncation rates, tool violations, navigation, token consumption, and costs. Review successful builds and judge responses before proceeding. Repeat judging only through the same budget guard. Check whether within-task differences reflect build quality and successful tool recovery before spending on updates.

`pilot.toml` records the desired GRPO settings. A GRPO launch requires a multimodal backend with verified token and image preservation, frozen vision parameters, gradient-norm logging, step-level checkpoints, and enforceable worst-case prices charged against this same budget, including any billed rendering and checkpoint storage. The inference gateway only covers model requests. Compare base Qwen with its checkpoint using the updated environment for both. Historic Kimi and GLM results can still be reported separately. Use those same model versions when rerunning the baselines for direct comparison.

## Hosted fidelity run and failure recovery

Use `guard_prime.py` with `prime-fidelity.toml` for the next short qualification run.
It uses private training v0.1.14, 21 training tasks, four samples per group, two groups
per update and two updates at most. The updated
prompt and tool example retain the original turn and token limits. Fidelity uses
weighted visual similarity multiplied by (0.8 + 0.1 × structure + 0.1 × navigation),
the minimum build scale and a failed-attempt discount capped at 20%. Empty builds
score zero. Judge failures are dropped. Compare the base model and checkpoints
on identical images with the same prompt and sampling settings. Check that each
build scores higher against its own photo than against unrelated photos.
The qualification configuration retains phase deadlines and caps concurrency at eight. These
changes affect throughput and which trajectories finish. Compare against the original
benchmark separately.

Use a continuously connected host with uv and a signed-in Prime CLI. The wrapper
uses Prime 0.34.1. Run `python3 rl/guard_prime.py --help` for options. Only
`--launch` creates a run. Supply an explicit `--minutes` and `--reserve-usd`.
The preflight uses the previous $14.37/hour GPU estimate plus the reserve. Verify
current prices and allow for delayed charges and non-GPU services. This is a
best-effort guard, not a spending cap. If a strict budget is required, do not
launch without an independent provider-side limit covering all services.

Keep the monitor alive. Use an always-on machine rather than relying on a laptop
during sleep. A disconnected or killed monitor cannot stop remote GPUs. On an
ambiguous launch, inspect Prime before retrying. Reconnect with `--attach RUN_ID`
and supply only the remaining time and reserve. Attaching authorizes automatic
stop. Logs are in `rl/outputs/RUN_ID.log`. If Prime is already PAUSING and rejects
stop, escalate immediately with the ID and timestamps. Only a terminal status
confirms shutdown. Emergency stop can lose work since the last READY checkpoint.

The Dec 11 incident completed six updates. MCP tool calls returned Not Found
and few rollouts earned reward during step 7. Later, insufficient funds prevented
sandbox provisioning while the pending pause waited for progress. Neither a
trainer restart nor the exact cause of the MCP failures was established.
Use `python3 -m unittest discover -s rl -p test_guard_prime.py` for offline tests.

### MCP routing in the fidelity configuration

The Qwen website benchmark in `bench/scripts/run_benchmark.py` invokes world
operations directly. In the Dec 11 hosted run the chat harness was instead in
a remote Prime sandbox. Its tool server ran on the environment worker. Verifiers
exposed the interception server to the sandbox through a tunnel, including the
MCP proxy and task/state channels. The environment logs showed 29 tunnel restarts
and seven tool startup failures fetching /task with HTTP 404 on two of those
tunnel hosts. The MCP SDK also maps a plain 404 to "Not Found". The logs don't
establish why the tunnels went down or identify the upstream for every call.

The new configuration uses the Verifiers subprocess runtime for the fixed chat
harness on the Prime environment worker. Both consumers are local and Verifiers
does not require a tunnel. This trades away a separate VM for the harness.
Use only the trusted MineReconstruct chat harness with no shell, edit or arbitrary
command tools. Generated construction code still uses the existing restricted
worker. Keep the remote runtime for any harness requiring VM isolation.
This is a launch-config change for v0.1.12. Other TOMLs do not inherit it.
If hosted admission rejects or overrides subprocess, do not silently switch back.
Prime CLI validation alone cannot confirm hosted runtime policy.

The offline regression in `env/tests/test_training_transport.py` uses in-memory
HTTP to reproduce the SDK error and test stateful edits and submission. It does
not start a listener or require a paid rollout.

## Mixed 20-step curriculum

`prime-curriculum.toml` targets the private training-only package v0.1.14.
The existing two-step profile and launch guard remain separate. The guard will
not launch this 20-step candidate. Step count does not cap time or cost.

There is one finite training source of 42 images. The 21 photographs come from the
active train manifest. The other 21 are seven width, placement and palette variants
of each preview scene. Only the user prompt and reference image go to the agent.
Worker reconstruction uses the stable scene ID to load the camera, bounds and
private data. Evaluation images are excluded.

For each draw, the difficulty sampler uses each task's last valid group mean.
An unseen task has weight 1.0. Inclusive upper thresholds 0.10, 0.35, 0.65 and
1.00 have weights 0.5, 1.5, 1.0 and 0.2 respectively. Both sources are available
from the first draw. The mix can move either way, especially if photographic
scores are systematically lower. Compare results separately by reference_kind.
A group with all-zero advantages is filtered. Four attempts per group and 16
samples per update give 80 nominal groups across 20 updates, plus retries.

Synthetic scoring runs locally on the worker without a terminal render or judge.
It uses occupied voxel IoU (35), interior voxel IoU excluding outer surfaces (25)
and correct material IDs divided by occupied union size (20). Divide that sum
by 80 and multiply by 0.8 + 0.1 × structure + 0.1 × navigation. Interior overlap
is a furniture proxy. Coordinates are exact and block state orientation is ignored
for material matching. Empty builds score zero. Photographs use the fidelity judge.
Optional agent checkpoint renders still use the renderer for either kind.

Local checks from the repository root, with the environment dependencies installed:

- To generate the assets under `env/data/synthetic`,
  run `env/.venv/bin/python rl/build_synthetic.py` with the local renderer available.
- Stage into a fresh directory using
  `env/.venv/bin/python rl/stage_prime_environment.py --curriculum /tmp/mr-mixed`.
- With compatible Prime-RL dependencies installed locally, run
  `PYTHONPATH=/tmp/mr-mixed python rl/check_curriculum.py`. It substitutes a local
  package ID and removes the hosted run label for RLConfig validation. It uses
  scripted rewards and exercises the sampler, admission gate and state restore.
  No model is loaded and no updates are performed.
- Run `pytest env/tests/test_curriculum.py` with the repository environment installed
  to check the actual scoring paths with an offline judge fixture.
