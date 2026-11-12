# Service-level checks of the controller (trial root only)

Run against `trial-config.json` (root `trial/`, unit `artmage-autonomous-trial`, its own seeds and tiny budgets).
Results are recorded in `README.md` ("確認済み"). None of this touches the main root.

1. `register` a fresh trial root.
2. `start` -> the transient user unit is active; `status` shows phase evaluating/training; a second `start` is refused.
3. Wait until the first training job has written a window; `stop` (graceful) -> the job ends at the next window
   boundary, a verified checkpoint is published, phase `stopped`, STOP=now, no child pid, unit inactive.
4. `resume` -> continues from that checkpoint (new episodes, next seed index), learner/env decisions increase.
5. While a training job runs, `kill -9` the child python -> the controller records a crash, charges the decisions
   conservatively, waits, and retries from the last verified checkpoint (seed position does not go back).
6. `stop --now` -> SIGTERM to the controller; the child is killed; phase `stopped` (reason `signal`), latest unchanged.
7. Check that no process of the trial remains and that the main root, old research areas and shared runtime are
   unchanged (`git status`, migration/verify_transfer.py).
