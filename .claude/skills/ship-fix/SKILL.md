---
name: ship-fix
description: Take a fix to this fork from failing test to merged PR, then update the main folder.
argument-hint: "[what to fix, or nothing for the changes already made]"
disable-model-invocation: true
---

Ship this fix to `speedyrulz/ComfyUI-Distributed`: $ARGUMENTS

With no text above, ship the changes already made on this branch. Running this skill is the user's OK to merge this one PR into the fork's `main`. It is not an OK to post anything on `robertvoy/ComfyUI-Distributed`.

1. **Branch.** Work on a branch from the latest `origin/main`, never on `main`. Leave unrelated changes out.
2. **Prove the test.** Add a test for the bug, in `tests/` for Python or `tests/web/` for the panel. Run it without the fix and see it fail for the right reason, then with the fix and see it pass. To take the fix out for a moment, save it as a patch (`git diff -- <files> > ../fix.patch`), and check afterwards that it is back in full.
3. **Run the tests on the CPU.** Hide the GPUs with the value `-1`; an empty value hides nothing on Windows.
   - Bash: `CUDA_VISIBLE_DEVICES=-1 python -m pytest -q tests`
   - PowerShell: `$env:CUDA_VISIBLE_DEVICES='-1'; python -m pytest -q tests`
   - Check it first: with the same setting, `torch.cuda.is_available()` must be `False`.
   - Panel: `npx vitest run`

   If a test really needs a GPU, stop and ask first, with the steps and the estimated time.
4. **Open the PR** against the fork's `main`. Name the base repository, because `gh pr create` can pick the original project for a fork: `gh pr create --repo speedyrulz/ComfyUI-Distributed --base main`. Say what was wrong, what changed, how the test failed without the fix, and what was not tested.
5. **Wait for every check** on the PR's last commit. "Real ComfyUI master" may fail without turning the run red: read its log, and go on only if the same test fails on `main` too. Fix any other failure. Never skip or weaken a test to get a pass.
6. **Merge** with a merge commit, as this fork's history does.
7. **Update the main folder**, `F:\coding\ComfyUI-nodes\ComfyUI-Distributed`:
   - Look first with `git status` and `git branch --show-current`. If it is not on `main`, or has changes to tracked files, stop and say so.
   - Then run `git pull --ff-only origin main`.
   - Leave `gpu_config.json`, the running ComfyUI, its settings and its other nodes alone. Say if ComfyUI needs a restart to load the fix; do not restart it.
   - If this session cannot reach that folder, give the user the command.
8. **Report** the PR link, the result, and plainly what was not tested. End with two or three choices and your pick.
