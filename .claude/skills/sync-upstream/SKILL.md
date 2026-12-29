---
name: sync-upstream
description: Merge new changes from robertvoy/ComfyUI-Distributed into this fork through a PR.
disable-model-invocation: true
---

Bring new changes from the original project, `robertvoy/ComfyUI-Distributed`, into this fork. Only read from the original project: never push, comment or open a PR there.

1. **Fetch** both sides. Add the remote if it is missing: `git remote add upstream https://github.com/robertvoy/ComfyUI-Distributed.git`. Then `git fetch origin main` and `git fetch upstream main`.
2. **Look first.** List what is new with `git log --oneline origin/main..upstream/main`. If nothing is new, say so and stop.
3. **Merge** on a new branch from `origin/main`: `git merge --no-ff upstream/main`. Do not rebase or squash, or the next sync will see the same commits again.
4. **Solve conflicts by meaning.** Read both sides and the commits behind them. The fork often has the same fix in another form: keep one version, not both, and keep what only the fork has. Also look for changes that merged cleanly but clash, such as a renamed function. If a conflict changes what users get and the right side is not clear, ask.
5. **Run all tests on the CPU**, with `CUDA_VISIBLE_DEVICES=-1` (an empty value hides nothing on Windows): `python -m pytest -q tests` and `npx vitest run`.
6. **Open a PR** on the fork: `gh pr create --repo speedyrulz/ComfyUI-Distributed --base main`. List the upstream PRs it brings in, and for each conflict which side you kept and why.
7. **Report** the PR link, the conflicts, the test results and what was not tested. Stop there: the user decides on the merge, which must be a merge commit.
