# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Workflow

This is the final submission repo.

- Never commit or push directly to `main`. Every change goes through a branch and a pull request.
- Branches must not remain on GitHub after merge: delete the remote branch when its PR is merged (e.g. `gh pr merge --delete-branch`, or enable "Automatically delete head branches" in the repo settings).

## Repository status

IdeaforgeHP is a repo for final code submission. At the time of writing it contains only `README.md` and a single initial commit: no source code, build system, tests, or linter configuration exists yet.

There are therefore no build, lint, or test commands and no architecture to document. Once code is added, update this file with:

- the build, lint, and test commands (including how to run a single test)
- the high-level architecture, if it spans multiple files
