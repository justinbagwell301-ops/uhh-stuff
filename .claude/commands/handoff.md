---
description: Write a handoff summary so a fresh session can continue the work
argument-hint: [notes on what to focus on]
---
Write a concise handoff for continuing this work in a fresh session (after /clear or in a new session). Focus on: $ARGUMENTS

Include: the goal and the user's standing requirements (quoted where exact wording matters); what is done (files, commits, branch); what is in progress and the exact next steps; key decisions and why; known problems/open questions; commands to restore the working environment. Leave out debugging history that no longer matters.

Save it to `HANDOFF-latest.md` at the repo root (and, for the Jak project, also update `jak-model-swap/v20_fit/HANDOFF.md`). Then show the user the file path and a 3-line summary.
