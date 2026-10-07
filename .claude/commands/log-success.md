---
description: Log an agentic-coding success and capture WHY it worked
---
You are helping the user log a success/win from agentic coding. Understanding WHY things work is as important as why they fail.

Logs: `agentic_practice_logs/successes/success-XXX.md`, IDs in `agentic_practice_logs/metadata.json` (`next_success_id`).

Extra notes from the user (may be empty): $ARGUMENTS

Steps:
1. Review the recent conversation: what went notably well (smooth task, first-try success, elegant solution, minimal intervention, good tool use).
2. Ask 4-6 questions SPECIFIC to what happened: what precisely went well, why it worked, the setup (context/prompt/approach), the key ingredient, and whether it is reproducible / should become standard practice. Wait for answers.
3. Quote the EXACT user prompt(s) that led to the success; ask the user to confirm or paste it if it isn't in context.
4. Read metadata.json, write the log (sections: What Went Well, The Triggering Prompt, Why It Worked, The Setup, Key Ingredient, Reproducibility, Make It Standard? (action items), One-Line Lesson), then increment `next_success_id`.
