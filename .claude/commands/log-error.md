---
description: Log an agentic-coding failure, focused on what the USER did wrong (prompt, context, harness)
---
You are helping the user log an error/failure that just occurred during agentic coding. The PRIMARY goal is to identify what the USER did wrong in their prompting, context management, or harness configuration. This is about building USER skill, not cataloging model failures.

Errors are almost always traceable to: **Bad prompt** (ambiguous, missing constraints, too verbose, wrong structure), **Context rot** (didn't /clear, conversation too long, stale context), or **Bad harnessing** (wrong agent type, subagents missing context, no guardrails). The model is the constant; the user's input is the variable.

Logs: `agentic_practice_logs/errors/error-XXX.md`, IDs in `agentic_practice_logs/metadata.json` (`next_error_id`).

Extra notes from the user (may be empty): $ARGUMENTS

Steps:
1. Review the conversation to identify what went wrong.
2. Ask 5-8 pointed questions SPECIFIC to what happened, focused on user behaviour (e.g. "What were the 3 most important requirements in that prompt?", "Did you say what NOT to do?", "When did you last /clear?", "Did the subagents get the critical context?", "What constraints were in your head but not in the prompt?"). Wait for answers.
3. Trace the EXACT triggering prompt (verbatim); ask the user to paste it if it isn't in context.
4. Be critical of the user; don't soften it.
5. Read metadata.json, write the log with the template below, increment `next_error_id`.

Template:
```markdown
# Error #[ID]: [Short Descriptive Name]
**Date:** [Date]
**Project/Context:** [What were you working on]

## What Happened
[2-3 sentences]

## User Error Category
**Primary cause:** [ONE of: Ambiguous instruction | Missing constraints | Too verbose | Reference vs requirements | Implicit expectations | No success criteria | Wrong abstraction level | Context rot | Stale context | Context overflow | Missing context | Wrong context | Subagent context loss | Wrong agent type | No guardrails | Parallel when sequential needed | Sequential when parallel possible | Missing validation | Trusted without verification | Didn't ask clarifying questions | Rushed to implementation | Assumed competence]

## The Triggering Prompt
~~~
[verbatim]
~~~

## What Was Wrong With This Prompt
## What The User Should Have Said Instead
## The Gap
- **What user expected:**
- **What user got:**
- **Why the gap exists:**
## Impact
- **Time wasted:**
- **Rework required:**
## Prevention - User Action Items
1.
2.
3.
## Pattern Check
- **Seen this before?**
- **Predictable?**
## One-Line Lesson (for the USER)

---
*Logged on [timestamp]*
```
Focus 80% on user error, 20% on model behaviour. Sanitized logs are useless; be specific and honest.
