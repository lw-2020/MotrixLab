# Task Plan: Create a project-local skill

## Goal
Create and validate a project-local Codex skill for completing MotrixLab reinforcement-learning bootcamp weekly reports.

## Current Phase
Phase 2 — design and approval

## Phases

### Phase 1: Requirements & Discovery
- [x] Confirm that the workspace has no existing project-local skill directory or task record.
- [x] Identify the skill's purpose, triggering phrases, and target location.
- [x] Clarify expected handling for incomplete inputs and failed task execution.
- [ ] Confirm the output folder and file naming convention for future weeks.
- [x] Confirm the output folder and file naming convention for future weeks.
- **Status:** complete

### Phase 2: Design & Approval
- [x] Compare suitable skill structures and present a concise design.
- [x] Obtain user approval before creating the skill.
- [x] Write and self-review the design specification.
- [x] Obtain user approval of the committed specification.
- [x] Write an implementation plan.
- **Status:** complete

### Phase 3: RED-GREEN Authoring
- [ ] Execute the approved skill implementation plan.
- **Status:** in_progress

### Phase 4: Validation & Delivery
- [ ] Validate the skill metadata and forward-test the workflow when appropriate.
- [ ] Report the files created and verification results.
- **Status:** pending

### Phase 5: Chinese planning-with-files workflow activation check
- [x] Run the user-specified `npx skills use` command and read its complete captured output.
- [x] Read the available same-named Chinese skill instructions and run its session catch-up process.
- [x] Record that no skill was generated in this workspace; do not treat the empty output as an installation.
- **Status:** complete

## Key Questions
1. No open requirement questions.

## Decisions Made
| Decision | Rationale |
|---|---|
| Start with discovery | A useful skill needs concrete triggers and examples before its instructions are authored. |
| Store the skill in `.codex/skills/` | The user requested workspace-only availability. |
| Stop on blockers | The user wants confirmation rather than inferred content when materials, execution, or results are incomplete. |
| Standard output layout | Use `homework/hw{N}/weekly_report.md` and `homework/hw{N}/images/`. |
| Start with a workflow-only skill | Requirements vary by week; add scripts only after a stable repeated operation emerges. |
| Do not start implementation on `main` without confirmation | The execution workflow requires explicit user consent or an isolated worktree. |

## Errors Encountered
| Error | Attempt | Resolution |
|---|---:|---|
| Git index was read-only in sandbox | 1 | Re-ran the same, narrow commit with user-approved escalation. |
| Plan patch had an invalid hunk | 1 | Split the plan creation into smaller patches and ensured every added line is prefixed. |
| `npx skills use` produced no generated instructions | 1 | Captured and read the complete 0-byte output; used an accessible same-named support directory only to follow the requested workflow, not as evidence of installation. |
