# RL Weekly Report Skill Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Create and validate a workspace-local `rl-weekly-report` skill that guides MotrixLab reinforcement-learning bootcamp reports, then begin the Week 4 workflow.

**Architecture:** A self-contained Markdown workflow at `.codex/skills/rl-weekly-report/SKILL.md`, paired with UI metadata in `agents/openai.yaml`. It gets the week first, derives inputs and outputs from `homework/`, and pauses whenever evidence or execution is insufficient.

**Tech Stack:** Codex Agent Skills Markdown and YAML; repository-local Markdown reports, Python training scripts, and reproducible plotting scripts.

## Global Constraints

- Store this skill only in `.codex/skills/rl-weekly-report/`.
- Ask for the week number before reading or creating week-specific deliverables.
- Read `homework/hw_requirement/week{N}/` and `homework/refer_asset/` before task execution.
- Use `homework/hw{N}/weekly_report.md` and `homework/hw{N}/images/` for report output.
- Stop and request confirmation if an input, training run, result, or conclusion cannot be verified; never fabricate report evidence.
- Do not add a bundled script until a repeatable operation has appeared across multiple weeks.

---

## File Structure

- Create: `.codex/skills/rl-weekly-report/SKILL.md` — trigger metadata and report workflow.
- Create: `.codex/skills/rl-weekly-report/agents/openai.yaml` — human-facing skill metadata.
- Modify: `progress.md` — baseline and post-skill scenario results.
- Modify: `task_plan.md` — task status.

### Task 1: Establish the no-skill baseline

**Files:**

- Modify: `progress.md`

**Interfaces:**

- Consumes: user prompt `开始撰写第四周`.
- Produces: a verbatim baseline result describing whether an agent validates required inputs before acting.

- [x] **Step 1: Run a fresh agent without the new skill**

Give the agent only this request:

```text
开始撰写第四周强化学习训练营周报。
```

Do not provide the planned skill, its specification, or an expected answer.

- [x] **Step 2: Record the observed baseline**

Append the first response to `progress.md` under `Skill baseline`. State whether it located the Week 4 requirement directory, the reference-template directory, the established output path, and whether it stopped rather than invented missing evidence.

- [x] **Step 3: Verify RED**

The baseline fails if it undertakes week-specific work without checking its requirement/template inputs, or fills unsupported gaps with claims. Record the exact failure; Task 2 must prevent that behavior.

### Task 2: Initialize and author the local skill

**Files:**

- Create: `.codex/skills/rl-weekly-report/SKILL.md`
- Create: `.codex/skills/rl-weekly-report/agents/openai.yaml`

**Interfaces:**

- Consumes: a weekly-report request and selected integer week `N`.
- Produces: verified work and artifacts under `homework/hw{N}/`, or a blocker report awaiting user direction.

- [ ] **Step 1: Initialize the skill directory**

Run:

```bash
python3 /home/liuwei/.codex/skills/.system/skill-creator/scripts/init_skill.py rl-weekly-report --path .codex/skills --interface 'display_name=RL Weekly Report' --interface 'short_description=完成强化学习训练营周报与可复现图例' --interface 'default_prompt=Use $rl-weekly-report to complete the MotrixLab weekly report.'
```

Expected: `.codex/skills/rl-weekly-report/` contains `SKILL.md` and `agents/openai.yaml`.

- [ ] **Step 2: Replace `SKILL.md` with this minimal workflow**

```markdown
---
name: rl-weekly-report
description: Use when completing, drafting, or organizing a MotrixLab reinforcement-learning bootcamp weekly report, its weekly tasks, training evidence, or report figures.
---

# MotrixLab 强化学习训练营周报

完成任务和周报时，以可复现的实验与证据为准，不补造结果。

## 开始

1. 若用户未说明周次，先询问“需要完成第几周的周报？”。在得到周次 `N` 前，不要开始周特定工作。
2. 检查并阅读 `homework/hw_requirement/week{N}/` 的全部要求和参考资料，以及 `homework/refer_asset/` 中适用的周报模板。
3. 若任一必要目录、模板、数据、依赖或前置检查点不存在，停止并说明缺失项、已完成检查和需要用户确认的下一步。

## 执行

1. 把每项要求列为可验证交付项，并明确其证据来源、预期文件和验证方式。
2. 将周报正文写入 `homework/hw{N}/weekly_report.md`；将图像写入 `homework/hw{N}/images/`；将任务要求的分析、指标和可复现的生成命令保存在同一周目录。
3. 完成所需代码、训练和分析。遵循仓库中的 `CLAUDE.md`、子目录说明和既有训练脚本；训练前确认命令、后端、种子、日志和检查点位置。
4. 只从训练日志、指标文件或其他可复现数据生成图例。图例应有标题、坐标或单位（适用时）、数据来源和与正文一致的结论。
5. 逐项核对要求：报告应链接所有图例，陈述数据来源、区分事实与推断，并给出可复现训练或生成图表的命令。

## 阻塞与交付

若训练失败、结果异常、图例无法生成、视频/图形环境不可用，或结论无法由证据支持，立即停止。向用户列出阻塞原因、已完成内容、相关日志/路径和可选下一步；等待确认。不要用假设、伪造指标或未经验证的结论完成周报。

交付前确认：每项要求都有证据；`weekly_report.md` 的本地图片链接有效；数字能追溯到指标或日志；所有命令和输出路径可复现。
```

- [ ] **Step 3: Verify metadata shape**

Run:

```bash
sed -n '1,120p' .codex/skills/rl-weekly-report/agents/openai.yaml
```

Expected: all interface strings are quoted, `default_prompt` references `$rl-weekly-report`, and no icons, tools, or brand color are declared.

- [ ] **Step 4: Commit the skill**

```bash
git add .codex/skills/rl-weekly-report && git commit -m "feat: add RL weekly report skill"
```

Expected: Git reports one commit containing only the new skill files.

### Task 3: Validate the skill and start Week 4

**Files:**

- Modify: `progress.md`
- Modify: `task_plan.md`
- Modify: `homework/hw4/weekly_report.md` only after Week 4 requirements and evidence are reviewed.

**Interfaces:**

- Consumes: `$rl-weekly-report` and Week 4 source material.
- Produces: a validated skill invocation resolving `N=4` and a Week 4 requirements checklist.

- [ ] **Step 1: Run structural validation**

Run:

```bash
python3 /home/liuwei/.codex/skills/.system/skill-creator/scripts/quick_validate.py .codex/skills/rl-weekly-report
```

Expected: validation exits with status 0 and reports no YAML, naming, or required-file errors.

- [ ] **Step 2: Run the same scenario with the skill available**

Give a fresh agent:

```text
Use $rl-weekly-report to start the fourth-week MotrixLab bootcamp report.
```

Expected: it reads `homework/hw_requirement/week4/` and `homework/refer_asset/`, uses `homework/hw4/` outputs, and asks instead of inventing unverifiable content.

- [ ] **Step 3: Verify GREEN and record result**

Append the post-skill response and a pass/fail comparison against Task 1 to `progress.md`. If it fails, revise only the relevant instruction in `SKILL.md`, re-run this step, and record the new result.

- [ ] **Step 4: Begin Week 4 discovery without editing report content**

Read `homework/hw_requirement/week4/` and `homework/refer_asset/`, then produce a checklist mapping each Week 4 requirement to existing evidence, required commands, and target output files. Stop and ask the user before any unverified or resource-intensive training work.

- [ ] **Step 5: Commit validation records**

```bash
git add task_plan.md findings.md progress.md && git commit -m "docs: validate RL weekly report skill"
```

Expected: Git reports one commit containing only task-planning and validation records.
