---
name: llm-labeling
description: >-
  Use for any LLM labeling and structured data extraction from
  unstructured text. Use whenever labeling, annotating, classifying,
  or extracting structured fields with an LLM (local or API).
---

# LLM labeling

Use [DELM](https://center-for-applied-ai.github.io/delm/) for any LLM
labeling or structured extraction. Do not write a custom prompt loop,
schema validator, retry wrapper, or batch script for this.

How to define a schema, run an extraction, estimate cost, or evaluate
against labels is in the docs. Read them and use what DELM already
provides.

- Docs: <https://center-for-applied-ai.github.io/delm/>
- Getting started: <https://center-for-applied-ai.github.io/delm/getting-started/>
- GitHub: <https://github.com/Center-for-Applied-AI/delm>

To check whether a prompt labels the same text consistently, use
`measure_stability` from `delm.utils.stability`. Do not rerun `extract`
yourself to compare: the semantic cache returns identical answers.

- Stability: <https://center-for-applied-ai.github.io/delm/reference/stability/>
- Prompt refinement recipe: <https://center-for-applied-ai.github.io/delm/advanced/prompt-refinement/>

Don't rewrite an llm labeling pipeline with DELM unless explicitly asked.
