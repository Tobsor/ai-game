# Agent Test Instructions

This file defines instructions for work on stage-based agent testing, judge metrics, and test reports.

## Scope

Apply these rules when changing any of the following:
- [TestRunner.py](./TestRunner.py)
- [AgentTest.py](./AgentTest.py)
- [appraisal_support.py](./appraisal_support.py)
- [models.py](../models.py) test-related models
- Stage test fixture CSV files in [data/test_data/](../data/test_data/)
- Stage test fixture JSON files in [test/](./)

## Stage test workflow

- Use judge-based metric evaluation for stage tests.
- Expect a concrete test suite as input and execute suite rows directly.
- Keep test-row schemas aligned between CSV and JSON fixtures.

## Test fixture taxonomy

- `category` is the high-level group.
- `type` is the concrete scenario subtype.
- Keep category/type values consistent across fixture formats and report outputs.

## Report output shape

- Keep report columns minimal and non-duplicative.
- Keep one numeric score field (`score`) per metric result.
- Keep `category` and `type` as distinct fields in results.

## Judge metric behavior

- Every listed metric must produce exactly one result.
- Author-note alignment metrics are mandatory when present.
- Missing author notes must fail the author-note metric with explicit explanation.

## Retrieval-related evaluation rules

- Evaluate retrieval expectations using observable execution evidence, not assumptions.
- Use `execution_context` retrieval traces (especially `retrieved_context.history` and request fields) to determine whether retrieval happened.
- If notes require retrieval, score must reflect whether retrieval evidence is present.
- If notes state retrieval is not needed, score must reflect whether unnecessary retrieval was requested.

## Explanation quality rules

- Explanations should be concise and focused on score justification.
- If score is reduced, explanations must explicitly name the unmet aspects that caused penalties.
- Enforce explanation quality through evaluator prompt instructions.

## Verbosity heuristics for character-fit checks

Use these pseudo-heuristics where verbosity is evaluated:
- `brief`: max 1 sentence
- `short`: 1-3 short sentences
- `normal`: no strict sentence cap, but should remain within 500 characters
- `long`: use when more than 500 characters are needed for detailed explanation

## Prompting strategy for metrics

- Prefer prompt-guidance improvements in the judge instructions before adding extra post-processing logic.
- Keep metric guidance explicit, stage-specific, and tied to observable evidence.
