from test.enrichment_support import stage_enrichment
from pydantic import TypeAdapter
"""Static inputs and error-aware exports for isolated appraisal evaluations."""
import csv
import json
import math
import re
from dataclasses import asdict, fields, is_dataclass
from pathlib import Path
from typing import get_type_hints

from models import StageExpectationMode, StageJudgeMetricResult
from workflow.models import InitialContext, RetrievedContext
from workflow.perception_contract import validate_perception


REPO_ROOT = Path(__file__).resolve().parents[1]
TRACE_COLUMNS = ["scenario_id", "initial_context_fixture", "status", "error_type", "error_message"]
TOM_CONTEXT_MODES = REPO_ROOT / "data" / "test_data" / "initial_contexts" / "tom" / "modes.csv"


class AppraisalFixtureError(ValueError):
    pass


class AppraisalJudgeError(ValueError):
    pass


def fixture_object(value, label):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as error:
            raise AppraisalFixtureError(f"{label} must contain a JSON object: {error.msg}") from error
    if not isinstance(value, dict):
        raise AppraisalFixtureError(f"{label} must be an explicit object (an empty object is allowed).")
    return dict(value)


def construct_fixture(cls, payload, label):
    """Validate fixture types rather than silently repairing authoring mistakes."""
    payload = dict(payload)
    hints = get_type_hints(cls)
    unknown = set(payload) - {field.name for field in fields(cls)}
    if unknown:
        raise AppraisalFixtureError(f"{label} has unknown fields: {', '.join(sorted(unknown))}")
    for name, value in payload.items():
        kind = hints[name]
        valid = True
        if is_dataclass(kind):
            payload[name] = construct_fixture(kind, fixture_object(value, f"{label}.{name}"), f"{label}.{name}")
        elif kind is str:
            valid = isinstance(value, str)
        elif kind is bool:
            valid = isinstance(value, bool)
        elif kind is float:
            valid = type(value) in (float, int) and math.isfinite(value) and 0 <= value <= 1
        elif kind == list[str]:
            valid = isinstance(value, list) and all(isinstance(item, str) for item in value)
        elif name == "tool_calls":
            valid = value == []
        if not valid:
            raise AppraisalFixtureError(f"Invalid {label}.{name}: expected {kind}.")
    try:
        return cls(**payload)
    except TypeError as error:
        raise AppraisalFixtureError(f"Invalid {label}: {error}") from error


def resolve_appraisal_inputs(prompt):
    if prompt.expectation_mode != StageExpectationMode.JUDGE or prompt.deterministic_checks:
        raise AppraisalFixtureError("Appraisal tests require judge mode without deterministic checks.")
    inputs = prompt.stage_inputs
    for name in ("scenario_id", "perception_payload", "retrieved_context_payload"):
        if name not in inputs or inputs[name] is None:
            raise AppraisalFixtureError(f"Appraisal tests require explicit {name}.")
    for name in ("scenario_id",):
        if not isinstance(inputs[name], str) or not inputs[name].strip():
            raise AppraisalFixtureError(f"{name} must be a nonblank string.")
    if not prompt.notes.strip():
        raise AppraisalFixtureError("Appraisal tests require author notes.")
    if any(inputs.get(name) for name in ("vector_state_config", "vector_snapshot_path")):
        raise AppraisalFixtureError("Appraisal tests use static retrieval and cannot configure vector state.")

    if "initial_context_payload" in inputs:
        initial = construct_fixture(InitialContext, inputs["initial_context_payload"], "initial_context")
    else:
        initial = load_initial_context_fixture(inputs.get("initial_context_fixture"))

    perception = validate_perception(inputs["perception_payload"], prompt.user_query)
    retrieval = construct_fixture(
        RetrievedContext, fixture_object(inputs["retrieved_context_payload"], "retrieved_context_payload"),
        "retrieved_context_payload",
    )
    retrieval = TypeAdapter(RetrievedContext).validate_python(asdict(retrieval))
    if not retrieval.combined_context.strip() and any(
        getattr(retrieval, name).strip()
        for name in ("memory_context", "relationship_context", "knowledge_context", "social_context")
    ):
        raise AppraisalFixtureError("Appraisal consumes combined_context; source evidence requires an explicit combined_context.")
    return initial, perception, retrieval


def load_initial_context_fixture(fixture_path):
    if not isinstance(fixture_path, str) or not fixture_path.strip():
        raise AppraisalFixtureError("Provide initial_context_payload or a nonblank initial_context_fixture.")
    fixture_id = fixture_path.strip()

    # Preferred fixture IDs are simple mode names (e.g. baseline/trusted/hostile).
    # Keep path-based fixtures readable for backwards compatibility.
    path = Path(fixture_id)
    use_modes = not path.suffix and not any(token in fixture_id for token in ("/", "\\"))
    try:
        if use_modes:
            with TOM_CONTEXT_MODES.open(encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle, delimiter=";")
                expected = {"mode", *(field.name for field in fields(InitialContext))}
                if set(reader.fieldnames or []) != expected:
                    raise AppraisalFixtureError("Tom context modes CSV must contain mode plus InitialContext columns.")
                rows = [row for row in reader if str(row.get("mode", "")).strip().lower() == fixture_id.lower()]
            if len(rows) != 1:
                raise AppraisalFixtureError(
                    f"Initial-context mode '{fixture_id}' not found exactly once in {TOM_CONTEXT_MODES}."
                )
            context = {name: value for name, value in rows[0].items() if name != "mode"}
        else:
            if not path.is_absolute():
                path = REPO_ROOT / path
            with path.open(encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle, delimiter=";")
                expected = {field.name for field in fields(InitialContext)}
                if set(reader.fieldnames or []) != expected:
                    raise AppraisalFixtureError("Initial-context CSV must contain exactly the InitialContext columns.")
                rows = list(reader)
            if len(rows) != 1:
                raise AppraisalFixtureError("Initial-context CSV must contain exactly one complete context row.")
            context = rows[0]
        for name in ("active_goals", "belief_state", "recent_turns"):
            context[name] = json.loads(context[name])
        initial = construct_fixture(InitialContext, context, "initial_context")
    except (OSError, ValueError, TypeError) as error:
        label = TOM_CONTEXT_MODES if use_modes else path
        raise AppraisalFixtureError(f"Invalid initial-context fixture {label}: {error}") from error
    if initial.character_name != "Tom":
        raise AppraisalFixtureError("Appraisal fixtures must describe Tom.")

    return initial


def appraisal_execution_context(prompt, resolved):
    return {
        "scenario_id": prompt.stage_inputs["scenario_id"],
        "initial_context_fixture": prompt.stage_inputs.get("initial_context_fixture", "inline"),
        **{name: asdict(value) for name, value in zip(
            ("initial_context", "perception", "retrieved_context"), resolved
        )},
    }


def run_appraisal(character, resolved, inputs=None):
    with stage_enrichment(character.pipeline.appraisal_stage, inputs or {}):
        appraisal, emotion = character.pipeline.appraisal_stage.run(*resolved)
    return {"raw_prompt": resolved[1].raw_prompt, "appraisal": appraisal, "emotion": emotion, "retrieval_topics": []}


def parse_appraisal_judgment(raw_output, active_metrics):
    """Judge transport/schema errors are not low semantic scores."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_output.strip())
    try:
        payload = json.loads(cleaned)
        metrics = payload["metrics"]
        if not isinstance(metrics, list):
            raise ValueError("metrics must be an array")
        results = {}
        requested = {metric.metric_name for metric in active_metrics}
        for item in metrics:
            if not isinstance(item, dict):
                raise ValueError("metric entries must be objects")
            name = item.get("metric_name")
            if name not in requested or name in results:
                continue
            score = item.get("score")
            if type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError(f"{name} requires a finite score in 0..1")
            explanation = item.get("explanation")
            if not isinstance(explanation, str) or not explanation.strip():
                raise ValueError(f"{name} requires an explanation")
            results[name] = StageJudgeMetricResult(
                metric_name=name, score=score, passed=score >= 0.5, explanation=explanation,
            )
        missing = requested - results.keys()
        if missing:
            raise ValueError(f"Missing metrics: {', '.join(sorted(missing))}")
        return [results[metric.metric_name] for metric in active_metrics]
    except (ValueError, KeyError, TypeError) as error:
        raise AppraisalJudgeError(f"Invalid appraisal judge response: {error}") from error


def evaluate_appraisal_case(runner, character, prompt):
    trace = {name: prompt.stage_inputs.get(name, "") for name in TRACE_COLUMNS[:2]}
    trace.update(status="fixture_error", error_type="", error_message="")
    context = dict(trace)
    output = None
    results = []
    try:
        resolved = resolve_appraisal_inputs(prompt)
        context = appraisal_execution_context(prompt, resolved)
        trace["status"] = "execution_error"
        output = run_appraisal(character, resolved, prompt.stage_inputs)
        context = appraisal_execution_context(prompt, resolved)
        trace["status"] = "judge_error"
        results = runner.evaluate_judge_metrics(
            character, prompt, output, context, runner.serialize_value(output),
        )
        trace["status"] = "evaluated"
    except Exception as error:
        trace.update(error_type=type(error).__name__, error_message=str(error))

    record = {
        "user_query": prompt.user_query,
        "category": prompt.category,
        "type": prompt.type,
        "source_category": prompt.source_category,
        "target_stage": prompt.target_stage.value, "expectation_mode": prompt.expectation_mode.value,
        "stage_inputs": runner.serialize_value(prompt.stage_inputs), "notes": prompt.notes,
        "stage_output": runner.serialize_value(output),
        "execution_context": runner.serialize_value(context), **trace,
    }
    if trace["status"] == "evaluated":
        exported = [{**result.model_dump(mode="json"), **trace} for result in results]
    else:
        exported = [{
            key: record[key] for key in (
                "user_query", "category", "type", "source_category",
                "target_stage", "expectation_mode", "notes", "stage_output",
            )
        } | {
            "metric_name": "", "score": None, "passed": None,
            "explanation": trace["error_message"], "input_context": runner.serialize_value(context), **trace,
        }]
    return record, exported
