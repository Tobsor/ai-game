import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Callable, TypeVar

from classes.Character import Character
from logger import configure_logging, get_logger
from models import PromptCategory, StageExpectationMode, StageName, StageTestPrompt
from test.AgentTest import AgentTest
from data_ingestion import DATA_ROOT, load_characters


situation = "{{user}} enters the village of Rack and stumbles upon {{char}}. {{char}} initiates the contact to {{user}}"
STAGE_ALL = "All stages"
CATEGORY_ALL = "All categories"

configure_logging()
logger = get_logger(__name__)

T = TypeVar("T")


def choose_option(title: str, options: list[T], label_for_option: Callable[[T], str]) -> T:
    if len(options) == 0:
        raise ValueError(f"No options available for menu: {title}")
    if not sys.stdin.isatty():
        selected_option = options[0]
        logger.info(
            "%s no interactive terminal detected; selected %s.",
            title,
            label_for_option(selected_option),
        )
        return selected_option

    import keyboard

    selected_index = 0

    def show_menu() -> None:
        logger.info("\n" * 30)
        logger.info(title)
        for index, option in enumerate(options):
            marker_left = ">" if selected_index == index else " "
            marker_right = "<" if selected_index == index else " "
            logger.info("%s %s %s", marker_left, label_for_option(option), marker_right)

    def set_index(index: int) -> None:
        nonlocal selected_index
        selected_index = index

    def up() -> None:
        set_index((selected_index - 1) % len(options))
        show_menu()

    def down() -> None:
        set_index((selected_index + 1) % len(options))
        show_menu()

    show_menu()
    up_hotkey = keyboard.add_hotkey("up", up)
    down_hotkey = keyboard.add_hotkey("down", down)
    try:
        keyboard.wait("enter")
        return options[selected_index]
    finally:
        keyboard.remove_hotkey(up_hotkey)
        keyboard.remove_hotkey(down_hotkey)


def read_characters(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Character CSV not found: {path}")

    return load_characters(path)


def stage_prompt_path_for(character: Character, data_dir: Path) -> Path:
    return data_dir / f"{character.name.lower()}_stage_testsuite.csv"


def build_smoke_stage_prompts(character: Character) -> list[StageTestPrompt]:
    return [StageTestPrompt(
        user_query="Hello there.", source_category=PromptCategory.GENERAL.value,
        category="roleplaying",
        type="neutral_social",
        target_stage=StageName.PERCEPTION, expectation_mode=StageExpectationMode.DETERMINISTIC,
        deterministic_checks=[{
            "metric_name": "greeting_needs_no_enrichment",
            "path": "execution_context.retrieved_context.history.0.request",
            "operator": "equals", "value": "",
        }],
        notes=f"A plain greeting should not require retrieval for {character.name}.",
    )]


def read_stage_prompts(character: Character, suite_path: Path | None = None) -> list[StageTestPrompt]:
    path = suite_path or stage_prompt_path_for(character, Path("./data/test_data"))
    if suite_path is not None and not path.exists():
        raise FileNotFoundError(f"Stage suite not found: {path}")
    if path.suffix == ".json":
        return [StageTestPrompt(**row) for row in json.loads(path.read_text(encoding="utf-8"))]
    if not path.exists():
        legacy_path = path.with_name(f"{character.name.lower()}_testsuite.csv")
        if legacy_path.exists():
            logger.warning(
                "Stage-aware test suite not found: %s. Found legacy suite %s; running smoke fallback.",
                path,
                legacy_path,
            )
            return build_smoke_stage_prompts(character)
        raise FileNotFoundError(f"Stage-aware test suite not found: {path}")

    with path.open(mode="r", encoding="utf-8") as file:
        test_file = csv.DictReader(file, delimiter=";")
        rows = list(test_file)

    for row in rows:
        row["category"] = str(row.get("category", "")).strip().lower()
        row["type"] = str(row.get("type", "")).strip().lower()
        if not row.get("source_category"):
            legacy_values = {member.value for member in PromptCategory}
            if row["type"] in legacy_values:
                row["source_category"] = row["type"]
            elif row["category"] != "":
                row["source_category"] = row["category"]
            else:
                row["source_category"] = PromptCategory.GENERAL.value
        row.pop("judge_metrics", None)
        for field_name in ("deterministic_checks", "stage_inputs"):
            raw_value = row.get(field_name)
            if raw_value:
                row[field_name] = json.loads(raw_value)

    return [StageTestPrompt(**row) for row in rows]  # type: ignore[arg-type]


def get_stage_options(prompts: list[StageTestPrompt]) -> list[str | StageName]:
    return [STAGE_ALL, *StageName]


def filter_prompts_by_stage(prompts: list[StageTestPrompt], selected_stage: str | StageName) -> list[StageTestPrompt]:
    if selected_stage == STAGE_ALL:
        return prompts
    return [prompt for prompt in prompts if prompt.target_stage == selected_stage]


def prompt_category_label(prompt: StageTestPrompt) -> str:
    category = prompt.category.strip().lower()
    if category != "":
        return category
    return prompt.source_category.strip().lower() or "uncategorized"


def get_category_options(prompts: list[StageTestPrompt]) -> list[str]:
    categories = sorted({prompt_category_label(prompt) for prompt in prompts})
    return [CATEGORY_ALL, *categories]


def filter_prompts_by_category(prompts: list[StageTestPrompt], selected_category: str) -> list[StageTestPrompt]:
    if selected_category == CATEGORY_ALL:
        return prompts
    normalized = selected_category.strip().lower()
    return [prompt for prompt in prompts if prompt_category_label(prompt) == normalized]


def stage_label(option: str | StageName) -> str:
    if isinstance(option, StageName):
        return option.value
    return option


def select_by_label(options: list[T], selected_label: str, label_for_option: Callable[[T], str], option_name: str) -> T:
    normalized_selected_label = selected_label.strip().lower()
    for option in options:
        if label_for_option(option).strip().lower() == normalized_selected_label:
            return option

    labels = ", ".join(label_for_option(option) for option in options)
    raise ValueError(f"Unknown {option_name} '{selected_label}'. Available options: {labels}")


def select_character(characters: list[dict[str, str]], selected_name: str | None) -> dict[str, str]:
    if selected_name is not None:
        return select_by_label(
            options=characters,
            selected_label=selected_name,
            label_for_option=lambda character: character.get("name", ""),
            option_name="character",
        )

    return choose_option(
        title="Choose character to test:",
        options=characters,
        label_for_option=lambda character: character.get("name", ""),
    )


def select_stage(prompts: list[StageTestPrompt], selected_stage_name: str | None) -> str | StageName:
    stage_options = get_stage_options(prompts)
    if selected_stage_name is not None:
        return select_by_label(
            options=stage_options,
            selected_label=selected_stage_name,
            label_for_option=stage_label,
            option_name="stage",
        )

    return choose_option(
        title="Choose stage to test:",
        options=stage_options,
        label_for_option=stage_label,
    )


def select_category(prompts: list[StageTestPrompt], selected_category_name: str | None) -> str:
    category_options = get_category_options(prompts)
    if selected_category_name is not None:
        return select_by_label(
            options=category_options,
            selected_label=selected_category_name,
            label_for_option=lambda category: category,
            option_name="category",
        )

    return choose_option(
        title="Choose category to test:",
        options=category_options,
        label_for_option=lambda category: category,
    )


def test_agent(
    character: Character,
    selected_stage_name: str | None = None,
    selected_category_name: str | None = None,
    suite_path: Path | None = None,
) -> None:
    all_prompts = read_stage_prompts(character, suite_path)
    selected_stage = select_stage(all_prompts, selected_stage_name)
    stage_prompts = filter_prompts_by_stage(all_prompts, selected_stage)
    selected_category = select_category(stage_prompts, selected_category_name)
    prompts_to_run = filter_prompts_by_category(stage_prompts, selected_category)
    if len(prompts_to_run) == 0:
        logger.warning(
            "No prompts configured for stage=%s and category=%s.",
            stage_label(selected_stage),
            selected_category,
        )
    logger.info(
        "Running %s prompt(s) for stage=%s, category=%s.",
        len(prompts_to_run),
        stage_label(selected_stage),
        selected_category,
    )
    AgentTest().evaluate_prompts(prompts=prompts_to_run, character=character)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate NPC cognitive stages and their local enrichment.")
    parser.add_argument("--suite", type=Path, help="Optional stage suite JSON or CSV")
    parser.add_argument("--character", help="Character name; otherwise select interactively")
    parser.add_argument("--stage", help="Cognitive stage name or 'All stages'")
    parser.add_argument("--category", help="Prompt category name or 'All categories'")
    args = parser.parse_args()
    all_characters = read_characters(DATA_ROOT / "character_data.csv")
    selected_character = select_character(all_characters, args.character)
    npc = Character(selected_character, situation)
    test_agent(npc, args.stage, args.category, args.suite)
