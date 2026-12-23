"""Build the LLM requests for a text chunk.

Variables marked ``independent`` are sent in separate requests. Extraction,
cost estimation and prompt preview all build requests here so they agree on
what is sent.
"""

import json
from typing import Any, Dict, List, Optional, Tuple, Type

from pydantic import BaseModel

from delm.schemas.schemas import ExtractionSchema, MultipleSchema, NestedSchema
from delm.utils.few_shot import FewShotExampleSelector


def build_requests(
    schema: ExtractionSchema,
    text: str,
    prompt_template: str,
    few_shot_selector: Optional[FewShotExampleSelector],
) -> List[Tuple[str, Type[BaseModel]]]:
    """Return the ``(user_prompt, response_model)`` pairs for one text chunk.

    Args:
        schema: The full extraction schema.
        text: The text chunk.
        prompt_template: Template for the user prompt.
        few_shot_selector: Selector for few-shot examples, if configured.

    Returns:
        One pair per request, in the order ``schema.merge_responses`` expects.
    """
    request_schemas = schema.request_schemas
    # Selected once so every request of a chunk shows the same examples.
    examples = (
        None if few_shot_selector is None else few_shot_selector.select_examples()
    )

    requests = []
    for request_schema in request_schemas:
        prompt = request_schema.create_prompt(text, prompt_template)
        if few_shot_selector is not None:
            request_examples = examples
            if len(request_schemas) > 1:
                request_examples = [
                    {**e, "output": _project_output(e["output"], request_schema)}
                    for e in examples
                ]
            prompt = few_shot_selector.prepend_to_prompt(prompt, request_examples)
        requests.append((prompt, request_schema.create_pydantic_schema()))
    return requests


def validate_independent_inputs(
    schema: ExtractionSchema,
    prompt_template: str,
    few_shot_examples: Optional[List[Dict[str, Any]]],
) -> None:
    """Check that the prompt inputs can be split across independent requests.

    Args:
        schema: The full extraction schema.
        prompt_template: Template for the user prompt.
        few_shot_examples: Pool of few-shot examples, if configured.

    Raises:
        ValueError: If the template or an example cannot be split by variable.
    """
    if len(schema.request_schemas) == 1:
        return
    # Without it, requests share a prompt and therefore a semantic cache key.
    if "{variables}" not in prompt_template:
        raise ValueError(
            "prompt_template must contain '{variables}' when the schema has "
            f"independent variables. prompt_template: {prompt_template!r}"
        )
    for i, example in enumerate(few_shot_examples or []):
        output = _parse_output(example["output"])
        _check_names(output, _field_names(schema), f"few_shot_examples[{i}]['output']")
        if isinstance(schema, MultipleSchema):
            for name, value in output.items():
                sub_schema = schema.schemas[name]
                # A nested sub-schema is never split, so its value is kept whole.
                if any(v.independent for v in sub_schema.variables):
                    _check_names(
                        value,
                        _field_names(sub_schema),
                        f"few_shot_examples[{i}]['output']['{name}']",
                    )


def _field_names(schema: ExtractionSchema) -> List[str]:
    if isinstance(schema, MultipleSchema):
        return list(schema.schemas)
    return [v.name for v in schema.variables]


def _parse_output(output: Any) -> Any:
    return json.loads(output) if isinstance(output, str) else output


def _check_names(value: Any, names: List[str], location: str) -> None:
    if not isinstance(value, dict) or not set(value) <= set(names):
        raise ValueError(
            f"{location} must be a dict with keys from {names} so it can be split "
            f"across independent requests. got: {value!r}"
        )


def _project_output(output: Any, request_schema: ExtractionSchema) -> Dict[str, Any]:
    """Drop fields the request does not ask for, so examples cannot leak them."""
    output = _parse_output(output)
    if not isinstance(request_schema, MultipleSchema):
        return {k: v for k, v in output.items() if k in _field_names(request_schema)}

    projected = {}
    for name, sub_schema in request_schema.schemas.items():
        if name not in output:
            continue
        value = output[name]
        if not isinstance(sub_schema, NestedSchema):
            names = _field_names(sub_schema)
            value = {k: v for k, v in value.items() if k in names}
        projected[name] = value
    return projected
