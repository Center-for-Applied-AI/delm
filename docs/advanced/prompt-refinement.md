# Recipe: Automatic Prompt Refinement for Stability

If the same text gets different labels on different runs, the prompt usually leaves a decision open. This recipe closes those gaps automatically:

1. Measure how consistently the current prompt labels a sample with [`measure_stability()`](../reference/stability.md).
2. Stop if every field meets the threshold.
3. Otherwise, show a second LLM the texts that were labeled inconsistently, with the values each run produced, and ask it to write annotation guidelines that settle them.
4. Put the guidelines in the prompt template and go back to step 1.

!!! warning "Stable is not the same as correct"
    A prompt can be consistently wrong. "Always leave the field empty" is perfectly stable. Read the final guidelines, and check accuracy against hand labels with [`estimate_performance()`](../reference/performance-evaluation.md) before using the prompt.

!!! note "Cost"
    Each round makes `NUM_RUNS` calls per chunk plus one call to the investigator, and the semantic cache does not reduce the cost of the repeats. Start with a small sample.

## The Script

The script is complete and runs as written with `OPENAI_API_KEY` set. Replace `SCHEMA` and `reviews` with your own schema and data. The investigator is itself a DELM extraction with one string field, so no separate client code is needed.

```python
import json

import pandas as pd

from delm import DELM, ExtractionVariable, Schema
from delm.utils.stability import measure_stability

MODEL = "gpt-4o-mini"
INVESTIGATOR_MODEL = "gpt-4o"
TEMPERATURE = 0.0
NUM_RUNS = 5
THRESHOLD = 0.95
MAX_ROUNDS = 5
MAX_CASES_SHOWN = 20

SCHEMA = Schema.simple(
    ExtractionVariable(
        name="sentiment",
        description="Sentiment of the review",
        data_type="string",
        allowed_values=["positive", "negative", "neutral"],
    ),
    ExtractionVariable(
        name="complaints",
        description="Things the reviewer complains about",
        data_type="[string]",
    ),
)

reviews = pd.DataFrame(
    {
        "text": [
            "Great battery, but the screen scratched on day one.",
            "It works. Nothing more to say.",
            "Shipping took three weeks. The product itself is fine.",
            "I wanted to love it, and on some days I almost do.",
        ]
    }
)


def main():
    guidelines = ""
    for round_number in range(MAX_ROUNDS):
        report = measure_stability(
            build_labeler(guidelines), reviews, num_runs=NUM_RUNS
        )
        worst = min(field["agreement"] for field in report.fields.values())
        print(f"Round {round_number}: lowest field agreement {worst:.3f}")
        for name, scores in report.fields.items():
            print(f"  {name}: {scores['agreement']:.3f}")

        if worst >= THRESHOLD:
            print(f"Final guidelines:\n{guidelines or '(none needed)'}")
            return
        if round_number < MAX_ROUNDS - 1:
            guidelines = revise_guidelines(guidelines, report)

    raise RuntimeError(
        f"Agreement stayed below {THRESHOLD} after {MAX_ROUNDS} rounds. "
        f"Last guidelines tried:\n{guidelines}"
    )


def build_labeler(guidelines):
    # The template is filled with str.format, so braces written by the
    # investigator must be escaped.
    escaped = guidelines.replace("{", "{{").replace("}", "}}")
    template = (
        "Extract the following information from the text:\n\n{variables}\n\n"
        + (f"Guidelines:\n{escaped}\n\n" if guidelines else "")
        + "Text to analyze:\n{text}"
    )
    return DELM(
        SCHEMA,
        model=MODEL,
        temperature=TEMPERATURE,
        prompt_template=template,
        max_workers=8,
    )


def revise_guidelines(guidelines, report):
    investigator = DELM(
        Schema.simple(
            ExtractionVariable(
                name="guidelines",
                description="The complete revised annotation guidelines",
                data_type="string",
                required=True,
            )
        ),
        model=INVESTIGATOR_MODEL,
        system_prompt="You improve annotation guidelines for an LLM labeler.",
        prompt_template=(
            "An LLM labeled the same texts several times and disagreed with itself. "
            "For each case below, work out which ambiguity caused the disagreement. "
            "Then write guidelines that resolve those ambiguities with general "
            "rules. Keep the current rules that still apply. Do not quote the "
            "texts, and do not get agreement by telling the labeler to leave "
            "fields empty.\n\n{variables}\n\n{text}"
        ),
    )
    result = investigator.extract(pd.DataFrame({"text": [describe(guidelines, report)]}))
    if result["delm_errors"].notna().any():
        raise RuntimeError(f"Investigator failed: {result['delm_errors'].iloc[0]}")
    revised = json.loads(result["delm_extracted_data_json"].iloc[0])
    if not revised:
        raise RuntimeError("Investigator returned no guidelines")
    return revised["guidelines"]


def describe(guidelines, report):
    variables = SCHEMA.schema.get_variables_text()
    lines = [
        f"Fields being labeled:\n{variables}",
        f"Current guidelines:\n{guidelines or '(none)'}",
        "Inconsistent cases:",
    ]
    for _, case in report.unstable_cases().head(MAX_CASES_SHOWN).iterrows():
        lines.append(
            f"Text: {case['delm_text_chunk']}\n"
            f"Field: {case['field']}\n"
            f"Values across runs: {json.dumps(case['values'])}"
        )
    return "\n\n".join(lines)


if __name__ == "__main__":
    main()
```

## Adapting the Recipe

- **Hold out data.** The guidelines are tuned to the sample they were written from. After the loop finishes, run `measure_stability()` once on records the investigator never saw.
- **Choose the threshold per field.** Free-text lists such as `complaints` rarely reach the agreement of a categorical field, because any change in wording counts as a disagreement. Constrain them with `allowed_values`, or leave them out of the stopping rule.
- **Edit the schema too.** If one field stays unstable, its `description` or `allowed_values` may be the real problem. No guideline can fix two categories that overlap.
- **Use more runs for a tighter estimate.** With few runs and few records, a change between rounds can be noise.
