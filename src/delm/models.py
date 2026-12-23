"""
DELM Shared Models
=================
Shared data models to avoid circular imports.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

# bool is a subclass of int, so numeric types must exclude it explicitly
_ALLOWED_VALUE_TYPES = {
    "string": (str,),
    "number": (int, float),
    "integer": (int,),
    "boolean": (bool,),
    "date": (str,),
}


@dataclass
class ExtractionVariable:
    """Represents a variable to be extracted from text.

    Args:
        name: The name of the variable.
        description: The description of the variable.
        data_type: The data type of the variable.
            "string": Text values (default)
            "number": Floating-point numbers
            "integer": Whole numbers
            "boolean": True/False values
            "[string]", "[number]", etc.: Lists of the specified type
        required: Whether the variable is required to return a full schema result.
            True: Will only return the schema container result if the variable is present.
            False: Will return the schema containing this variable even if the variable is missing.
        allowed_values: The allowed values for the variable.
            Non-empty list matching ``data_type`` (e.g., ["oil", "gas"] for
            "string", [1, 2, 3] for "integer"). For list types, each entry is an
            allowed list element. Enforced as an enum in the response schema.
        validate_in_text: Whether to require the exact value of the variable appears in text.
        independent: Whether to extract the variable in its own LLM request, so the
            model's answers for other variables cannot influence it (and vice versa).
            Not supported for variables of a nested schema.
    """

    name: str
    description: str
    data_type: str
    required: bool = False
    allowed_values: Optional[List[Any]] = None
    validate_in_text: bool = False
    independent: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.independent, bool):
            raise ValueError(
                f"independent must be a boolean. variable: {self.name}, "
                f"independent: {self.independent!r}"
            )

        if self.allowed_values is None:
            return
        if not isinstance(self.allowed_values, list) or not self.allowed_values:
            raise ValueError(
                f"allowed_values for variable '{self.name}' must be a non-empty list, "
                f"got {self.allowed_values!r}"
            )
        base_type = self.data_type[1:-1] if self.is_list() else self.data_type
        # Unknown data types are extracted as strings
        expected = _ALLOWED_VALUE_TYPES.get(base_type, (str,))
        mismatched = [
            x
            for x in self.allowed_values
            if not isinstance(x, expected)
            or (isinstance(x, bool) and bool not in expected)
        ]
        if mismatched:
            raise ValueError(
                f"allowed_values for variable '{self.name}' do not match data_type "
                f"'{self.data_type}': {mismatched!r}"
            )

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExtractionVariable":
        """Create ExtractionVariable from dictionary."""
        # Handle case where data_type is a list (e.g., [string]) - convert to string format
        data_type = data["data_type"]
        if isinstance(data_type, list):
            data_type = f"[{data_type[0]}]"  # Convert [string] to "[string]"

        return cls(
            name=data["name"],
            description=data["description"],
            data_type=data_type,
            required=data.get("required", False),
            allowed_values=data.get("allowed_values"),
            validate_in_text=data.get("validate_in_text", False),
            independent=data.get("independent", False),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert the ExtractionVariable to a dictionary."""
        return {
            "name": self.name,
            "description": self.description,
            "data_type": self.data_type,
            "required": self.required,
            "allowed_values": self.allowed_values,
            "validate_in_text": self.validate_in_text,
            "independent": self.independent,
        }

    def is_list(self) -> bool:
        """Return True if the ExtractionVariable describes a list.

        Returns:
            True if the ExtractionVariable describes a list, False otherwise.
        """
        return self.data_type.startswith("[") and self.data_type.endswith("]")
