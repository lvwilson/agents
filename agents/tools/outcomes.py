"""String-compatible tool outcomes, kept separate from model-visible output."""

import re


class ToolOutput(str):
    """A normal string with an explicit execution outcome."""

    def __new__(cls, text, success=True):
        obj = super().__new__(cls, text)
        obj.success = success
        return obj


def succeeded(result):
    """Prefer explicit outcomes; recognise legacy tools' error envelopes.

    This is deliberately not a search for arbitrary error words in output.
    Tools returning arbitrary content should supply an explicit outcome.
    """
    if isinstance(result, tuple):
        result = result[0] if result else None
    if hasattr(result, "success"):
        return result.success
    if not isinstance(result, str):
        return True
    return not re.search(
        r"^(?:Error\b|An error occurred\b|\[BLOCKED\b|"
        r"Image (?:loading error|generation (?:error|request failed))|"
        r"\[(?:Screenshot load|Image decode|Image resize) failed:|"
        r"\[Unsupported image type:)",
        result, re.IGNORECASE,
    )
