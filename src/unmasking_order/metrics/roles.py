import re
from typing import Literal

Role = Literal[
    "connective",
    "operator",
    "number",
    "template",
    "content",
    "control_flow",
    "delimiter",
    "string",
]


CONNECTIVES = {
    "therefore",
    "so",
    "thus",
    "hence",
    "because",
    "since",
    "if",
    "then",
    "which means",
    "implies",
}

OPERATORS = {
    "=",
    "+",
    "-",
    "*",
    "/",
    "%",
    "**",
    "//",
    "<",
    ">",
    "<=",
    ">=",
    "==",
    "!=",
    "<<",
    ">>",
}

TEMPLATES = {
    "let",
    "we",
    "have",
    "get",
    "the",
    "is",
    "are",
    "a",
    "an",
    "to",
    "of",
    "in",
    "for",
    "with",
    "that",
    "this",
    "and",
    "or",
    "by",
    "as",
}

CONTROL_FLOW = {"if", "elif", "else", "for", "while", "return", "def", "class", "try", "except"}
DELIMITERS = {"(", ")", "[", "]", "{", "}", ":", ",", ".", ";", "\n"}


def classify_token_role(token_text: str, context_before: str = "", context_after: str = "", code_mode: bool = False) -> str:
    """Coarse rule-based role annotation used as a lightweight LogicDiff proxy."""
    stripped = token_text.strip()
    token_lower = stripped.lower()

    if code_mode and token_lower in CONTROL_FLOW:
        return "control_flow"

    if code_mode and stripped in DELIMITERS:
        return "delimiter"

    if len(stripped) >= 2 and ((stripped[0] == stripped[-1] == '"') or (stripped[0] == stripped[-1] == "'")):
        return "string"

    if token_lower in CONNECTIVES:
        return "connective"

    if stripped in OPERATORS or re.fullmatch(r"[=+\-*/%<>!&|^~]+", stripped or ""):
        return "operator"

    if re.fullmatch(r"\d[\d,]*(\.\d+)?", stripped or ""):
        return "number"

    if token_lower in TEMPLATES:
        return "template"

    return "content"


def role_priority(role: str) -> int:
    """Default low-to-high unmasking priority for role-based oracle ordering."""
    priorities = {
        "template": 0,
        "delimiter": 0,
        "content": 1,
        "string": 1,
        "number": 2,
        "operator": 3,
        "connective": 4,
        "control_flow": 4,
    }
    return priorities.get(role, 1)
