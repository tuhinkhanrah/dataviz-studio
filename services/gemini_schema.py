from typing import Any

from pydantic import BaseModel


def response_schema(model: type[BaseModel]) -> dict[str, Any]:
    schema = model.model_json_schema()

    def simplify(node: dict[str, Any]) -> None:
        for key in (
            "title", "default", "minLength", "maxLength", "minimum", "maximum",
            "minItems", "maxItems", "format", "pattern", "additionalProperties",
        ):
            node.pop(key, None)
        for key in ("properties", "$defs"):
            for child in node.get(key, {}).values():
                simplify(child)
        if "items" in node:
            simplify(node["items"])
        for child in node.get("anyOf", []):
            simplify(child)

    simplify(schema)
    return schema
