"""Generate the docs site's operations reference from the operation and adapter configs.

Usage (from backend/):
    .\\.venv\\Scripts\\python.exe scripts\\generate_operations_reference.py [--check]

Reads site/templates/operations-reference.md, a hand-written page with directives in
HTML comments, and writes site/src/content/docs/user-guide/operations-reference.md:

    <!-- operations-table -->      a table of every operation, its category and initiators
    <!-- fields: KEY -->           the form fields of a host operation (KEY = its name) or of
                                   an adapter form (KEY = adapter.form, e.g. stylegan2.generate)
    <!-- covers: KEY[, KEY] -->    marks operations or adapter forms documented by hand

Operations are read the way the app lists them: the host operation registry plus the
engine's generative operations, with each adapter's own forms. Every one of them has to be
placed by a directive, so a new operation can't go undocumented, and anything the renderer
doesn't recognize (a field key, type or condition) stops the generation with an error.
--check compares instead of writing and exits with status 1 if the page is out of date.
Needs no GPU.
"""

import argparse
import asyncio
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

BACKEND = Path(__file__).resolve().parent.parent
REPO = BACKEND.parent
sys.path.insert(0, str(BACKEND))

TEMPLATE = REPO / "site" / "templates" / "operations-reference.md"
OUTPUT = REPO / "site" / "src" / "content" / "docs" / "user-guide" / "operations-reference.md"

DIRECTIVE = re.compile(r"^<!--\s*(operations-table|fields|covers)\s*(?::\s*(.*?))?\s*-->\s*$")
HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*$")

TYPE_NAMES = {
    "integer": "integer",
    "float": "number",
    "boolean": "on/off",
    "select": "choice",
    "text": "text",
    "textarea": "text",
    "string": "text",
    "node": "node",
    "node-list": "nodes",
    "directory": "folder",
}
# Keys the renderer understands; the last three only affect form controls, not the docs
FIELD_KEYS = {
    "name", "label", "description", "type", "defaultValue", "required", "filter", "minItems",
    "min", "max", "options", "show_if", "disable_if", "conditionalProps", "conditionalDefaults",
    "readonly", "placeholder", "step", "allowSequence", "randomizable", "itemStrength",
}
ITEM_STRENGTH_KEYS = {"label", "description", "defaultValue", "step"}
# placeholder and step only affect form controls, not the docs
CONDITIONAL_PROP_KEYS = {"show_if", "description", "label", "placeholder", "step"}
# Conditions on model properties rather than on other fields
CONTEXT_PHRASES = {
    ("diffusion_objective", "rf_denoiser"): "the model is distilled",
    ("sampler_category", "k_diffusion"): "the model is a K-diffusion model",
    ("sampler_category", "rectified_flow"): "the model is a rectified-flow model",
}


class ReferenceError(Exception):
    """The configs contain something the renderer doesn't know how to document."""


# --- Loading ---


def load_sources() -> tuple[dict[str, dict], dict[str, list[dict]]]:
    """Operations by name, and form configs by key (operation name or adapter.form)."""
    import operations  # noqa: F401  (registers the host operations)
    import operations.evolution  # noqa: F401
    import operations.grating  # noqa: F401
    from engine.engine import ADAPTER_REGISTRY, Engine
    from operations import operation_registry

    ops: dict[str, dict] = {}
    forms: dict[str, list[dict]] = {}
    for op in operation_registry.get_all():
        data = op.to_dict()
        ops[data["name"]] = data
        forms[data["name"]] = data["form_config"] or []

    # The engine's own list, built from the adapter classes alone, as the app gets it
    engine_view = SimpleNamespace(adapter_registry=dict(ADAPTER_REGISTRY))
    for data in asyncio.run(Engine.get_supported_operations(engine_view)):
        if data["name"] in ops:
            raise ReferenceError(f"Operation {data['name']} is both a host and an engine operation")
        ops[data["name"]] = data
    for adapter_name, adapter_class in ADAPTER_REGISTRY.items():
        for form_name, fields in adapter_class().get_form_config().items():
            forms[f"{adapter_name}.{form_name}"] = fields
    return ops, forms


# --- Conditions ---


def describe_value(field: dict, value: Any) -> str:
    if field.get("type") == "boolean" or isinstance(value, bool):
        return "on" if value else "off"
    for option in field.get("options") or []:
        if option.get("value") == value:
            return option["label"]
    if field.get("type") == "select":
        raise ReferenceError(f"{field['name']} has no option {value!r}")
    if isinstance(value, str):
        return f"`{value}`"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def phrase(key: str, values: list[Any], form: dict[str, dict]) -> str:
    """One condition on one key, e.g. 'K-Sampler is DPM++ 2M or Heun'."""
    if len(values) == 1 and (key, values[0]) in CONTEXT_PHRASES:
        return CONTEXT_PHRASES[(key, values[0])]
    field = form.get(key)
    if field is None:
        raise ReferenceError(f"Condition on {key}={values!r} is neither a field nor in CONTEXT_PHRASES")
    label = field["label"]
    if values == ["exists"]:
        return f"{label} is attached"
    if values == ["absent"]:
        return f"{label} isn't attached"
    described = [describe_value(field, v) for v in values]
    listed = described[0] if len(described) == 1 else ", ".join(described[:-1]) + " or " + described[-1]
    return f"{label} is {listed}"


def clause(condition: Any, form: dict[str, dict]) -> str:
    """A condition object (all of a dict, or any of a list of dicts) as a phrase."""
    if isinstance(condition, dict):
        return " and ".join(phrase(k, [v], form) for k, v in condition.items())
    if not isinstance(condition, list) or not all(isinstance(c, dict) for c in condition):
        raise ReferenceError(f"Unsupported condition {condition!r}")
    if len(condition) == 1:
        return clause(condition[0], form)

    # Factor out what every alternative shares, then merge alternatives that differ in one key
    common = set.intersection(*(set(c.items()) for c in condition))
    common_items = [(k, v) for k, v in condition[0].items() if (k, v) in common]
    rest = [{k: v for k, v in c.items() if (k, v) not in common} for c in condition]
    groups: dict[tuple, dict] = {}
    for alt in rest:
        keys = tuple(alt)
        same_keys = [r for r in rest if tuple(r) == keys]
        vary = max(keys, key=lambda k: len({r[k] for r in same_keys})) if keys else None
        fixed = tuple((k, alt[k]) for k in keys if k != vary)
        group = groups.setdefault(fixed + (("__vary", vary),), {"alt": alt, "vary": vary, "values": []})
        if vary is not None and alt[vary] not in group["values"]:
            group["values"].append(alt[vary])
    alternatives = []
    for group in groups.values():
        # In the config's own key order
        parts = [
            phrase(k, group["values"] if k == group["vary"] else [v], form) for k, v in group["alt"].items()
        ]
        alternatives.append(" and ".join(parts))

    shared = " and ".join(phrase(k, [v], form) for k, v in common_items)
    if len(alternatives) == 1:
        return " and ".join(p for p in (shared, alternatives[0]) if p)
    either = "either " + ", or ".join(alternatives)
    return f"{shared}, and {either}" if shared else either


# --- Fields ---


def render_field(field: dict, form: dict[str, dict]) -> str:
    unknown = set(field) - FIELD_KEYS
    if unknown:
        raise ReferenceError(f"Field {field.get('name')} has keys the docs don't render: {sorted(unknown)}")
    if not field.get("label"):
        raise ReferenceError(f"Field {field.get('name')} has no label")
    type_name = TYPE_NAMES.get(field.get("type", ""))
    if type_name is None:
        raise ReferenceError(f"Field {field['name']} has unknown type {field.get('type')!r}")

    meta = [f"**{field['label']}**"]
    accepts = (field.get("filter") or {}).get("type")
    if accepts:
        accepted = accepts if isinstance(accepts, str) else ", ".join(accepts)
        meta.append(f"{type_name} ({accepted})")
    else:
        meta.append(type_name)
    if "defaultValue" in field:
        default = describe_value(field, field["defaultValue"])
        for alt in field.get("conditionalDefaults") or []:
            default += f"; {describe_value(field, alt['value'])} when {clause(alt['show_if'], form)}"
        meta.append(f"default {default}")
    if "min" in field or "max" in field:
        meta.append(f"range {field.get('min', '')}–{field.get('max', '')}")
    if field.get("required"):
        meta.append("required")
    if field.get("readonly"):
        meta.append("read-only")

    lines = [" · ".join(meta)]
    availability = []
    if field.get("show_if"):
        availability.append(f"Shown only when {clause(field['show_if'], form)}.")
    if field.get("disable_if"):
        availability.append(f"Greyed out when {clause(field['disable_if'], form)}.")
    if availability:
        lines.append("*" + " ".join(availability) + "*")
    if field.get("description"):
        lines.append(field["description"])
    block = ["  \n".join(lines[:2]) if availability else lines[0], *lines[(2 if availability else 1):]]

    item_strength = field.get("itemStrength")
    if item_strength:
        unknown = set(item_strength) - ITEM_STRENGTH_KEYS
        if unknown:
            raise ReferenceError(f"itemStrength of {field['name']} has keys the docs don't render: {sorted(unknown)}")
        if not item_strength.get("label"):
            raise ReferenceError(f"itemStrength of {field['name']} has no label")
        text = f"Each node has its own **{item_strength['label']}**"
        if "defaultValue" in item_strength:
            text += f", default `{item_strength['defaultValue']}`"
        text += "."
        if item_strength.get("description"):
            text += f" {item_strength['description']}"
        block.append(text)

    bullets = []
    for prop in field.get("conditionalProps") or []:
        unknown = set(prop) - CONDITIONAL_PROP_KEYS
        if unknown:
            raise ReferenceError(f"conditionalProps of {field['name']} has keys the docs don't render: {sorted(unknown)}")
        text = []
        if prop.get("label"):
            text.append(f"Labeled “{prop['label']}”.")
        if prop.get("description"):
            text.append(prop["description"])
        if text:
            bullets.append(f"- *When {clause(prop['show_if'], form)}:* {' '.join(text)}")
    if bullets:
        block.append("\n".join(bullets))
    options = field.get("options") or []
    if any(o.get("description") for o in options):
        listed = []
        for option in options:
            marker = " (default)" if option.get("value") == field.get("defaultValue") else ""
            description = f": {option['description']}" if option.get("description") else ""
            listed.append(f"- **{option['label']}**{marker}{description}")
        block.append("Options:\n\n" + "\n".join(listed))
    elif options:
        block.append("Options: " + ", ".join(o["label"] for o in options) + ".")
    return "\n\n".join(block)


def render_fields(fields: list[dict]) -> str:
    form = {f["name"]: f for f in fields}
    return "\n\n".join(render_field(f, form) for f in fields)


# --- Template ---


def slug(heading: str) -> str:
    """The anchor GitHub and Starlight give a plain-text heading (github-slugger's rules)."""
    return re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")


def op_name_of(key: str) -> str:
    return key.split(".", 1)[1] if "." in key else key


def render(template: str, ops: dict[str, dict], forms: dict[str, list[dict]]) -> str:
    if not template.startswith("---\n"):
        raise ReferenceError("The template has no frontmatter")
    end = template.index("\n---\n", 4) + 5
    frontmatter, body = template[:end], template[end:]
    # Notes to the template's editors aren't part of the page
    body = re.sub(r"<!-- template:.*?-->\n*", "", body, flags=re.DOTALL)

    covered_keys: set[str] = set()
    covered_ops: list[str] = []
    anchors: dict[str, str] = {}
    headings: list[str] = []
    out: list[str] = []
    table_at: int | None = None

    for line in body.split("\n"):
        heading = HEADING.match(line)
        if heading:
            headings.append(heading.group(2))
        directive = DIRECTIVE.match(line)
        if not directive:
            out.append(line)
            continue
        kind, arg = directive.group(1), directive.group(2) or ""
        if kind == "operations-table":
            table_at = len(out)
            out.append("")
            continue
        keys = [k.strip() for k in arg.split(",") if k.strip()]
        if not keys:
            raise ReferenceError(f"Directive '{line}' names nothing")
        for key in keys:
            if key not in forms and key not in ops:
                raise ReferenceError(f"Directive '{line}': no operation or adapter form '{key}'")
            covered_keys.add(key)
            name = op_name_of(key)
            if name in ops and name not in covered_ops:
                covered_ops.append(name)
                own = [h for h in headings if h == name]
                if not headings:
                    raise ReferenceError(f"'{key}' is placed before any heading")
                anchors[name] = slug(own[-1] if own else headings[-1])
        if kind == "fields":
            if len(keys) != 1:
                raise ReferenceError(f"'{line}': a fields directive takes one key")
            out.append(render_fields(forms.get(keys[0]) or ops[keys[0]]["form_config"] or []))

    missing_ops = sorted(set(ops) - set(covered_ops))
    missing_forms = sorted(k for k in forms if k not in covered_keys and k not in ops)
    if missing_ops or missing_forms:
        raise ReferenceError(
            "The template doesn't place these; add a fields or covers directive for each: "
            + ", ".join(missing_ops + missing_forms)
        )

    if table_at is not None:
        rows = ["| Operation | Category | Runs on |", "|---|---|---|"]
        for name in covered_ops:
            op = ops[name]
            runs_on = ", ".join(sorted(op.get("initiator_types") or []))
            rows.append(f"| [{name}](#{anchors[name]}) | {op['category']} | {runs_on} |")
        out[table_at] = "\n".join(rows)

    notice = (
        "<!-- Generated by backend/scripts/generate_operations_reference.py from "
        "site/templates/operations-reference.md and the operation configs. Edit those, not this file. -->\n"
    )
    return frontmatter + "\n" + notice + "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="exit with status 1 if the page is out of date")
    args = parser.parse_args()

    ops, forms = load_sources()
    page = render(TEMPLATE.read_text(encoding="utf8"), ops, forms)
    if args.check:
        current = OUTPUT.read_text(encoding="utf8") if OUTPUT.exists() else ""
        if current != page:
            print(f"{OUTPUT} is out of date; run scripts/generate_operations_reference.py")
            sys.exit(1)
        print("Operations reference is up to date")
        return
    OUTPUT.write_text(page, encoding="utf8", newline="\n")
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
