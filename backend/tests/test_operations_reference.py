import sys
import unittest
from pathlib import Path

backend_dir = Path(__file__).resolve().parent.parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))
sys.path.insert(0, str(backend_dir / "scripts"))

from generate_operations_reference import (
    OUTPUT,
    TEMPLATE,
    ReferenceError,
    clause,
    load_sources,
    render,
    render_field,
)


class TestCommittedReference(unittest.TestCase):
    def test_page_matches_configs_and_template(self):
        ops, forms = load_sources()
        expected = render(TEMPLATE.read_text(encoding="utf8"), ops, forms)
        self.assertTrue(
            OUTPUT.read_text(encoding="utf8") == expected,
            f"{OUTPUT.name} is out of date with the operation configs or its template. "
            "Run backend/scripts/generate_operations_reference.py and commit the result.",
        )


FORM = {
    "init_latent": {"name": "init_latent", "label": "Initial Latent", "type": "node"},
    "sampler": {
        "name": "sampler",
        "label": "Sampler",
        "type": "select",
        "options": [{"label": "A", "value": "a"}, {"label": "B", "value": "b"}, {"label": "C", "value": "c"}],
    },
    "loud": {"name": "loud", "label": "Loud", "type": "boolean"},
}


class TestConditions(unittest.TestCase):
    def test_attachment_and_option_phrases(self):
        self.assertEqual(clause({"init_latent": "exists"}, FORM), "Initial Latent is attached")
        self.assertEqual(clause({"init_latent": "absent", "loud": False}, FORM), "Initial Latent isn't attached and Loud is off")
        self.assertEqual(clause({"sampler": "b"}, FORM), "Sampler is B")

    def test_alternatives_share_common_terms_and_merge_values(self):
        condition = [{"init_latent": "exists", "sampler": v} for v in ("a", "b", "c")]
        self.assertEqual(clause(condition, FORM), "Initial Latent is attached and Sampler is A, B or C")
        condition = [{"init_latent": "exists", "sampler": "a", "loud": True}, {"init_latent": "exists", "sampler": "b"}]
        self.assertEqual(
            clause(condition, FORM),
            "Initial Latent is attached, and either Sampler is A and Loud is on, or Sampler is B",
        )

    def test_unknown_condition_fails(self):
        with self.assertRaises(ReferenceError):
            clause({"no_such_field": 1}, FORM)


class TestFields(unittest.TestCase):
    def test_conditional_defaults_and_availability(self):
        field = {
            "name": "steps",
            "label": "Steps",
            "type": "integer",
            "defaultValue": 50,
            "conditionalDefaults": [{"show_if": {"loud": True}, "value": 8.0}],
            "show_if": {"init_latent": "absent"},
            "description": "How many steps.",
        }
        rendered = render_field(field, FORM)
        self.assertIn("**Steps** · integer · default 50; 8 when Loud is on", rendered)
        self.assertIn("*Shown only when Initial Latent isn't attached.*", rendered)
        self.assertIn("How many steps.", rendered)

    def test_unknown_keys_and_types_fail(self):
        with self.assertRaises(ReferenceError):
            render_field({"name": "x", "label": "X", "type": "integer", "surprise": 1}, FORM)
        with self.assertRaises(ReferenceError):
            render_field({"name": "x", "label": "X", "type": "colour"}, FORM)


class TestTemplateCoverage(unittest.TestCase):
    OPS = {"gain": {"name": "gain", "category": "dsp", "initiator_types": ["audio"], "form_config": []}}

    def test_every_operation_must_be_placed(self):
        with self.assertRaisesRegex(ReferenceError, "gain"):
            render("---\ntitle: T\n---\n\n## Nothing\n", self.OPS, {"gain": []})

    def test_table_links_to_the_operations_heading(self):
        page = render("---\ntitle: T\n---\n\n<!-- operations-table -->\n\n## gain\n\n<!-- fields: gain -->\n", self.OPS, {"gain": []})
        self.assertIn("| [gain](#gain) | dsp | audio |", page)

    def test_unknown_key_fails(self):
        with self.assertRaisesRegex(ReferenceError, "nope"):
            render("---\ntitle: T\n---\n\n## gain\n<!-- fields: nope -->\n", self.OPS, {"gain": []})


if __name__ == "__main__":
    unittest.main()
