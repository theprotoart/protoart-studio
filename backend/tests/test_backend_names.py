"""Guards for two mistakes that only showed on a real run: a command handler that made `settings` local by assigning
it (every `set_settings` then failed), and a 🧹 postprocess action with no saved-file kind (KeyError: 'repair')."""
import ast
import os
import re
import symtable
import unittest

HERE = os.path.join(os.path.dirname(__file__), "..")


class BackendNames(unittest.TestCase):
    def test_settings_stays_global_in_handlers(self):
        src = open(os.path.join(HERE, "bee_backend.py")).read()
        top = symtable.symtable(src, "bee_backend.py", "exec")
        for fn in ("handle_quick", "run_job", "main"):
            tabs = [t for t in top.get_children() if t.get_name() == fn]
            if not tabs:
                continue
            sym = tabs[0].lookup("settings") if "settings" in tabs[0].get_identifiers() else None
            self.assertFalse(sym is not None and sym.is_local(), f"{fn} assigns `settings`: use another name")

    def test_every_postprocess_action_has_a_kind(self):
        src = open(os.path.join(HERE, "engine.py")).read()
        i = src.index("def postprocess(")
        body = src[i:i + 40000]
        steps = re.search(r"steps = (\{.*?\})\.get\(action\)", body, re.S).group(1)
        kinds = re.search(r"kind = (\{.*?\})\[action\]", body, re.S).group(1)
        a, b = set(ast.literal_eval(steps)), set(ast.literal_eval(kinds))
        self.assertEqual(a - b, set(), "postprocess actions without a saved-file kind")


if __name__ == "__main__":
    unittest.main()
