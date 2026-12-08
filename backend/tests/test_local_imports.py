"""A name the module already imports, imported again inside a function, makes it local to the whole function: every
use before that line fails ("cannot access local variable 're'"; saving a Hugging Face token broke this way)."""
import ast
import glob
import os


def test_no_function_reimports_a_module_level_name():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    bad = []
    for f in sorted(glob.glob(os.path.join(here, "*.py"))):
        try:
            tree = ast.parse(open(f, encoding="utf-8").read())
        except SyntaxError:
            continue
        top = {(a.asname or a.name).split(".")[0] for n in tree.body if isinstance(n, ast.Import) for a in n.names}
        top |= {a.asname or a.name for n in tree.body if isinstance(n, ast.ImportFrom) for a in n.names}
        for fn in [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]:
            for n in ast.walk(fn):
                if isinstance(n, (ast.Import, ast.ImportFrom)):
                    for a in n.names:
                        nm = (a.asname or a.name).split(".")[0]
                        if nm in top and isinstance(n, ast.Import):
                            uses = [u.lineno for u in ast.walk(fn) if isinstance(u, ast.Name) and u.id == nm and u.lineno < n.lineno]
                            if uses:
                                bad.append(f"{os.path.basename(f)}:{n.lineno} {fn.name} imports {nm} again (used at {uses[0]})")
    assert not bad, bad
