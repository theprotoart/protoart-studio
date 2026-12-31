"""run_job uses the module's own `net` everywhere (Mac: setting up Dory, "cannot access local variable 'net'": an
`import net` inside one branch made `net` local to the whole function)."""
import ast
from pathlib import Path


def test_no_local_import_of_net_in_run_job():
    tree = ast.parse((Path(__file__).resolve().parents[1] / "bee_backend.py").read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_job")
    for node in ast.walk(fn):
        if isinstance(node, ast.Import):
            assert all(a.name != "net" for a in node.names), f"import net at line {node.lineno}"
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            assert all(not (isinstance(t, ast.Name) and t.id == "net") for t in targets)
