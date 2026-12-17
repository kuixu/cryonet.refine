"""Dependency-light regression test for independent nonbonded activation."""
import ast
import time
from pathlib import Path
from types import SimpleNamespace
import unittest



class _Scalar:
    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value


class _Mask:
    def squeeze(self, *args):
        return self

    def bool(self):
        return self

    def __and__(self, other):
        return self


class _Coords:
    def __getitem__(self, key):
        return self


loss_path = Path(__file__).parents[1] / "CryoNetRefine" / "loss" / "loss.py"
if not loss_path.is_file():  # standalone patch bundle
    loss_path = Path(__file__).with_name("loss.py")
tree = ast.parse(loss_path.read_text())
function = next(
    node for node in tree.body
    if isinstance(node, ast.FunctionDef) and node.name == "compute_geometric_losses"
)
function.returns = None
for argument in function.args.args + function.args.kwonlyargs:
    argument.annotation = None


class _Metric:
    def __init__(self):
        self.calls = 0

    def compute_bond_angle_rmsd_from_pdb(self, *args, **kwargs):
        self.calls += 1
        return {
            "bond_rmsd": _Scalar(2.0),
            "angle_rmsd": _Scalar(3.0),
            "nonbonded_loss": _Scalar(4.0),
        }


class _Wrapper:
    def __init__(self):
        self._crop_cache = {"0": _Metric()}

    def compute(self, *args, **kwargs):
        return {}, {"build_prot": 0.0, "rama": 0.0, "rotamer": 0.0,
                    "bond_angle": 0.0, "cbeta": 0.0, "ramaz": 0.0,
                    "clash": 0.0}


def _writer_noop(*args, **kwargs):
    return None


def _adapter_convert(*args, **kwargs):
    return None, None, None, None


namespace = {
    "time": time,
    "os": SimpleNamespace(system=lambda command: 0, remove=lambda path: None),
    "torch": SimpleNamespace(zeros=lambda *args, **kwargs: _Scalar(0.0)),
    "GeometricMetricWrapper": object,
    "GeometricAdapter": object,
    "write_refined_structure_cif": _writer_noop,
    "write_refined_structure_cif_by_crop": _writer_noop,
    "probe_style_clash_loss": _writer_noop,
}
exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])),
             "loss.py", "exec"), namespace)


class NonbondedActivationTest(unittest.TestCase):
    def test_nonbonded_runs_with_bond_and_angle_disabled(self):
        wrapper = _Wrapper()
        adapter = SimpleNamespace(convert=_adapter_convert)
        coords = _Coords()
        feats = {
            "record": [SimpleNamespace(id="case")],
            "atom_pad_mask": _Mask(),
            "template_atom_present_mask": _Mask(),
            "is_cropped": False,
        }
        losses, _ = namespace["compute_geometric_losses"](
            0, coords, feats, "cpu", data_dir=".", geometric_adapter=adapter,
            geometric_wrapper=wrapper,
            weights={"bond": 0.0, "angle": 0.0, "nonbonded": 1.0,
                     "clash": 0.0},
        )
        self.assertEqual(wrapper._crop_cache["0"].calls, 1)
        self.assertEqual(losses["nonbonded"].item(), 4.0)
        self.assertNotIn("bond", losses)
        self.assertNotIn("angle", losses)


if __name__ == "__main__":
    unittest.main()
