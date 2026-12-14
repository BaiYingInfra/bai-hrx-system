"""Exercise the generated stage predicate, including mismatched capacity boundaries."""
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from probe import verify_sampling

from compact_text import SHORT, compact_text

SOURCE = """  %texts = scalar.assume %text_value [range(%text_value, 16, 65520)] : i64
  %single = scalar.cmpi eq, %items64, %c1_i64 : i64
  %reuse_cold = scalar.andi %def_geom, %single : i1"""


def select_stage(program, width, height, batch, capacity, dit, encoder):
    # Interpret just the integer decisions emitted by compact_text. The load
    # slots model the actual two i32 lengths following the request seed.
    values = dict(width=width, height=height, items64=batch, c1_i64=1,
                  text_value=capacity, def_geom=True)
    for line in program.splitlines():
        out, expr = line.strip().replace("%", "").split(" = ")
        args = expr.split(" : ")[0].replace(",", "").split()
        op = args.pop(0)
        if op == "scalar.constant":
            values[out] = int(args[0])
        elif op == "view.load":
            values[out] = {"live_header[2]": dit, "live_header[3]": encoder}[args[0]]
        elif op == "scalar.assume":
            values[out] = values[args[0]]
        elif op == "scalar.cmpi":
            kind, x, y = args
            values[out] = {"eq": values[x] == values[y], "ule": values[x] <= values[y]}[kind]
        elif op == "scalar.andi":
            values[out] = values[args[0]] and values[args[1]]
        elif op == "scf.select":
            values[out] = values[args[1] if values[args[0]] else args[2]]
        elif op not in ("index.constant", "index.add", "buffer.view"):
            raise ValueError(op)
    return values["texts"], values["reuse_cold"]


class CompactTextTests(unittest.TestCase):
    def test_reject_changed_steps_or_programs(self):
        for count in range(33):
            if count != 8:
                with self.assertRaises(ValueError):
                    verify_sampling({"denoising_steps": count}, None, None)
        with TemporaryDirectory() as folder:
            original, copy = (Path(folder) / name for name in ("source", "copy"))
            programs = ("request", "dit_time", "dit_denoise", "dit_block")
            for package in (original, copy):
                (package / "program").mkdir(parents=True)
                for name in programs:
                    (package / "program" / (name + ".loom")).write_bytes(b"original")
            interface = {"denoising_steps": 8}
            verify_sampling(interface, original, copy)
            for name in programs:
                path = copy / "program" / (name + ".loom")
                path.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    verify_sampling(interface, original, copy)
                path.write_bytes(b"original")

    def test_only_padding_can_be_removed(self):
        program = compact_text(SOURCE)
        for dit in range(1, 129):
            for encoder in (dit + 14, 79, 80, 81, 144):
                chosen, cold = select_stage(program, 1280, 720, 1, 128, dit, encoder)
                self.assertGreaterEqual(chosen, dit)
                self.assertGreaterEqual(chosen + 16, encoder)
                self.assertEqual(chosen, SHORT if dit <= 64 and encoder <= 80 else 128)
                self.assertEqual(cold, chosen == 128)

    def test_fallback_preserves_shape_and_batch_policy(self):
        program = compact_text(SOURCE)
        for width, height, batch, capacity in product((720, 1280), (720, 1280), (1, 2, 5), (64, 128, 256)):
            if (width, height, batch, capacity) == (1280, 720, 1, 128):
                continue
            self.assertEqual(select_stage(program, width, height, batch, capacity, 20, 34),
                             (capacity, batch == 1))

    def test_reject_unexpected_control_layout(self):
        for line in SOURCE.splitlines():
            with self.assertRaises(ValueError):
                compact_text(SOURCE.replace(line, ""))


if __name__ == "__main__":
    unittest.main()
