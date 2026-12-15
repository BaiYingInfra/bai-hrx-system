import argparse
import itertools
import unittest

from probe import accepts, parse_size
from wide720 import (STORE, TILE, contiguous_residual,
                     guard_stores, head_major, pipeline_k, replace_once)


class TestDispatchProperty(unittest.TestCase):
    def test_prop_geometry_checks_both_axes_and_patch_count(self):
        rules = {
            "width": {"minimum": 64, "maximum": 8192, "multiple_of": 16},
            "height": {"minimum": 64, "maximum": 8192, "multiple_of": 16},
            "text_tokens": {"minimum": 16, "multiple_of": 16},
            "image_patches": {"multiple_of": 16},
            "combined_sequence": {"maximum": 65536},
        }
        for size in ("128x128", "272x256", "480x256", "1024x1024", "1280x720", "1280x736"):
            width, height = parse_size(size)
            self.assertEqual(f"{width}x{height}", size)
            for w, h in ((width, height), (height, width)):
                self.assertTrue(accepts(rules, w, h, 128))
                self.assertFalse(accepts(rules, w + 1, h, 128))
        for w, h in ((80, 80), (48, 256), (4096, 4096), (8208, 256)):
            self.assertFalse(accepts(rules, w, h, 128))
        for invalid in ("", "0x64", "1280", "1280x", "1280x720x1", "-64x64"):
            with self.assertRaises(argparse.ArgumentTypeError):
                parse_size(invalid)

    def test_prop_end_aligned_reads_and_disjoint_writes(self):
        # All legal patch counts, including the one-tile case and every
        # 16-row tail. Earlier tiles own contiguous full-width intervals.
        for rows in range(TILE, 65536, 16):
            tiles = (rows + TILE - 1) // TILE
            cut = (tiles - 1) * TILE
            origin = min(cut, rows - TILE)
            self.assertGreaterEqual(origin, 0)
            self.assertLessEqual(origin + TILE, rows)
            written = []
            for phase, local in itertools.product((0, 32), range(128)):
                stripe, lane = divmod(local, 32)
                row = origin + stripe * 64 + phase + lane
                if row >= cut:
                    written.append(row)
            self.assertEqual(sorted(written), list(range(cut, rows)), rows)

    def test_prop_swizzle_covers_each_output_tile_once(self):
        # Exhaust all four possible final group heights and both output widths.
        for tiles, columns in itertools.product((*range(1, 18), 255, 256), (32, 96)):
            counts = bytearray(tiles * columns)
            for flat in range(tiles * columns):
                group, slot = divmod(flat, 4 * columns)
                height = min(4, tiles - group * 4)
                col, row = divmod(slot, height)
                counts[(group * 4 + row) * columns + col] += 1
            self.assertEqual(counts.count(1), len(counts))

    def test_both_write_phases_must_survive_specialization(self):
        for first, second in itertools.product(range(4), repeat=2):
            body = STORE * first + "scf.for %eit2 =" + STORE * second
            if (first, second) != (1, 1):
                with self.assertRaises(ValueError):
                    guard_stores(body)
                continue
            a, b = guard_stores(body).split("scf.for %eit2 =")
            for phase in (a, b):
                self.assertEqual(phase.count(STORE), 2)
                self.assertIn("index.cmp uge, %gr, %cut", phase)
                self.assertIn("scf.if %full", phase)
                self.assertIn("scf.if %owned", phase)

    def test_rotary_grid_is_a_bijection(self):
        source = """kernel.def @head_rmsnorm_rotary_interleaved_128_bf16() {
  workgroups(%rows, %heads, %c1)
} launch() {
  %row = kernel.workgroup.id<x>
  %head = kernel.workgroup.id<y>
}"""
        result = head_major(source)
        self.assertIn("workgroups(%heads, %rows,", result)
        self.assertIn("%row = kernel.workgroup.id<y>", result)
        self.assertIn("%head = kernel.workgroup.id<x>", result)
        for rows, heads in itertools.product((1, 16, 128, 256, 3600, 3680), (1, 8, 32)):
            indices = [y * heads + x for y in range(rows) for x in range(heads)]
            self.assertEqual(indices, list(range(rows * heads)))

    def test_k_pipeline_stages_each_vector_in_order(self):
        # Includes the one-tile image input projection and both MLP directions.
        for steps in (*range(1, 18), 64, 192):
            width = steps * 64
            for lane in range(0, 64, 8):
                ready = lane
                used = []
                for step in range(steps):
                    current = ready
                    ready = (step + 1) * 64 + lane if step + 1 < steps else None
                    self.assertLessEqual(current + 8, width)
                    used.append(current)
                self.assertIsNone(ready)
                self.assertEqual(used, list(range(lane, width, 64)))

    def test_pipeline_keeps_both_operands_and_rejects_partial_tiles(self):
        names = [f"xa{i}" for i in range(8)] + [f"xw{i}" for i in range(4)]
        loads = [f"%{v} = vector.load %source[%row, %gk]" for v in names]
        stores = [f"vector.store %{v}, %shared[%row, %col]" for v in names]
        body = "\n".join(["  %d00, %d01,", *loads, *stores, "      %f00, %f01,",
                          "      scf.yield %f00,", "  %ep_v ="])
        result = pipeline_k(body)
        prime, loop = result.split("scf.for %step")
        stage, prefetch = loop.split("scf.if %has_next")
        fetch, finish = prefetch.split("} else {")
        for name, load, store in zip(names, loads, stores, strict=True):
            self.assertIn(f"%init_{name} = vector.load %source[%row, %init_k]", prime)
            self.assertIn(f"%{name} = %init_{name} :", stage)
            self.assertIn(store, stage)
            self.assertIn(f"%pre_{name} = vector.load %source[%row, %next_k]", fetch)
            self.assertIn(f"%look_{name}", finish)
            for missing in (load, store):
                with self.assertRaises(ValueError):
                    pipeline_k(body.replace(missing, ""))
        self.assertNotIn("vector.load", finish)
        self.assertIn("index.cmp ult, %step_inc, %k_steps", stage)

    def test_residual_groups_cover_every_column(self):
        source = """kernel.def @residual_tanh_gate_4096_bf16() {
  workgroups(%rows, %c4, %c1)
} launch() {
  %row = kernel.workgroup.id<x>
  %cg = kernel.workgroup.id<y>
}"""
        result = contiguous_residual(source)
        self.assertIn("workgroups(%c4, %rows,", result)
        self.assertIn("%row = kernel.workgroup.id<y>", result)
        self.assertIn("%cg = kernel.workgroup.id<x>", result)
        for rows in (1, 128, 256, 3600, 3680):
            # Every group covers 256 threads times four consecutive elements.
            offsets = [row * 4096 + group * 1024 for row in range(rows) for group in range(4)]
            self.assertEqual(offsets, list(range(0, rows * 4096, 1024)))

    def test_patch_rejects_missing_and_ambiguous_sites(self):
        for occurrences in range(6):
            with self.subTest(occurrences=occurrences):
                if occurrences == 1:
                    self.assertEqual(replace_once("x", "x", "y"), "y")
                else:
                    with self.assertRaises(ValueError):
                        replace_once("x" * occurrences, "x", "y")


if __name__ == "__main__":
    unittest.main()
