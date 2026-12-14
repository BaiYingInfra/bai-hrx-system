import itertools
import unittest

from wide720 import (PREFIX, ROWS, STORE, TILE, TILES, contiguous_residual,
                     guard_stores, head_major, pipeline_k, replace_once)


class DispatchTests(unittest.TestCase):
    def test_720p_gemm_tiles_cover_every_output_once(self):
        self.assertEqual(ROWS, 1280 // 16 * (720 // 16))
        self.assertEqual(ROWS - PREFIX, 16)
        for inputs, outputs in [(64, 4096), (4096, 4096), (4096, 12288), (12288, 4096)]:
            with self.subTest(inputs=inputs, outputs=outputs):
                self.assertEqual(inputs % 64, 0)
                self.assertEqual(outputs % 128, 0)
                columns = outputs // 128
                counts = bytearray(ROWS * columns)
                # Each unit represents all 16 vectors of eight BF16 columns.
                for flat in range(TILES * columns):
                    group, slot = divmod(flat, 4 * columns)
                    height = min(4, TILES - group * 4)
                    col, row = divmod(slot, height)
                    tile = group * 4 + row
                    full = tile < TILES - 1
                    start = tile * TILE if full else ROWS - TILE
                    self.assertTrue(0 <= start <= ROWS - TILE)
                    for phase, local in itertools.product((0, 32), range(128)):
                        stripe, lane = divmod(local, 32)
                        r = start + 64 * stripe + phase + lane
                        if full or (phase == 32 and r >= PREFIX):
                            counts[r * columns + col] += 1
                self.assertEqual(counts.count(1), len(counts))

    def test_both_write_phases_must_survive_specialization(self):
        for first, second in itertools.product(range(4), repeat=2):
            body = STORE * first + "scf.for %eit2 =" + STORE * second
            if (first, second) != (1, 1):
                with self.assertRaises(ValueError):
                    guard_stores(body)
                continue
            a, b = guard_stores(body).split("scf.for %eit2 =")
            self.assertEqual(a.count(STORE), 1)
            self.assertEqual(b.count(STORE), 2)
            self.assertIn("scf.if %full", a)
            self.assertIn("scf.if %full", b)
            self.assertIn("scf.if %unique", b)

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
        for rows, heads in itertools.product((1, 16, 128, 256, ROWS), (1, 8, 32)):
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
        for rows in (1, 128, 256, ROWS):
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
