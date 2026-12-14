import itertools
import unittest

from wide720 import PREFIX, ROWS, STORE, TILE, TILES, guard_stores, head_major, replace_once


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
