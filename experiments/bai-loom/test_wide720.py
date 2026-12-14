import itertools
import unittest

from wide720 import PREFIX, ROWS, replace_once


class DispatchTests(unittest.TestCase):
    def test_720p_gemm_tiles_cover_every_output_once(self):
        # Use 64-column units, the common divisor of both output tile widths.
        self.assertEqual(ROWS, 1280 // 16 * (720 // 16))
        self.assertEqual(PREFIX % 256, 0)
        self.assertTrue(0 < ROWS - PREFIX <= 64)
        for inputs, outputs in [(64, 4096), (4096, 4096), (4096, 12288), (12288, 4096)]:
            with self.subTest(inputs=inputs, outputs=outputs):
                self.assertEqual(inputs % 64, 0)
                self.assertEqual(outputs % 128, 0)
                columns = outputs // 64
                counts = bytearray(ROWS * columns)
                # Same four-row group swizzle as linear_wide, including its final partial group.
                for flat in range(PREFIX // 256 * (outputs // 128)):
                    group, slot = divmod(flat, 4 * (outputs // 128))
                    height = min(4, PREFIX // 256 - group * 4)
                    col, row = divmod(slot, height)
                    start = (group * 4 + row) * 256
                    for r in range(start, start + 256):
                        for c in (2 * col, 2 * col + 1):
                            counts[r * columns + c] += 1
                for row, col in itertools.product(range(PREFIX, PREFIX + 64), range(columns)):
                    if row < ROWS:
                        counts[row * columns + col] += 1
                self.assertEqual(counts.count(1), ROWS * columns)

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
