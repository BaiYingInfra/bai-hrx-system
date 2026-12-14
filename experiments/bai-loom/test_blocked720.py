import unittest

from blocked720 import ROWS, blocked_reads, write_attention, write_blocks, write_mlp


class ActivationLayoutTests(unittest.TestCase):
    def test_both_read_stages_must_use_the_same_layout(self):
        layout = "view<[%rows]x[%inputs]xbf16>"
        header = "  %in_na, %w_na =\n  %st_r1 =\n        %next_base =\n"
        loads = [f"%in_v[%ir{i}, %{col}] : {layout}" for i in range(8) for col in ("init_k", "next_k")]
        for count in range(19):
            if count == 17:
                continue
            with self.assertRaises(ValueError):
                blocked_reads(header + layout * count)
        patched = blocked_reads(header + layout + "\n".join(loads))
        for row in range(8):
            for tile in ("c0", "nk64"):
                self.assertIn(f"%in_v[%{tile}, %ir{row}, %k_lane] : view<[%sz]x[%rows]x64xbf16>", patched)
        for missing in range(len(loads)):
            with self.assertRaises(ValueError):
                blocked_reads(header + layout * 2 + "\n".join(loads[:missing] + loads[missing + 1:]))

    def test_all_tiles_have_a_unique_inverse_and_stay_in_bounds(self):
        # Each tile contains ROWS disjoint spans of 64 BF16 values. Test the
        # outer axes exhaustively and the independent inner lanes below.
        for width in (64, 4096, 12288):
            for row in range(ROWS):
                for col in range(0, width, 64):
                    start = (col // 64 * ROWS + row) * 64
                    self.assertLess(start + 63, ROWS * width)
                    tile, recovered = divmod(start // 64, ROWS)
                    self.assertEqual((recovered, tile * 64), (row, col))
                    if width == 64:
                        self.assertEqual(start, row * width)

    def test_vector_writers_and_prefetch_readers_agree(self):
        for width, vector in ((4096, 8), (12288, 4)):
            for row in (0, 1, 3344, 3583, 3584, ROWS - 1):
                for col in range(0, width, vector):
                    i = (row * width + col) // vector
                    r, c = divmod(i, width // vector)
                    tile, lane = divmod(c, 64 // vector)
                    written = ((tile * ROWS + r) * (64 // vector) + lane) * vector
                    read = (col // 64 * ROWS + row) * 64 + (col % 64 // 8) * 8
                    self.assertEqual(written, read + col % 8)
                    self.assertLessEqual(written + vector, read + 8)

    def test_output_normalization_and_other_sizes_keep_their_stores(self):
        def stores(n, value, output, row, col, shape):
            return "\n".join(
                f"    vector.store %{value}{i}, %{output}[%{row}, %{col}{i}] : vector<8xbf16>, view<{shape}xbf16>"
                for i in range(n))

        norm = stores(4, "out", "out_v", "srow", "col", "[%rows]x4096")
        patched = write_blocks(norm, norm=True)
        self.assertIn("index.constant 147456", patched)
        self.assertIn("scalar.andi %is_image, %is_block", patched)
        self.assertIn("index.cmp eq, %rows, %image_rows", patched)
        attention = [stores(8, v, "ov", "sq_st", "qg_c", "[%q_tokens]x[%width]") for v in ("yo", "yb")]
        both = write_attention("\n".join(attention))
        self.assertEqual(both.count("index.cmp eq, %q_tokens, %image_rows"), 2)
        mlp = "    vector.store %outb, %o_v[%svec, %c0] : vector<4xbf16>, view<[%vec_elems]x4xbf16>"
        self.assertIn(f"index.constant {ROWS * 12288}", write_mlp(mlp))
        for before, after in ((norm, patched), ("\n".join(attention), both), (mlp, write_mlp(mlp))):
            for store in before.splitlines():
                self.assertEqual(after.count(store), 1)
            self.assertEqual(after.count(", %dst["), len(before.splitlines()))
        for missing in attention:
            with self.assertRaises(ValueError):
                write_attention(missing)
