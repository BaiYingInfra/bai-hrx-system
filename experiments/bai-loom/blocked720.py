"""Write the inputs of the pinned DiT GEMM in 64-column blocks."""
from pathlib import Path

from wide720 import IMAGE_CONFIG, TILE, replace_once


def blocked_reads(kernel: str) -> str:
    # Transpose only the outer two axes. The initial 64-channel image input
    # has one block, so its original order is already correct.
    kernel = replace_once(kernel, "  %in_na, %w_na =", """  %depth = index.div %inputs, %c64 : index
  %sz = index.assume %depth [ge(%depth, 1)] : index
  %in_na, %w_na =""")
    kernel = replace_once(kernel, "  %st_r1 =", """  %k_lane = index.assume %st_k [range(%st_k, 0, 56), multiple_of(%st_k, 8)] : index
  %st_r1 =""")
    kernel = replace_once(kernel, "        %next_base =", """        %nk64 = index.assume %step_inc [ge(%step_inc, 0), lt(%step_inc, %sz)] : index
        %next_base =""")
    layout = "view<[%rows]x[%inputs]xbf16>"
    # One input view, eight initial loads and eight lookahead loads.
    if kernel.count(layout) != 1 + 2 * 8:
        raise ValueError("unexpected activation views in wide projection")
    kernel = kernel.replace(layout, "view<[%sz]x[%rows]x64xbf16>")
    for row in range(8):
        for old, new in (("init_k", "c0"), ("next_k", "nk64")):
            kernel = replace_once(kernel, f"%in_v[%ir{row}, %{old}]", f"%in_v[%{new}, %ir{row}, %k_lane]")
    return kernel


def write_blocks(source: str, *, norm: bool, rdna4=False) -> str:
    # Only the two block norms feed wide GEMMs. The output norm (32768
    # modulation elements) and the short text pass must keep row-major order.
    if norm:
        count, value, buf, row, col = 4, "out", "out_v", "srow", "col"
        shape = "[%rows]x4096"
        check = """    %is_image = index.cmp eq, %rows, %image_rows : index
    %block_mods = index.constant 147456 : index
    %is_block = index.cmp eq, %mod_elems, %block_mods : index
    %block_image = scalar.andi %is_image, %is_block : i1
    %pack = scalar.andi %block_image, %enough : i1"""
    else:
        count, value, buf, row, col = 8, ("yb" if rdna4 else "yo"), "ov", "sq_st", "qg_c"
        shape = "[%q_tokens]x[%width]"
        check = """    %is_image = index.cmp eq, %q_tokens, %image_rows : index
    %pack = scalar.andi %is_image, %enough : i1"""
    stores = []
    for i in range(count):
        store = f"    vector.store %{value}{i}, %{buf}[%{row}, %{col}{i}] : vector<8xbf16>, view<{shape}xbf16>"
        stores.append(store)
        source = replace_once(source, store, "" if i < count - 1 else "    // packed stores")
    body = f"""    %image_rows = config.get @qwen21.image_tokens : index
    %tile_rows = index.constant {TILE} : index
    %enough = index.cmp uge, %image_rows, %tile_rows : index
{check}
    scf.if %pack {{
      %block_width = index.constant 64 : index
      %dst = buffer.view %output[%origin] : buffer -> view<64x[%image_rows]x64xbf16>
      %dst_row = index.assume %{row} [ge(%{row}, 0), lt(%{row}, %image_rows)] : index
"""
    for i in range(count):
        body += f"""      %tile{i} = index.div %{col}{i}, %block_width : index
      %lane{i} = index.rem %{col}{i}, %block_width : index
      %t{i} = index.assume %tile{i} [range(%tile{i}, 0, 63)] : index
      %l{i} = index.assume %lane{i} [range(%lane{i}, 0, 56), multiple_of(%lane{i}, 8)] : index
      vector.store %{value}{i}, %dst[%t{i}, %dst_row, %l{i}] : vector<8xbf16>, view<64x[%image_rows]x64xbf16>
"""
    body += "    } else {\n" + "\n".join("  " + s for s in stores) + "\n    }"
    return replace_once(source, "    // packed stores", body)


def schedule_attention(source: str) -> str:
    """Spread query groups across heads so concurrent workgroups read different K/V rows.

    The rdna3 and rdna4 DiT attention kernels launch workgroups as (qgroup, head).
    With row-major K/V (8 KiB row stride), concurrent workgroups of one head
    contend on the same cache lines; putting head on x spreads them across the
    tensor. Outputs are bit-identical. Measured on AI 300W Windows (gfx1151):
    1920x1088 66.6 s -> 48.8-49.1 s, 1024x1024 25.2 s -> 21.1-21.6 s,
    1280x736 unchanged.
    """
    grid = "kernel.launch.config workgroups(%qg, %heads, %c1) workgroup_size(%cwg, %c1, %c1) : index"
    swapped_grid = "kernel.launch.config workgroups(%heads, %qg, %c1) workgroup_size(%cwg, %c1, %c1) : index"
    qgroup = "%qgroup = kernel.workgroup.id<x> : index"
    head = "%h_raw = kernel.workgroup.id<y> : index"
    if (source.count(grid) != 2 or source.count(qgroup) != 2
            or source.count(head) != 2):
        raise ValueError("unexpected attention kernel schedule")
    return (source.replace(grid, swapped_grid)
            .replace(qgroup, "%qgroup = kernel.workgroup.id<y> : index")
            .replace(head, "%h_raw = kernel.workgroup.id<x> : index"))


def write_attention(source: str) -> str:
    # Keep the layout contract with either expansion of the attention template.
    return schedule_attention(write_blocks(write_blocks(source, norm=False), norm=False, rdna4=True))


def write_mlp(source: str) -> str:
    # The pinned image MLP produces 12288 channels. A four-element vector
    # fits entirely inside a tile, with sixteen vectors per row in that tile.
    old = "    vector.store %outb, %o_v[%svec, %c0] : vector<4xbf16>, view<[%vec_elems]x4xbf16>"
    return replace_once(source, old, f"""    %image_rows = config.get @qwen21.image_tokens : index
    %tile_rows = index.constant {TILE} : index
    %enough = index.cmp uge, %image_rows, %tile_rows : index
    %channels = index.constant 12288 : index
    %image_size = index.mul %image_rows, %channels : index
    %is_image = index.cmp eq, %elements, %image_size : index
    %pack = scalar.andi %is_image, %enough : i1
    scf.if %pack {{
      %vecs = index.constant 3072 : index
      %vecs_per_tile = index.constant 16 : index
      %r = index.div %svec, %vecs : index
      %c = index.rem %svec, %vecs : index
      %tile = index.div %c, %vecs_per_tile : index
      %lane = index.rem %c, %vecs_per_tile : index
      %sr = index.assume %r [ge(%r, 0), lt(%r, %image_rows)] : index
      %st = index.assume %tile [range(%tile, 0, 191)] : index
      %sl = index.assume %lane [range(%lane, 0, 15)] : index
      %dst = buffer.view %output[%origin] : buffer -> view<192x[%image_rows]x16x4xbf16>
      vector.store %outb, %dst[%st, %sr, %sl, %c0] : vector<4xbf16>, view<192x[%image_rows]x16x4xbf16>
    }} else {{
  {old}
    }}""")


def specialize_activations(pkg: Path) -> None:
    tensor = pkg / "library/motif/tensor"
    wide = tensor / "linear_wide.loom"
    source = wide.read_text(encoding="utf-8")
    start = source.index("kernel.def target(@lw_rdna3_w32) @qwen_wide(")
    wide.write_text(source[:start] + blocked_reads(source[start:]), encoding="utf-8", newline="\n")
    for name, transform in (("modulation", lambda s: write_blocks(s, norm=True)),
                            ("attention_expanded", write_attention),
                            ("pointwise", write_mlp)):
        path = tensor / (name + ".loom")
        path.write_text(IMAGE_CONFIG + "\n" + transform(path.read_text(encoding="utf-8")), encoding="utf-8", newline="\n")
