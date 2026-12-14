"""Specialize the pinned Qwen image program for gfx1151 without changing weights."""
from pathlib import Path

ROWS = 80 * 45
TILE = 256
TILES = (ROWS + TILE - 1) // TILE
PREFIX = (TILES - 1) * TILE
STORE = "vector.store %ev, %out_v[%gr, %ep_gk] : vector<8xbf16>, view<[%rows]x[%outputs]xbf16>"


def replace_once(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise ValueError(f"unexpected Qwen program at {old!r}")
    return source.replace(old, new)


def guard_stores(kernel: str) -> str:
    # The two epilogue loops write rows 0..31 and 32..63 of each 64-row
    # stripe. Only the second phase of the last stripe reaches rows 240..255.
    first, second = kernel.split("scf.for %eit2 =")
    first = replace_once(first, STORE, f"""scf.if %full {{
      {STORE}
    }}""")
    second = replace_once(second, STORE, f"""%cut = index.constant {PREFIX} : index
    %unique = index.cmp uge, %gr, %cut : index
    scf.if %full {{
      {STORE}
    }} else {{
      scf.if %unique {{
        {STORE}
      }}
    }}""")
    return first + "scf.for %eit2 =" + second


def pipeline_k(kernel: str) -> str:
    """Load K+1 into registers while the current 64 columns are consumed from LDS."""
    start = kernel.index("  %d00, %d01,")
    compute = kernel.index("      %f00, %f01,", start)
    end = kernel.index("      scf.yield %f00,", compute)
    epilogue = kernel.index("  %ep_v =", end)
    body = kernel[start:compute].splitlines()
    loads = [line.strip() for line in body if " = vector.load " in line]
    stores = [line for line in body if "vector.store " in line]
    names = [f"x{kind}{i}" for kind, count in (("a", 8), ("w", 4)) for i in range(count)]
    for name, load, store in zip(names, loads, stores, strict=True):
        if (not load.startswith(f"%{name} = vector.load ") or ", %gk]" not in load
                or not store.strip().startswith(f"vector.store %{name},")):
            raise ValueError("unexpected staging layout in 256x128 GEMM")

    def read_tile(prefix, col, indent):
        return "\n".join(" " * indent + line.replace("%x", f"%{prefix}_x", 1).replace("%gk]", f"%{col}]")
                         for line in loads)

    # Loop state is 16 FP32 accumulator fragments followed by 12 BF16 vectors.
    fragments = [f"{row}{col}" for row in range(4) for col in range(4)]
    results = [f"%d{i}" for i in fragments] + [f"%unused_{n}" for n in names]
    args = [f"%a{i} = %init : vector<8xf32>" for i in fragments]
    args += [f"%{n} = %init_{n} : vector<8xbf16>" for n in names]
    types = ", ".join(["vector<8xf32>"] * len(fragments) + ["vector<8xbf16>"] * len(names))
    yields = [f"%f{i}" for i in fragments] + [f"%look_{n}" for n in names]
    tile_types = ", ".join(["vector<8xbf16>"] * len(names))
    next_tile = ", ".join(yields[len(fragments):])
    staged = "\n".join(stores)
    # The last lookahead is dropped. Never read past the end of a row.
    return kernel[:start] + f"""  %max_in8 = index.sub %inputs, %c8 : index
  %init_k = index.assume %st_k [ge(%st_k, 0), le(%st_k, %max_in8), multiple_of(%st_k, 8)] : index
{read_tile("init", "init_k", 2)}
  {", ".join(results)} =
    scf.for %step = [%c0 to %k_steps step %c1](
        {", ".join(args)}) -> ({types}) {{
      %sstep = index.assume %step [ge(%step, 0), lt(%step, %k_steps)] : index
{staged}
      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
      %step_inc = index.add %sstep, %c1 : index
      %has_next = index.cmp ult, %step_inc, %k_steps : index
      {next_tile} = scf.if %has_next -> ({tile_types}) {{
        %next_base = index.mul %step_inc, %c64 : index
        %next_r = index.add %next_base, %st_k : index
        %next_k = index.assume %next_r [ge(%next_r, 0), le(%next_r, %max_in8), multiple_of(%next_r, 8)] : index
{read_tile("pre", "next_k", 8)}
        scf.yield {", ".join(f"%pre_{n}" for n in names)} : {tile_types}
      }} else {{
        %empty = vector.splatf 0.0 : vector<8xbf16>
        scf.yield {", ".join(["%empty"] * len(names))} : {tile_types}
      }}
{kernel[compute:end]}      scf.yield {", ".join(yields)} : {types}
    }}

""" + kernel[epilogue:]


def image_projection(source: str) -> str:
    start = source.index("kernel.def target(@lw_rdna3_w32) @linear_256x128_bf16_rdna3(")
    kernel = source[start:source.index("\n}", source.index("} launch(", start)) + 2]
    kernel = replace_once(kernel, "@linear_256x128_bf16_rdna3(", "@qwen_wide_720p(")
    kernel = replace_once(kernel, "%gx = index.div %rows, %c256", f"%gx = index.constant {TILES}")
    kernel = replace_once(kernel, "%row_tiles = index.div %rows, %c256",
                          f"%row_tiles = index.constant {TILES}")
    kernel = replace_once(kernel,
                          "%rows = index.assume %rows_arg [ge(%rows_arg, 256), multiple_of(%rows_arg, 256)]",
                          f"%rows = index.constant {ROWS}")
    # End-align the last tile so all vector loads stay inside the real view.
    # Redundant reads are safe. guard_stores excludes every overlapping write.
    kernel = replace_once(kernel, "%row_origin = index.mul %row_group, %c256 : index",
                          f"""%last = index.constant {TILES - 1} : index
  %full = index.cmp ult, %row_group, %last : index
  %row_origin = scf.if %full -> (index) {{
    %base = index.mul %row_group, %c256 : index
    scf.yield %base : index
  }} else {{
    %end = index.constant {ROWS - TILE} : index
    scf.yield %end : index
  }}""")
    return guard_stores(pipeline_k(kernel))


def head_major(source: str) -> str:
    # Consecutive x groups share the same RoPE row and access adjacent heads.
    start = source.index("kernel.def @head_rmsnorm_rotary_interleaved_128_bf16(")
    end = source.index("\n}", source.index("} launch(", start))
    kernel = replace_once(source[start:end], "workgroups(%rows, %heads,", "workgroups(%heads, %rows,")
    kernel = replace_once(kernel, "%row = kernel.workgroup.id<x>", "%row = kernel.workgroup.id<y>")
    kernel = replace_once(kernel, "%head = kernel.workgroup.id<y>", "%head = kernel.workgroup.id<x>")
    return source[:start] + kernel + source[end:]


def contiguous_residual(source: str) -> str:
    # A row contains four contiguous 1024-element chunks.
    start = source.index("kernel.def @residual_tanh_gate_4096_bf16(")
    end = source.index("\n}", source.index("} launch(", start))
    kernel = replace_once(source[start:end], "workgroups(%rows, %c4,", "workgroups(%c4, %rows,")
    kernel = replace_once(kernel, "%row = kernel.workgroup.id<x>", "%row = kernel.workgroup.id<y>")
    kernel = replace_once(kernel, "%cg = kernel.workgroup.id<y>", "%cg = kernel.workgroup.id<x>")
    return source[:start] + kernel + source[end:]


def specialize(package: Path) -> None:
    # probe.py verifies the complete source manifest before making a private copy.
    tensor = package / "library/motif/tensor"
    wide = tensor / "linear_wide.loom"
    source = wide.read_text(encoding="utf-8")
    wide.write_text(source + "\n" + image_projection(source) + "\n", encoding="utf-8", newline="\n")
    rotary = tensor / "rotary.loom"
    rotary.write_text(head_major(rotary.read_text(encoding="utf-8")), encoding="utf-8", newline="\n")
    mod = tensor / "modulation.loom"
    mod.write_text(contiguous_residual(mod.read_text(encoding="utf-8")), encoding="utf-8", newline="\n")

    proj = package / "program/dit_projections.loom"
    code = proj.read_text(encoding="utf-8")
    declaration = """kernel.decl @qwen_wide_720p(%rows: index, %inputs: index, %outputs: index) launch(%rows: index, %inputs: index, %outputs: index, %input: buffer, %weight: buffer, %output: buffer)"""
    code = replace_once(code, "target.decl @device", "target.decl @device\n" + declaration)
    fallback = next(line for line in code.splitlines()
                    if "command.launch @cmd_linear_64x64_bf16[%rows, %inputs," in line)
    code = replace_once(code, fallback, f"""    %image_rows = index.constant {ROWS} : index
    %is_720p = index.cmp eq, %rows, %image_rows : index
    scf.if %is_720p {{
      kernel.launch @qwen_wide_720p[%rows, %inputs, %outputs](%rows, %inputs, %outputs, %input, %weight, %output) : [index, index, index](index, index, index, buffer, buffer, buffer)
    }} else {{
  {fallback}
    }}""")
    proj.write_text(code, encoding="utf-8", newline="\n")
