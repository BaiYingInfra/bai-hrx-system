"""Specialize the pinned Qwen image program for gfx1151 without changing weights."""
from pathlib import Path

TILE = 256
IMAGE_CONFIG = ("config.decl @qwen21.image_tokens : %value: index where "
                "[range(%value, 16, 65536), multiple_of(%value, 16)]")
STORE = "vector.store %ev, %out_v[%gr, %ep_gk] : vector<8xbf16>, view<[%rows]x[%outputs]xbf16>"


def replace_once(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise ValueError(f"unexpected Qwen program at {old!r}")
    return source.replace(old, new)


def guard_stores(kernel: str) -> str:
    # Both phases can straddle the overlap. Each tile owns rows from its
    # unshifted start onward, even if the reads had to be end-aligned.
    first, second = kernel.split("scf.for %eit2 =")
    guarded = f"""%owned = index.cmp uge, %gr, %cut : index
    scf.if %full {{
      {STORE}
    }} else {{
      scf.if %owned {{
        {STORE}
      }}
    }}"""
    return (replace_once(first, STORE, guarded) + "scf.for %eit2 ="
            + replace_once(second, STORE, guarded))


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
    kernel = replace_once(kernel, "@linear_256x128_bf16_rdna3(", "@qwen_wide(")
    # Launch and device-side swizzle must use the same ceil(rows / 256).
    for count in ("gx", "row_tiles"):
        kernel = replace_once(kernel, f"%{count} = index.div %rows, %c256", f"""%c255 = index.constant 255 : index
  %padded = index.add %rows, %c255 : index
  %{count} = index.div %padded, %c256""")
    # The stage linker specializes image_tokens once per geometry. Even
    # unused kernel roots must compile for images smaller than one tile.
    kernel = replace_once(kernel,
                          "%rows = index.assume %rows_arg [ge(%rows_arg, 256), multiple_of(%rows_arg, 256)] : index",
                          """%images = config.get @qwen21.image_tokens : index
  %eligible = index.cmp uge, %images, %c256 : index
  %rows = scf.if %eligible -> (index) {
    scf.yield %images : index
  } else {
    scf.yield %c256 : index
  }""")
    kernel = replace_once(kernel, "%row_origin = index.mul %row_group, %c256 : index",
                          """%cut = index.mul %row_group, %c256 : index
  %end = index.sub %rows, %c256 : index
  %full = index.cmp ule, %cut, %end : index
  %row_origin = scf.if %full -> (index) {
    scf.yield %cut : index
  } else {
    scf.yield %end : index
  }""")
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
    source += f"\n{IMAGE_CONFIG}\n"
    wide.write_text(source + "\n" + image_projection(source) + "\n", encoding="utf-8", newline="\n")
    rotary = tensor / "rotary.loom"
    rotary.write_text(head_major(rotary.read_text(encoding="utf-8")), encoding="utf-8", newline="\n")
    mod = tensor / "modulation.loom"
    mod.write_text(contiguous_residual(mod.read_text(encoding="utf-8")), encoding="utf-8", newline="\n")

    proj = package / "program/dit_projections.loom"
    code = proj.read_text(encoding="utf-8")
    declaration = """kernel.decl @qwen_wide(%rows: index, %inputs: index, %outputs: index) launch(%rows: index, %inputs: index, %outputs: index, %input: buffer, %weight: buffer, %output: buffer)"""
    code = replace_once(code, "target.decl @device", "target.decl @device\n" + declaration)
    fallback = next(line for line in code.splitlines()
                    if "command.launch @cmd_linear_64x64_bf16[%rows, %inputs," in line)
    # Include exact tiles too. The old aligned branch expects row-major inputs.
    start = code.index("  %c0 =", code.index("@qwen21.dit_linear("))
    end = code.index("  command.return", start)
    code = code[:start] + f"""  %tile_rows = index.constant {TILE} : index
  %image_rows = config.get @qwen21.image_tokens : index
  %is_image = index.cmp eq, %rows, %image_rows : index
  %enough = index.cmp uge, %rows, %tile_rows : index
  %wide = scalar.andi %is_image, %enough : i1
  scf.if %wide {{
    kernel.launch @qwen_wide[%rows, %inputs, %outputs](%rows, %inputs, %outputs, %input, %weight, %output) : [index, index, index](index, index, index, buffer, buffer, buffer)
  }} else {{
    %no_res = scalar.constant false : i1
{fallback}
  }}
""" + code[end:]
    proj.write_text(code, encoding="utf-8", newline="\n")
