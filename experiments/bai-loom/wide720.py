"""Specialize the pinned Qwen image program for gfx1151 without changing weights."""
from pathlib import Path

ROWS = 80 * 45
PREFIX = ROWS // 256 * 256


def replace_once(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise ValueError(f"unexpected Qwen program at {old!r}")
    return source.replace(old, new)


def specialize(package: Path) -> None:
    # The caller verifies the complete source manifest before making a private copy.
    # 14 full 256-row tiles, then one guarded 64-row workgroup per output tile.
    tiled = package / "library/motif/tensor/linear_tiled.loom"
    source = tiled.read_text(encoding="utf-8")
    start = source.index("kernel.def target(@lt_rdna3_w32) @linear_64x64_bf16_rdna3(")
    tail = source[start:source.index("\n}", source.index("} launch(", start)) + 2]
    tail = replace_once(tail, "@linear_64x64_bf16_rdna3(", "@qwen_tail_720p(")
    tail = replace_once(tail, "%gx = index.div %rm, %c64", "%gx = index.constant 1")
    tail = replace_once(tail, "%row_origin = index.mul %wg_m, %c64",
                        f"%row_origin = index.constant {PREFIX}")
    # Keep full input and output views. The original row guards exclude rows >= 3600.
    tiled.write_text(source + "\n" + tail + "\n", encoding="utf-8", newline="\n")

    proj = package / "program/dit_projections.loom"
    code = proj.read_text(encoding="utf-8")
    declaration = """kernel.decl @qwen_tail_720p(%rows: index, %inputs: index, %outputs: index, %add_residual: i1) launch(%rows: index, %inputs: index, %outputs: index, %add_residual: i1, %input: buffer, %weight: buffer, %residual: buffer, %output: buffer)"""
    code = replace_once(code, "target.decl @device", "target.decl @device\n" + declaration)
    fallback = next(line for line in code.splitlines()
                    if "command.launch @cmd_linear_64x64_bf16[%rows, %inputs," in line)
    code = replace_once(code, fallback, f"""    %image_rows = index.constant {ROWS} : index
    %split = index.cmp eq, %rows, %image_rows : index
    scf.if %split {{
      %prefix = index.constant {PREFIX} : index
      command.launch @cmd_linear_256x128_bf16[%prefix, %inputs, %outputs](%input, %weight, %output) : [index, index, index](buffer, buffer, buffer)
      kernel.launch @qwen_tail_720p[%rows, %inputs, %outputs, %no_res](%rows, %inputs, %outputs, %no_res, %input, %weight, %input, %output) : [index, index, index, i1](index, index, index, i1, buffer, buffer, buffer, buffer)
    }} else {{
  {fallback}
    }}""")
    proj.write_text(code, encoding="utf-8", newline="\n")
