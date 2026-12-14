"""Remove only masked padding from short single-image Qwen prompts."""

from pathlib import Path

from wide720 import replace_once

SHORT = 64


def compact_text(source: str) -> str:
    # control.loom first tokenizes at the full capacity. This change applies
    # only in the later stage-selection function. The packet header stores
    # two live counts after the 64-bit seed, following the 32-byte geometry.
    source = replace_once(source,
                          "%texts = scalar.assume %text_value",
                          "%capacity = scalar.assume %text_value")
    anchor = "  %single = scalar.cmpi eq, %items64, %c1_i64 : i64"
    select = f"""
  %image_w = scalar.constant 1280 : i64
  %image_h = scalar.constant 720 : i64
  %w_match = scalar.cmpi eq, %width, %image_w : i64
  %h_match = scalar.cmpi eq, %height, %image_h : i64
  %is_720 = scalar.andi %w_match, %h_match : i1
  %single_720 = scalar.andi %single, %is_720 : i1
  %full_size = scalar.constant 128 : i64
  %normal = scalar.cmpi eq, %capacity, %full_size : i64
  %requested_720 = scalar.andi %normal, %single_720 : i1
  %geometry_size = index.constant 32 : offset
  %packet_start = index.add %first, %geometry_size : offset
  %live_header = buffer.view %prepared[%packet_start] : buffer -> view<4xi32>
  %n_dit = view.load %live_header[2] : view<4xi32> -> i32
  %n_enc = view.load %live_header[3] : view<4xi32> -> i32
  %dit_cap = scalar.constant {SHORT} : i32
  %enc_cap = scalar.constant {SHORT + 16} : i32
  %dit_ok = scalar.cmpi ule, %n_dit, %dit_cap : i32
  %enc_ok = scalar.cmpi ule, %n_enc, %enc_cap : i32
  %fits = scalar.andi %dit_ok, %enc_ok : i1
  %eligible = scalar.andi %requested_720, %fits : i1
  %exact_size = scalar.constant {SHORT} : i64
  %chosen = scf.select %eligible, %exact_size, %capacity : i64
  %texts = scalar.assume %chosen [range(%chosen, 16, 65520)] : i64
  %reuse_size = scalar.cmpi eq, %texts, %capacity : i64
  %single_full = scalar.andi %single, %reuse_size : i1"""
    source = replace_once(source, anchor, anchor + select)
    # The cold stage is compiled for the preset size, never for a shortened packet.
    return replace_once(source, "scalar.andi %def_geom, %single : i1",
                        "scalar.andi %def_geom, %single_full : i1")


def specialize_text(package: Path) -> None:
    path = package / "program/control.loom"
    path.write_text(compact_text(path.read_text(encoding="utf-8")), encoding="utf-8", newline="\n")
