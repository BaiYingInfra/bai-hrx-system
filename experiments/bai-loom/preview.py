"""Create a separate Qwen Image 2.1 Turbo package with per-step x0 feedback."""
import argparse
from pathlib import Path
import shutil


def enable_frames(program: Path) -> None:
    # Only transform the pinned program shape. Keep the original Euler update,
    # schedule and final VAE call on the sampling path.
    sources = {name: (program / f"{name}.loom").read_text(encoding="utf8")
               for name in ("sample", "dit_denoise", "dit_time", "prepare",
                            "control", "geometry", "generate")}

    def replace(name, before, after):
        if sources[name].count(before) != 1:
            raise ValueError(f"unexpected {name}.loom source near {before!r}")
        sources[name] = sources[name].replace(before, after)

    signature = "%prefix_mask: buffer, %output: buffer)"
    extra = "%prefix_mask: buffer, %output: buffer, %rgba: buffer)"
    replace("sample", signature + "\ncommand.decl", extra + "\ncommand.decl")
    replace("dit_denoise", signature + " {", extra + " {")
    replace("sample", "%prefix_mask, %latent) : (buffer,",
            "%prefix_mask, %latent, %output) : (buffer, buffer,")

    # For flow matching x0 = x_t - sigma_t * velocity. Reuse the pinned
    # vector layout and bounds checks, with the first eight (nonzero) sigmas.
    time = sources["dit_time"]
    start = time.index("kernel.def @dit_euler_step")
    end = time.index("\n  kernel.return\n}", start) + len("\n  kernel.return\n}")
    kernel = time[start:end]
    if kernel.count("vector.addf %lf, %upd") != 1:
        raise ValueError("unexpected Euler kernel")
    sources["dit_time"] += "\n" + kernel.replace("@dit_euler_step", "@preview_x0").replace(
        "vector.addf %lf, %upd", "vector.subf %lf, %upd") + "\n"
    decl = next(line for line in sources["dit_denoise"].splitlines()
                if line.startswith("kernel.decl @dit_euler_step"))
    replace("dit_denoise", decl, decl + "\n" + decl.replace("@dit_euler_step", "@preview_x0"))
    replace("dit_denoise", "  }\n  command.return", """    %preview = index.cmp ult, %step, %c7 : index
    scf.if %preview {
      kernel.launch @preview_x0[%lat_elems, %step](%lat_elems, %step, %sigmas, %pred, %in_lat, %rgba) : [index, index](index, index, buffer, buffer, buffer, buffer)
    }
  }
  command.return""")
    replace("prepare", "%batch_units = scalar.constant 8", "%batch_units = scalar.constant 1")
    replace("control", "    scf.yield %next : i32", """    %slot = scalar.constant 0 : i32
    %origin = scalar.constant 0 : i64
    %ratio = scalar.constant 8 : i64
    %length = scalar.divui %output_bytes, %ratio : i64
    %frame = func.call @feedback(%slot, %rgba, %origin, %length) : (i32, hal.buffer, i64, i64) -> (i64)
    scf.yield %next : i32""")
    root = "qwen21_generate_x0"
    replace("geometry", "// generate_image\n", f"// {root}\n")
    replace("geometry", "generate_image".encode().hex(), root.encode().hex())
    replace("generate", "@generate_image(", f"@{root}(")
    for name, text in sources.items():
        (program / f"{name}.loom").write_text(text, encoding="utf8", newline="\n")


def prepare(source: Path, output: Path) -> None:
    if source.resolve() in output.resolve().parents:
        raise ValueError("preview package must be outside the source package")
    output.mkdir()
    for name in ("model.json", "model.json.lock"):
        shutil.copyfile(source / name, output / name)
    for name in ("library", "program"):
        shutil.copytree(source / name, output / name)
    enable_frames(output / "program")
    # Read-only model assets stay on the same volume. Programs are independent.
    (output / "tokenizer.json").hardlink_to(source / "tokenizer.json")
    (output / "parameter").mkdir()
    for weight in (source / "parameter").iterdir():
        (output / "parameter" / weight.name).hardlink_to(weight)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="verified, prepared model directory")
    parser.add_argument("output", type=Path, help="new directory on the same volume")
    args = parser.parse_args()
    prepare(args.source, args.output)
