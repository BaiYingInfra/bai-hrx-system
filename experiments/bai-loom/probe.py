"""Check a pinned Qwen image package without running foreign code or loading weights."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "loom/py"))
from loom.model import ModelCard
from loom.model.lock import ModelLock


def accepts(rules, width, height, tokens):
    """Mirror the pinned qwen21.image_geometry_valid with model card bounds."""
    patches = (width // 16) * (height // 16)
    values = dict(width=width, height=height, text_tokens=tokens,
                  image_patches=patches, combined_sequence=patches + tokens)
    for key, n in values.items():
        rule = rules[key]
        if not rule.get("minimum", 0) <= n <= rule.get("maximum", n):
            return False
        if n % rule.get("multiple_of", 1):
            return False
    return True


def check_geometry(rules):
    # Compare card-derived checks against the program's integer conditions.
    n = 0
    for width in (48, 64, 80, 256, 720, 1024, 1280, 8192, 8208):
        for height in (48, 64, 80, 256, 719, 720, 721, 736, 1280, 8192):
            for text in (0, 15, 16, 128, 61936, 61952, 65520):
                patches = width // 16 * (height // 16)
                expected = (64 <= min(width, height) and max(width, height) <= 8192
                            and 16 <= text and patches >= 16 and patches + text <= 65536
                            and all(v % 16 == 0 for v in (width, height, text, patches)))
                if accepts(rules, width, height, text) != expected:
                    raise ValueError(f"geometry mismatch at {width}x{height}, text={text}")
                n += 1
    return n


def parse_size(value):
    if not re.fullmatch(r"[1-9][0-9]{0,3}x[1-9][0-9]{0,3}", value):
        raise argparse.ArgumentTypeError("use WIDTHxHEIGHT, e.g. 1280x736")
    width, height = map(int, value.split("x"))
    return width, height


def compile_image(root, tools, output, selection, tokens, wide=False, size=(1280, 720)):
    """Cross-compile the generation kernels, without opening a GPU device."""
    def tool(name):
        exe = name + (".exe" if sys.platform == "win32" else "")
        return (tools / name / exe).resolve(strict=True)

    width, height = size
    if not accepts(selection.service["constraints"], width, height, tokens):
        raise ValueError(f"unsupported geometry {width}x{height} with {tokens} text tokens")
    output.mkdir(parents=True, exist_ok=False)
    linked = (output / "image.loom").resolve()
    artifact = (output / "image.hsaco").resolve()
    report = (output / "compile.json").resolve()
    target = "--target=amdgpu:gfx1151"
    entry = "program/generate.loom"
    # Replace the package's standalone square defaults with serving dimensions.
    config = dict(image_tokens=(width // 16) * (height // 16), text_tokens=tokens, batch_items=1,
                  latent_height=height // 16, latent_width=width // 16)
    libraries = selection.document["programs"]["source"]["libraries"]
    subprocess.run([
        tool("loom-link"), "--mode=link", target, "--root=@generate_image",
        "--require-resolved-config=true", f"--output={linked}", entry,
        *(f"--config=qwen21.{k}={v}" for k, v in config.items()),
        *("--library=" + lib for lib in libraries if lib not in (entry, "program/config.loom")),
    ], cwd=root, check=True, timeout=60)
    ir = linked.read_text(encoding="utf-8")
    for key, value in config.items():
        if f"config.def @qwen21.{key} = {value} :" not in ir:
            raise ValueError(f"unresolved setting: {key}")
    names = re.findall(r"^kernel\.def[^\n]*?@([\w.-]+)\(", ir, re.M)
    if (len(names) != len(set(names)) or len(names) != 33
            or ("qwen_wide" in names) != wide):
        raise ValueError(f"unexpected kernel roots: {names}")
    subprocess.run([
        tool("loom-compile"), target, linked, f"--output={artifact}",
        "--compile-report=summary", f"--compile-report-output={report}",
        *("--root=@" + name for name in names),
    ], check=True, timeout=120)
    data = json.loads(report.read_bytes())
    if (data["status"]["code"] or data["target_key"] != "gfx1151"
            or data["target_family"] != "amdgpu"
            or {row["function"] for row in data["entries"]["rows"]} != set(names)
            or artifact.stat().st_size != data["artifact_size"]):
        raise ValueError("incomplete or unexpected AMD GPU artifact")
    return dict(target=data["target_key"], entries=len(names), config=config,
                spills=data["allocation"]["spill_count"], size=data["artifact_size"],
                sha256=sha256(artifact.read_bytes()).hexdigest())


def verify_sampling(interface, original, prepared):
    # The pinned program defines the schedule, all 32 blocks and the Euler loop.
    if interface["denoising_steps"] != 8:
        raise ValueError("the Qwen Turbo benchmark requires eight denoising steps")
    if prepared:
        for name in ("request", "dit_time", "dit_denoise", "dit_block"):
            rel = Path("program") / (name + ".loom")
            if (prepared / rel).read_bytes() != (original / rel).read_bytes():
                raise ValueError(f"sampling program changed: {rel}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path, help="model.json, lock and source programs")
    parser.add_argument("metadata", type=Path, help="checkpoint Hub revision JSON with blobs=true")
    parser.add_argument("--weights", type=Path, help="hash original Diffusers assets in place")
    parser.add_argument("--prepare", type=Path, help="new directory with links to verified weights")
    parser.add_argument("--size", type=parse_size, default="1280x720", metavar="WIDTHxHEIGHT",
                        help="geometry for the offline compile check, not a serving restriction")
    parser.add_argument("--wide", "--wide-720p", action="store_true",
                        help="specialize a separate gfx1151 package for DiT RoPE and multi-resolution projections")
    parser.add_argument("--blocked-activations", action="store_true",
                        help="write DiT image activations in 64-column blocks (implies --wide)")
    parser.add_argument("--compact-text", action="store_true",
                        help="experiment only: remove padding for short 720p prompts, no proven speedup")
    parser.add_argument("--tools", type=Path, help="CMake build's loom/src/loom/tools directory")
    parser.add_argument("--output", type=Path, help="new directory for linked IR, HSACO and report")
    args = parser.parse_args()
    if bool(args.tools) != bool(args.output):
        parser.error("--tools and --output must be supplied together")
    if args.prepare and not args.weights:
        parser.error("--prepare requires --weights")
    args.wide = args.wide or args.blocked_activations
    if args.wide and not (args.prepare and args.tools):
        parser.error("--wide requires --prepare, --tools and --output")
    if args.compact_text and not args.wide:
        parser.error("--compact-text requires --wide")
    if args.compact_text and args.size != (1280, 720):
        parser.error("--compact-text is a separate 1280x720 experiment")
    root = args.package
    card = (root / "model.json").read_bytes()
    lock = (root / "model.json.lock").read_bytes()
    if (sha256(card).hexdigest() != "fac50cd7871804360f1c6d6267c28e7b1f1388a58c79a0b9b65e6440c91d50cf"
            or sha256(lock).hexdigest() != "47304642c0de626f6162e398b1bae3f60ad9183c4e5705c2b8eb5d181903c5cb"):
        raise ValueError("unexpected model card or lock revision")
    selection = ModelCard.parse(card.decode()).select("image")
    assets = ModelLock.parse(lock.decode()).cover(selection)
    metadata = json.loads(args.metadata.read_bytes())
    origin = selection.document["origins"]["checkpoint"]
    if (metadata["id"], metadata["sha"]) != (origin["repository"], origin["revision"]):
        raise ValueError("wrong checkpoint revision")
    files = {entry["rfilename"]: entry for entry in metadata["siblings"]}
    for path, asset in assets.items():
        info = files[asset.origin.removeprefix("@checkpoint/")]
        if (info["size"], info["lfs"]["sha256"]) != (asset.size, asset.sha256):
            raise ValueError(f"Hub metadata mismatch for {path}")
        if args.weights:
            asset.verify(args.weights / asset.origin.removeprefix("@checkpoint/"))
    sources = sorted(selection.files.keys() - assets.keys())
    manifest = "".join(f"{p} {sha256((root / p).read_bytes()).hexdigest()}\n" for p in sources)
    if sha256(manifest.encode()).hexdigest() != "d6c23bafa5e2deaa325ffe694bec26d21e942ee4bf038058a56fbef46c89fda5":
        raise ValueError("unexpected source programs")
    rules = selection.service["constraints"]
    tokens = selection.settings["execution"]["text_tokens"]
    # Encoder MLP shares the activation kernel with the image DiT. The
    # pinned encoder has 16 extra rows and must stay on the short path.
    if args.wide:
        from wide720 import TILE
        if tokens + 16 >= TILE:
            raise ValueError("text and encoder rows must be below the projection tile size")
    width, height = args.size
    if not accepts(rules, width, height, tokens):
        parser.error(f"{width}x{height} rejected by model constraints")
    if args.prepare:
        args.prepare.mkdir(parents=True, exist_ok=False)
        for name in [*sources, "model.json", "model.json.lock"]:
            dest = args.prepare / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / name, dest)
        for name, asset in assets.items():
            dest = args.prepare / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            orig = args.weights / asset.origin.removeprefix("@checkpoint/")
            if sys.platform == "win32" and dest.resolve().drive.lower() == orig.resolve().drive.lower():
                dest.hardlink_to(orig.resolve(strict=True))
            else:
                dest.symlink_to(orig.resolve(strict=True))
            if not dest.samefile(orig):
                raise ValueError(f"wrong linked asset: {name}")
        root = args.prepare
    if args.wide:
        from wide720 import specialize
        specialize(root)
    if args.blocked_activations:
        from blocked720 import specialize_activations
        specialize_activations(root)
    compact_build = None
    if args.compact_text:
        from compact_text import SHORT, specialize_text
        if tokens != 128 or not accepts(rules, 1280, 720, SHORT):
            raise ValueError("unexpected text capacity")
        specialize_text(root)
        compact_build = compile_image(root, args.tools, args.output.with_name(args.output.name + "-short"),
                                      selection, SHORT, True)
    verify_sampling(selection.service["interface"], args.package, args.prepare)
    build = None
    if args.tools:
        build = compile_image(root, args.tools, args.output, selection, tokens, args.wide, args.size)
    print(json.dumps({
        "model": selection.model_id, "revision": metadata["sha"], "variant": selection.variant,
        "interface": selection.service["interface"], "program_files": len(sources),
        "asset_identities": len(assets), "bytes": sum(a.size for a in assets.values()),
        "geometry_cases": check_geometry(rules), "text_tokens": tokens,
        f"{width}x{height}": True,
        **({"short_prompt_compile": compact_build} if compact_build else {}),
        "wide": args.wide, "blocked_activations": args.blocked_activations,
        "offline_compile": build,
        "local_assets_verified": bool(args.weights), "inference_run": False,
    }, indent=2))


if __name__ == "__main__":
    main()
