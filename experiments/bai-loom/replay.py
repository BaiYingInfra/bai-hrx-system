"""Replay the recorded local image requests and compare the decoded PNG files."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import statistics
import time
import urllib.request

from PIL import Image


def replay(sample, directory, client, port):
    body = sample["request"]
    output = directory / Path(sample["filename"]).name
    if output.exists():
        raise FileExistsError(output)
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/images/generations",
        json.dumps(body, ensure_ascii=False).encode(), {"Content-Type": "application/json"})
    start = time.perf_counter()
    with client.open(request, timeout=180) as response:
        raw = response.read()
    http = time.perf_counter() - start
    png = base64.b64decode(json.loads(raw)["data"][0]["b64_json"], validate=True)
    with Image.open(io.BytesIO(png)) as image:
        image.load()
        if (image.format != "PNG" or image.mode != "RGBA"
                or image.size != tuple(map(int, body["size"].split("x")))):
            raise ValueError((image.format, image.mode, image.size))
    with output.open("xb") as stream:
        stream.write(png)
    seconds = time.perf_counter() - start
    digest = hashlib.sha256(png).hexdigest()
    result = dict(filename=output.name, request=body, seconds=seconds, http=http,
                  sha256=digest, matches_baseline=digest == sample["sha256"])
    with (directory / "results.jsonl").open("a", encoding="utf-8") as stream:
        print(json.dumps(result, ensure_ascii=False), file=stream)
    print(output.name, round(seconds, 4), digest, flush=True)
    if not result["matches_baseline"]:
        raise ValueError(f"PNG mismatch for {output.name}")
    return seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("phase", choices=("smoke", "first", "warm", "long", "sizes"))
    parser.add_argument("--port", type=int, default=18327)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    baseline = Path(__file__).with_name("sizes-control.jsonl" if args.phase == "sizes" else "baseline.jsonl")
    samples = [json.loads(line) for line in baseline.read_bytes().splitlines()]
    if args.phase == "sizes":
        selected = samples
    elif args.phase == "long":
        control = Path(__file__).with_name("text128.jsonl")
        selected = [json.loads(control.read_bytes().splitlines()[-1])]
        if selected[0]["filename"] != "07-long-1280x720.png":
            raise ValueError("missing full-length prompt reference")
    else:
        selected = {"smoke": samples[:1], "first": samples[1:2], "warm": samples[2:]}[args.phase]
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    times = [replay(row, args.output, client, args.port) for row in selected]
    if args.phase == "warm":
        print("n", len(times), "mean", statistics.mean(times), "median", statistics.median(times))


if __name__ == "__main__":
    main()
