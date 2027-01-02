import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import record


TESTS = Path(__file__).resolve().parents[1] / "tests"
CASES = ("attention attention_bench attention_memory attention_projection block block_ple delta draft experts "
         "graphs hyper hyper_prompt hyper_sigmoid linear loading pages primitives router sampling verify "
         "vision vision_fused vision_model vision_rgb").split()
HOPPER_CASES = ("batch_tiles contract decode_gdn dense draft experts graphs h20_batch_projection h20_prompt_gemm "
                "h20_shared_batch heads history index links loading official "
                "official_router packed_attention packed_gdn packed_projection pages prompt prompt_links "
                "prompt_project route row_choice row_prompt row_warp spec_head_round verify verify4_grouped "
                "verify_attention verify_batch_attention verify_commit verify_draft verify_exchange verify_gdn "
                "verify_indexed verify_out verify_pipeline verify_prefill verify_qkv verify_split vision windows").split()
DATA_START = 2 << 20
ARGS = {
    "attention_bench": ("1x1x4096 16x1x32768 1x8x4096 1x8x8192 1x8x16384 1x8x131072 1x8x1000053 "
                        "1x2048x8192 1x2048x32768 1x2048x131072 1x2048x262144 1x2048x524288 1x2048x1000053"),
    "hyper": "1 2 3 4 7 8 9 15 16 17 23 24 31 32",
    "hyper_prompt": ("33 48 49 64 65 96 127 128 129 192 193 256 257 512 1024 1792 1793 2047 2048 "
                     "2304 2305 3072 3073 4095 4096 4608 4609 7423 7424 8191 8192"),
}


def image_index(image, metadata, hopper):
    magic = b"PRCH8F01" if hopper else b"PRCA8I01"
    with image.open("rb") as f:
        prefix = f.read(48)
        size = int.from_bytes(prefix[8:16], "little")
        if prefix[:8] != magic or not 0 < size <= DATA_START - 48:
            raise ValueError("invalid image for the selected device")
        header = f.read(size)
        if len(header) != size or hashlib.sha256(header).digest() != prefix[16:]:
            raise ValueError("packed image header checksum mismatch")
    tensors = json.loads(header)["tensors"]
    metadata.write_text("".join(f"{name} {t['offset']} {t['bytes']}\n"
                                for name, t in tensors.items() if name.startswith("model.visual.")))
    return tensors["model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight"]["offset"]


def build(source, binary, output, hopper):
    # Match build_cuda.rs. The sm_90a shorthand also generates a generic
    # compute_90 target on CUDA 13, which cannot assemble Hopper WGMMA.
    target = "-gencode=arch=compute_90a,code=sm_90a" if hopper else "-arch=sm_80"
    name = source.stem
    command = ["nvcc", target, "-O3", "-std=c++17", "-lineinfo", "-Xptxas=-v",
               "-Xcompiler=-march=native", str(source), "-o", str(binary)]
    if hopper or name in {"attention_projection", "draft", "hyper_prompt", "loading"} or name.startswith("vision"):
        command.append("-lcublas")
    if hopper:
        command.append("-lcublasLt")
    if hopper or name in {"pages", "verify"}:
        command.append("-lcuda")
    with (output / "builds" / f"{name}.log").open("w") as log:
        print(*command, file=log, flush=True)
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
        with (output / "profiles" / f"{name}.sass").open("w") as sass:
            subprocess.run(["cuobjdump", "-sass", str(binary)], check=True, stdout=sass, stderr=log)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path, help="New directory for build logs, disassembly and test results")
    parser.add_argument("--hopper", action="store_true", help="Run the H100 tests instead of the A100 tests")
    parser.add_argument("--image", type=Path, help="Packed .a8 or .h8 file for vision and upload checks")
    parser.add_argument("--rgb", type=Path, help="A100_RGB_REFERENCE file from the Rust resize test")
    args = parser.parse_args(argv)
    if args.hopper and args.rgb:
        parser.error("--rgb is only used by the A100 fixture")
    if args.rgb and (not args.rgb.is_file() or not args.rgb.stat().st_size):
        parser.error("expected a nonempty RGB reference file")
    args.out.mkdir(parents=True)
    (args.out / "builds").mkdir()
    (args.out / "profiles").mkdir()
    failed = []

    def run(name, command):
        if record.measure(args.out / "runs" / name, command):
            failed.append(name)

    with tempfile.TemporaryDirectory() as folder:
        metadata = Path(folder) / "vision.txt"
        if args.image:
            hot = image_index(args.image, metadata, args.hopper)
        sources = TESTS.parents[1] / "perence-h100" / "tests" if args.hopper else TESTS
        vision = "vision" if args.hopper else "vision_model"
        for name in HOPPER_CASES if args.hopper else CASES:
            if name == vision and not args.image:
                print(f"Skipping {vision} and loading_image without --image")
                continue
            binary = Path(folder) / name
            build(sources / f"{name}.cu", binary, args.out, args.hopper)
            command = [str(binary)]
            if not args.hopper:
                command.extend(ARGS.get(name, "").split())
            if name == "experts":
                command = ["env", "-u", "EXPERTS_COUNTS", "-u", "EXPERTS_POOL", "-u", "EXPERTS_AB", *command]
            if name in {vision, "vision_rgb"}:
                feed = args.rgb or "/dev/null"
                if name == vision:
                    feed = metadata
                    command.append(str(args.image))
                command = ["sh", "-c", 'exec "$@" < "$0"', str(feed), *command]
            run(name, command)
            if name == "loading" and args.image:
                run("loading_image", [str(binary), str(args.image), str(hot), str(DATA_START)])
    if failed:
        raise SystemExit("Failed CUDA tests " + ", ".join(failed))


if __name__ == "__main__":
    main()
