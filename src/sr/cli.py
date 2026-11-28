#!/usr/bin/env python3
"""
sr - super-resolution CLI based on https://github.com/tonquer/sr-vulkan

Upscales images (JPG / PNG / BMP / WEBP / GIF / Animated WEBP / APNG) with
ncnn-vulkan models: waifu2x, realcugan, realesrgan, realsr.

Install runtime deps:
    pip install sr-vulkan
    pip install sr-vulkan-model-waifu2x     # model packs, pick what you need
    pip install sr-vulkan-model-realcugan
    pip install sr-vulkan-model-realesrgan
    pip install sr-vulkan-model-realsr

Build a standalone single-file executable (PyInstaller >= 5):
    pyinstaller --clean --noconfirm sr.spec     # -> dist/sr (Linux/macOS) / dist/sr.exe
    # or simply:  pyinstaller --onefile sr.py
    The sr_vulkan_model_* packages installed at build time are bundled
    automatically via their PyInstaller hooks; the exe is self-contained.
"""

import argparse
import os
import sys
import time
from typing import Any, NoReturn, cast

try:
    from sr_vulkan import sr_vulkan as sr
except ImportError:  # pragma: no cover
    sys.stderr.write(
        "sr: error: missing dependency 'sr-vulkan', install it with:\n"
        "    pip install sr-vulkan\n"
        "    pip install sr-vulkan-model-realcugan sr-vulkan-model-realesrgan\n"
        "    pip install sr-vulkan-model-waifu2x sr-vulkan-model-realsr\n"
    )
    sys.exit(1)


def _all_model_names() -> list[str]:
    """Model constant names, from sr_vulkan's enum when available."""
    try:
        from sr_vulkan.enum import AllModelNames
        return list(AllModelNames)
    except ImportError:
        return [n for n in dir(sr) if n.startswith("MODEL_")]


_ALL_MODEL_NAMES = _all_model_names()

__version__ = "0.1.0"
PROG = "sr"

# formats accepted by sr_vulkan's add(format=...)
EXPORT_FORMATS = {"jpg", "jpeg", "png", "bmp", "webp", "apng", "jxl"}

# model family -> pip package providing its .param/.bin files
FAMILY_PACKAGES = (
    ("WAIFU2X", "waifu2x"),
    ("REALCUGAN", "realcugan"),
    ("REALESRGAN", "realesrgan"),
    ("REALSR", "realsr"),
)


def log(msg):
    sys.stderr.write(f"[sr] {msg}\n")


def die(msg, hint=None) -> NoReturn:
    """Runtime error: print to stderr and exit(1). sr.stop() runs via finally."""
    sys.stderr.write(f"{PROG}: error: {msg}\n")
    if hint:
        sys.stderr.write(f"{PROG}: {hint}\n")
    sys.exit(1)


# --------------------------------------------------------------------------
# help rendering (clap-style, matches the documented usage verbatim)
# --------------------------------------------------------------------------
class ClapStyleParser(argparse.ArgumentParser):
    """argparse parser that prints clap-rs style usage/help text."""

    def error(self, message: str) -> NoReturn:
        # delegates to argparse's own error(); declared NoReturn so type
        # checkers know the flow terminates (model_const stays narrowed)
        super().error(message)

    def _invocation(self, action) -> str:
        if not action.option_strings:
            return action.metavar if isinstance(action.metavar, str) \
                else action.dest
        opts = list(action.option_strings)
        if len(opts) == 1:
            head = "    " + opts[0]  # align long-only flags under the long column
        else:
            head = f"{opts[0]}, {opts[1]}"
        if action.nargs != 0:
            meta = action.metavar if isinstance(action.metavar, str) \
                else action.dest.upper()
            head += f" <{meta}>"
        return head

    def format_usage(self):
        return f"Usage: {self.prog} [OPTIONS]\n"

    def format_help(self):
        rows = []
        for action in self._actions:
            if action.help is argparse.SUPPRESS:
                continue
            rows.append(("  " + self._invocation(action),
                         "" if action.help is None else action.help))
        width = max(len(left) for left, _ in rows)
        lines = [self.format_usage().rstrip("\n"), "Options:"]
        for left, help_text in rows:
            # keep the two-space gap even when help is empty (clap behaviour)
            lines.append(f"{left:<{width}}  {help_text}" if help_text
                         else f"{left:<{width}}  ")
        return "\n".join(lines) + "\n"


def build_parser():
    parser = ClapStyleParser(prog=PROG, add_help=False, allow_abbrev=False)
    parser.add_argument("-i", "--input", metavar="INPUT",
                        help="Input image file")
    parser.add_argument("-o", "--output", metavar="OUTPUT",
                        help="Output image file or directory")
    parser.add_argument("-s", "--scale", type=float, default=2.0, metavar="SCALE",
                        help="Scale factor (e.g. 2 for 2x upscaling) [default: 2.0]")
    parser.add_argument("-m", "--model", default="REALESRGAN_X4PLUS_UP4X", metavar="MODEL",
                        help="Model name (use --list-models to see available models) "
                             "[default: REALESRGAN_X4PLUS_UP4X]")
    parser.add_argument("--gpu-id", type=int, default=0, metavar="GPU_ID",
                        help="GPU ID to use (default: 0) [default: 0]")
    parser.add_argument("--cpu", action="store_true",
                        help="Use CPU instead of GPU")
    parser.add_argument("--web", action="store_true",
                        help="Start the web UI to browse images and queue jobs "
                             "in a browser (sr --web --help for its options)")
    parser.add_argument("--list-models", action="store_true",
                        help="List available models and exit")
    parser.add_argument("--model-path", metavar="MODEL_PATH",
                        help="")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="")
    parser.add_argument("-h", "--help", action="help",
                        help="Print help")
    parser.add_argument("-V", "--version", action="version",
                        version="%(prog)s " + __version__,
                        help="Print version")
    return parser


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def resolve_model(name):
    """'REALCUGAN_PRO_UP2X' / 'MODEL_REALCUGAN_PRO_UP2X' (case-insensitive)
    -> library constant name, or None."""
    target = name.strip().upper()
    if not target.startswith("MODEL_"):
        target = "MODEL_" + target
    for model in _ALL_MODEL_NAMES:
        if model.upper() == target:
            return model
    return None


def model_family(const_name):
    for prefix, family in FAMILY_PACKAGES:
        if const_name.startswith("MODEL_" + prefix):
            return family
    return None


def norm_format(ext):
    ext = (ext or "").lower().lstrip(".")
    return {"jpeg": "jpg"}.get(ext, ext)


def fmt_scale(scale):
    return f"{scale:f}".rstrip("0").rstrip(".")


def decide_output(input_path, output, scale):
    """Returns (output_path, output_format)."""
    in_ext = os.path.splitext(input_path)[1]
    in_fmt = norm_format(in_ext)
    fallback_ext = in_fmt if in_fmt in EXPORT_FORMATS else "png"
    stem = os.path.splitext(os.path.basename(input_path))[0]
    default_name = f"{stem}_up{fmt_scale(scale)}.{fallback_ext}"

    def to_file(path):
        ext = os.path.splitext(path)[1]
        fmt = norm_format(ext)
        if fmt not in EXPORT_FORMATS:
            die(f"unsupported output format '{ext}' (supported: jpg png bmp webp apng jxl)",
                "note: gif input can be exported as apng/webp instead")
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        return path, fmt

    # explicit file that already exists
    if output and os.path.isfile(output):
        return to_file(output)

    # no -o: sibling of the input file
    if not output:
        out_dir = os.path.dirname(os.path.abspath(input_path))
        return os.path.join(out_dir, default_name), fallback_ext

    # directory: existing dir, trailing separator, or no extension
    if output.endswith(("/", "\\")) or os.path.isdir(output) \
            or os.path.splitext(output)[1] == "":
        os.makedirs(output, exist_ok=True)
        return os.path.join(output, default_name), fallback_ext

    return to_file(output)


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def process(args: argparse.Namespace, parser: ClapStyleParser) -> int:
    verbose = args.verbose

    input_path = args.input
    if not os.path.isfile(input_path):
        die(f"input file not found: {input_path}")
    if os.path.getsize(input_path) == 0:
        die(f"input file is empty: {input_path}")
    if not args.scale > 0:
        parser.error("--scale must be > 0")

    model_const = resolve_model(args.model)
    if model_const is None:
        parser.error(f"invalid model '{args.model}' "
                     "(use --list-models to see available models)")
    if not hasattr(sr, model_const):
        die(f"model '{model_const}' is not available in this sr_vulkan build")

    out_path, out_fmt = decide_output(input_path, args.output, args.scale)
    family = model_family(model_const)

    if verbose:
        sr.setDebug(True)
        log(f"sr_vulkan lib version: {sr.getVersion()}")
        log(f"input: {input_path}")
        log(f"output: {out_path} (format: {out_fmt})")
        log(f"model: {model_const} | scale: {fmt_scale(args.scale)}")

    with open(input_path, "rb") as f:
        data = f.read()

    use_cpu = args.cpu
    try:
        sts = sr.init()
        gpu_infos = sr.getGpuInfo()
        if verbose:
            log(f"init code: {sts} | gpu list: {gpu_infos}")

        # no vulkan runtime / software (LLVM) vulkan -> CPU mode
        if sts < 0:
            use_cpu = True
            if not args.cpu:
                log("[warn] no usable Vulkan GPU, falling back to CPU mode")
        if gpu_infos and len(gpu_infos) == 1 and "LLVM" in gpu_infos[0]:
            use_cpu = True
            if not args.cpu:
                log("[warn] LLVM software Vulkan detected, falling back to CPU mode")

        if args.model_path:
            sr.setModelPath(args.model_path)
            if verbose:
                log(f"model path: {args.model_path}")

        if use_cpu:
            cpu_num = sr.getCpuCoreNum() or 1
            sts = sr.initSet(-1, cpu_num)
            if verbose:
                log(f"mode: CPU ({cpu_num} threads)")
        else:
            sts = sr.initSet(args.gpu_id)
            if verbose:
                log(f"mode: GPU {args.gpu_id}")
            if sts != 0:
                die(f"failed to initialise GPU {args.gpu_id} (available GPUs: {gpu_infos}); "
                    "try --cpu")
        if sts != 0:
            die(f"initSet failed, code {sts}")

        if use_cpu and model_const.startswith("MODEL_REALESRGAN"):
            log("[warn] REALESRGAN models do not support CPU mode; "
                "consider a REALCUGAN/WAIFU2X model")

        t0 = time.perf_counter()
        rc = sr.add(data, getattr(sr, model_const), 0, float(args.scale),
                    format=cast(Any, out_fmt))
        if rc <= 0:
            die(f"failed to enqueue upscaling task (code {rc}): {sr.getLastError()}")
        info = sr.load(0)
        elapsed = time.perf_counter() - t0

        if not info or not info[0]:
            err = sr.getLastError()
            hint = ("if the model files are missing, run: "
                    f"pip install sr-vulkan-model-{family}") if family else None
            die(f"upscaling failed{': ' + err if err else ''}", hint)

        new_data = info[0]
        with open(out_path, "wb") as f:
            f.write(new_data)

        if verbose:
            log(f"done in {elapsed:.2f}s, wrote {len(new_data)} bytes -> {out_path}")
    except KeyboardInterrupt:
        sys.stderr.write(f"\n{PROG}: interrupted\n")
        sys.exit(130)
    finally:
        sr.stop()

    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "--web":
        from sr.serve import run_server
        return run_server(argv[1:])

    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_models:
        try:
            for model in _ALL_MODEL_NAMES:
                print(model)
            sys.stdout.flush()
        except BrokenPipeError:
            devnull = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull, sys.stdout.fileno())
        return 0

    if not args.input:
        parser.print_help()
        return 0

    return process(args, parser)


if __name__ == "__main__":
    sys.exit(main())

