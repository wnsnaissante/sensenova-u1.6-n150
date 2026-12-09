"""Command-line inference with a local SenseNova-U1.6 checkpoint."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from . import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sensenova-u16", description=__doc__)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command")
    generate = commands.add_parser("generate", help="Generate an image or edit reference images.")
    understand = commands.add_parser("understand", help="Answer a question about text or images.")
    correct = commands.add_parser("self-correct", help="Generate, critique and revise an image.")
    for command in (generate, understand, correct):
        command.add_argument("--model", type=Path, required=True, help="Local checkpoint with tokenizer files.")
        command.add_argument("--prompt", required=True)
        command.add_argument("--device", choices=("tt:0", "cpu"), default="tt:0")
        command.add_argument("--quant", choices=("bfp8", "bfp4", "bf16"), default="bfp8")
        command.add_argument("--repeat-kv", action="store_true", help="Expand KV heads explicitly for SDPA.")
    for command in (generate, correct):
        command.add_argument("--height", type=int, default=1024)
        command.add_argument("--width", type=int, default=1024)
        command.add_argument("--steps", type=int, default=50)
        command.add_argument("--cfg", type=float, default=4.0)
        command.add_argument("--shift", type=float, default=3.0)
        command.add_argument("--seed", type=int, default=0)
        command.add_argument("--lora", type=Path)
        command.add_argument("--lora-scale", type=float, default=1.0)
        command.add_argument("--compile", action="store_true", help="Compile the denoiser with ktt_tt.")
        command.add_argument("--ref-image", action="append", type=Path, default=[], metavar="PATH")
    generate.add_argument("--output", type=Path, default=Path("output.png"))
    understand.add_argument("--image", action="append", type=Path, default=[], metavar="PATH")
    understand.add_argument("--max-new-tokens", type=int, default=256)
    understand.add_argument("--temperature", type=float, default=0.0, help="Zero selects greedy decoding.")
    understand.add_argument("--top-p", type=float, default=1.0)
    correct.add_argument("--max-passes", type=int, default=5, help="Maximum reviews after initial generation.")
    correct.add_argument("--output-dir", type=Path, default=Path("self-correction"))
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return

    from PIL import Image

    from .pipeline import GenerationRequest, SelfCorrectionPipeline, SenseNovaU16Pipeline, UnderstandingPipeline

    options = dict(model=args.model, device=args.device, quant=args.quant, repeat_kv=args.repeat_kv)
    images = []
    for path in (args.image if args.command == "understand" else args.ref_image):
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    if args.command == "understand":
        answer = UnderstandingPipeline(**options).understand(
            args.prompt, images, max_new_tokens=args.max_new_tokens,
            temperature=args.temperature, top_p=args.top_p,
        )
        print(answer)
        return

    request = GenerationRequest(
        args.prompt, reference_images=images, height=args.height, width=args.width,
        steps=args.steps, cfg_scale=args.cfg, shift=args.shift, seed=args.seed,
    )
    pipeline = SenseNovaU16Pipeline(**options, lora=args.lora, lora_scale=args.lora_scale,
                                    compile_denoiser=args.compile)
    if args.command == "generate":
        result = pipeline.generate(request)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result.image.save(args.output)
        print(args.output)
        return

    reviewed = SelfCorrectionPipeline(pipeline).run(request, max_passes=args.max_passes)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    history = []
    for entry in reviewed.passes:
        filename = f"pass-{entry.index}.png"
        entry.image.save(args.output_dir / filename)
        history.append(dict(image=filename, critique=entry.critique, correction=entry.correction))
    (args.output_dir / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2) + "\n",
                                                 encoding="utf-8")
    output = args.output_dir / "final.png"
    reviewed.image.save(output)
    print(output)


if __name__ == "__main__":
    main()
