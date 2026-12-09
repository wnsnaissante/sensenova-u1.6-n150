"""Merge a LoRA adapter into a SenseNova checkpoint one safetensors shard at a time."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file

from sensenova_u16.weights import CheckpointIndex, LoRAMerger, resolve_checkpoint_dir


CHECKPOINT_FILES = (
    "model.safetensors.index.json", "config.json", "tokenizer_config.json", "tokenizer.json",
    "vocab.json", "merges.txt", "added_tokens.json", "special_tokens_map.json",
)


def _merge_shard(source: Path, destination: Path, keys: list[str], merger: LoRAMerger) -> None:
    with safe_open(source, framework="pt", device="cpu") as shard:
        tensors = {key: shard.get_tensor(key) for key in shard.keys()}
        for key in keys:
            tensors[key] = merger.merge_into_weight(key, tensors[key])
        save_file(tensors, destination, metadata=shard.metadata())


def _reuse_file(source: Path, destination: Path, *, copy: bool) -> None:
    if copy:
        shutil.copy2(source, destination)
    else:
        destination.symlink_to(source.resolve(strict=True))


def merge_checkpoint(
    model: str, lora: Path, scale: float, output: Path, *, copy_unmodified: bool,
) -> None:
    start = perf_counter()
    source = resolve_checkpoint_dir(model, download=True).resolve()
    if not source.is_dir():
        raise ValueError(f"expected a checkpoint directory, got {source}")
    lora = lora.expanduser().absolute()
    output = output.expanduser().resolve()
    if output == source or (output.exists() and (not output.is_dir() or any(output.iterdir()))):
        raise ValueError(f"output must be a new or empty directory: {output}")

    merger = LoRAMerger(lora, scale=scale)
    shards: dict[Path, list[str]] = {}
    with CheckpointIndex(source) as index:
        for key in index.keys():
            keys = shards.setdefault(Path(index.shard_for_key(key)), [])
            if merger.targets_weight(key):
                keys.append(key)

    modified_shards = []
    symlinked_shards = []
    output.parent.mkdir(parents=True, exist_ok=True)
    # Publish the checkpoint only after every shard and auxiliary file is ready.
    with TemporaryDirectory(prefix=".merge-lora-", dir=output.parent) as temporary:
        staging = Path(temporary) / "checkpoint"
        staging.mkdir()
        for shard, keys in sorted(shards.items()):
            destination = staging / shard
            destination.parent.mkdir(parents=True, exist_ok=True)
            if keys:
                _merge_shard(source / shard, destination, keys, merger)
                modified_shards.append(str(shard))
            else:
                _reuse_file(source / shard, destination, copy=copy_unmodified)
                if not copy_unmodified:
                    symlinked_shards.append(str(shard))

        for name in CHECKPOINT_FILES:
            if (source / name).is_file():
                _reuse_file(source / name, staging / name, copy=copy_unmodified)

        matched = len(merger.matched_targets)
        unmatched = sorted(merger.unmatched_targets)
        info = {
            "source_model": model,
            "lora_path": str(lora),
            "scale": scale,
            "matched_count": matched,
            "unmatched_count": len(unmatched),
            "modified_shards": modified_shards,
            "symlinked_shards": symlinked_shards,
        }
        with (staging / "lora_merge_info.json").open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(info, indent=2) + "\n")
        staging.rename(output)

    print(f"Merged {len(modified_shards)} of {len(shards)} shards in {perf_counter() - start:.2f} s.")
    print(f"LoRA targets matched {matched}, unmatched {len(unmatched)}.")
    if unmatched:
        print(f"Unmatched LoRA targets ({', '.join(unmatched)}).")
    print(f"Output checkpoint written to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local checkpoint directory or Hugging Face repo ID")
    parser.add_argument("--lora", required=True, type=Path, help="LoRA safetensors file")
    parser.add_argument("--scale", type=float, default=1.0, help="LoRA multiplier (default 1.0)")
    parser.add_argument("--output", required=True, type=Path, help="New or empty output directory")
    parser.add_argument("--copy-unmodified", action="store_true", help="Copy unchanged files instead of linking them")
    args = parser.parse_args()
    try:
        merge_checkpoint(args.model, args.lora, args.scale, args.output, copy_unmodified=args.copy_unmodified)
    except (OSError, SafetensorError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
