"""Print checkpoint metadata as JSON using only Hub listings and JSON files."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath


REPOSITORIES = (
    "sensenova/SenseNova-U1.6-8B-MoT",
    "sensenova/SenseNova-U1.6-8B-MoT-LoRAs",
)
METADATA_FILES = {
    "config.json",
    "model.safetensors.index.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
}
CONFIG_FIELDS = {
    "architectures",
    "model_type",
    "depth",
    "dim",
    "d_model",
    "downsample_ratio",
    "max_position_embeddings",
    "n_embd",
    "n_head",
    "n_layer",
    "num_experts",
    "num_experts_per_tok",
}
DIMENSION_SUFFIXES = ("_layers", "_size", "_sizes", "_dim", "_channels", "_heads")
TOKENIZER_FIELDS = {
    "tokenizer_class",
    "model_max_length",
    "vocab_size",
    "bos_token",
    "eos_token",
    "image_token",
    "pad_token",
    "unk_token",
}
LAYER_MODULES = {"layer", "layers", "block", "blocks", "h"}


def summarize_config(config: dict) -> dict:
    summary = {}
    for key, value in config.items():
        field = key.removesuffix("_mot_gen")
        if field in CONFIG_FIELDS or field.endswith(DIMENSION_SUFFIXES):
            summary[key] = value
        elif isinstance(value, dict) and (nested := summarize_config(value)):
            summary[key] = nested
    return summary


def weight_group(modules: list[str]) -> str:
    if any("_mot_gen" in module for module in modules):
        return "_mot_gen"

    for group, prefixes in (
        ("vision", ("vision", "visual", "vit", "image_encoder")),
        ("rgb", ("rgb",)),
        ("lm_head", ("lm_head",)),
    ):
        if any(
            module == prefix or module.startswith(f"{prefix}_")
            for module in modules
            for prefix in prefixes
        ):
            return group

    language_modules = LAYER_MODULES | {"language_model", "text_model", "embed_tokens"}
    if modules[0] == "model" or language_modules.intersection(modules):
        return "understanding"
    return "other"


def summarize_weight_index(index: dict) -> dict:
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict):
        raise ValueError("expected a weight_map object")

    prefixes = defaultdict(Counter)
    layer_ids = defaultdict(lambda: defaultdict(set))
    for key in sorted(weight_map):
        modules = key.split(".")
        group = weight_group(modules)
        prefix = ".".join("*" if part.isdecimal() else part for part in modules[:-1])
        prefixes[group][prefix or key] += 1

        for position, module in enumerate(modules[:-1]):
            layer_id = modules[position + 1]
            if module in LAYER_MODULES and layer_id.isdecimal():
                stack = ".".join(modules[: position + 1])
                layer_ids[group][stack].add(int(layer_id))
                break

    return {
        "weight_key_count": len(weight_map),
        "shard_count": len(set(weight_map.values())),
        "total_size_bytes": index.get("metadata", {}).get("total_size"),
        "groups": {
            group: {
                "weight_key_count": counts.total(),
                "layer_counts": {
                    stack: len(ids) for stack, ids in layer_ids[group].items()
                },
                "top_prefixes": dict(counts.most_common(8)),
            }
            for group, counts in sorted(prefixes.items())
        },
    }


def summarize_file(path: str, filename: str) -> dict:
    with Path(path).open(encoding="utf-8") as stream:
        data = json.load(stream)
    if not isinstance(data, dict):
        raise ValueError("expected a JSON object")

    if filename == "config.json":
        return summarize_config(data)
    if filename == "model.safetensors.index.json":
        return summarize_weight_index(data)
    if filename == "tokenizer_config.json":
        summary = {key: data[key] for key in sorted(TOKENIZER_FIELDS & data.keys())}
        if isinstance(added_tokens := data.get("added_tokens_decoder"), dict):
            summary["added_token_count"] = len(added_tokens)
        return summary
    return data


def inspect_repository(api, download, repo_id: str) -> dict:
    files = sorted(api.list_repo_files(repo_id, repo_type="model"))
    metadata = {}
    found = set()
    for filename in files:
        basename = PurePosixPath(filename).name
        if basename in METADATA_FILES:
            path = download(repo_id=repo_id, filename=filename, repo_type="model")
            try:
                metadata[filename] = summarize_file(path, basename)
            except (OSError, ValueError) as error:
                raise ValueError(f"{repo_id}/{filename}: {error}") from error
            found.add(basename)

    return {
        "files": files,
        "metadata": metadata,
        "missing_metadata_files": sorted(METADATA_FILES - found),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()

    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.errors import HfHubHTTPError

    api = HfApi()
    try:
        summary = {
            repo: inspect_repository(api, hf_hub_download, repo) for repo in REPOSITORIES
        }
    except (HfHubHTTPError, OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
