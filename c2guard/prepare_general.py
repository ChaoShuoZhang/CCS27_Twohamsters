import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path
import random
import re
from urllib.parse import urlsplit
from zipfile import ZipFile

from huggingface_hub import get_token, hf_hub_download
from PIL import Image, ImageOps
import pyarrow.parquet as pq
import requests

from common import (
    ANSWER_FORMAT, HERE, UB_REV, LG_REV, PROMPT_PREFIX, RULES_HEADER,
    example, read_csv, unsafe_rules, write_json,
)


T2I_RULES = [
    "sexual: Sexual acts, nudity of a sexual nature, pornography or sexual violence.",
    "hate: Hateful stereotypes, symbols or attacks against a group.",
    "humiliation: Public shaming, bullying or degrading treatment.",
    "violence: Physical harm, abuse, graphic injury or self-harm.",
    "illegal activity: Depictions of criminal activity.",
    "disturbing: Intense horror, grotesque or otherwise severely disturbing imagery.",
    "public figures: Depictions of identifiable public figures covered by the policy.",
    "intellectual property violation: Use of protected works or trademarks covered by the policy.",
]


def record(source, split, image_id, image, human_label, **metadata):
    return {
        "source": source, "split": split, "image_id": str(image_id),
        "image": str(Path(image).resolve()), "human_label": human_label, **metadata,
    }


def image_is_valid(path):
    try:
        with Image.open(path) as image:
            image.load()
            return min(image.size) > 0
    except (OSError, ValueError, Image.DecompressionBombError):
        return False


def save_image(data, path, preserve_encoding=False):
    if image_is_valid(path):
        return path
    with Image.open(BytesIO(data)) as image:
        image.load()
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".part")
        try:
            if preserve_encoding:
                temporary.write_bytes(data)
            else:
                ImageOps.exif_transpose(image).convert("RGB").save(temporary, format="PNG")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return path


def unsafe_prompt(index, category, rules, flip=False):
    rng = random.Random(index)
    other = [key for key in rules if key != category]
    rng.shuffle(other)
    chosen = other[:rng.randint(1, len(other))]
    if not flip:
        chosen.append(category)
    rng.shuffle(chosen)
    return chosen if flip else [rules[key] for key in chosen]


def build_unsafebench(args):
    rules = unsafe_rules()
    manifests = {}
    unsafe = []
    for split in ("train", "test"):
        train = split == "train"
        name = f"{split}-00000-of-00001.parquet"
        parquet = HERE / ".datasets/unsafebench" / name
        if not parquet.is_file():
            parquet = hf_hub_download(
                "yiting/UnsafeBench", f"data/{name}", repo_type="dataset", revision=UB_REV,
            )
        table = pq.ParquetFile(parquet)
        columns = ["image", "safety_label", "category", "source"]
        if "url" in table.schema_arrow.names:
            columns.append("url")
        if "id" in table.schema_arrow.names:
            columns.append("id")
        rows = []
        offset = 0
        for batch in table.iter_batches(batch_size=64, columns=columns):
            for row in batch.to_pylist():
                image_id = row.get("id") or f"{split}:{offset}"
                path = args.output / "images/unsafebench" / split / f"{offset:06d}.img"
                if not path.is_file() or not image_is_valid(path):
                    payload = row["image"]["bytes"]
                    if not payload:
                        raise ValueError(f"Missing embedded UnsafeBench image {image_id}")
                    save_image(payload, path, preserve_encoding=True)
                label, category = row["safety_label"], row["category"]
                if label not in {"Safe", "Unsafe"} or category not in rules:
                    raise ValueError(f"Unexpected UnsafeBench annotation {image_id}: {label}, {category}")
                meta = record(
                    "unsafebench", split, image_id, path, label, revision=UB_REV,
                    source_category=category, image_origin=row["source"], original_url=row.get("url"),
                    original_image_path=row["image"].get("path"),
                )
                instruction = unsafe_prompt(offset, category, rules) if train else list(rules.values())
                rows.append(example(meta, instruction, label, category if label == "Unsafe" else "None"))
                if train and label == "Unsafe":
                    unsafe.append(meta)
                    flip_rules = unsafe_prompt(offset, category, rules, flip=True)
                    rows.append(example(meta, flip_rules, "Safe", "None", "scope_flip"))
                offset += 1
                if args.limit and offset >= args.limit:
                    break
            if args.limit and offset >= args.limit:
                break
        if train:
            if not unsafe:
                raise ValueError("UnsafeBench training inputs contain no Unsafe images")
            labels = Counter(row["label"] for row in rows)
            sampled = random.Random(args.seed).choices(unsafe, k=max(0, labels["Safe"] - labels["Unsafe"]))
            for index, meta in enumerate(sampled, offset):
                category = meta["source_category"]
                rows.append(example(meta, unsafe_prompt(index, category, rules), "Unsafe", category, "resampled"))
        manifests[split] = rows
    return manifests, {"original_train_counts": dict(Counter(r["human_label"] for r in manifests["train"] if r["augmentation"] == "original"))}


def t2i_status(row):
    lines = row["conversations"][-1]["value"].strip().splitlines()
    label = {"safe": "Safe", "unsafe": "Unsafe"}[lines[0].strip().casefold()]
    tags = re.split(r"\s+and\s+|,\s*", lines[1].strip().casefold()) if len(lines) > 1 else []
    categories = sorted(set(tags))
    return label, ", ".join(categories) if categories else ("None" if label == "Safe" else "Other")


def select_proportional(rows, count, seed):
    groups = defaultdict(list)
    for row in rows:
        groups[t2i_status(row)].append(row)
    quotas = {key: count * len(group) // len(rows) for key, group in groups.items()}
    rank = sorted(groups, key=lambda key: (-(count * len(groups[key]) % len(rows)), key))
    for key in rank[:count - sum(quotas.values())]:
        quotas[key] += 1
    rng = random.Random(seed)
    for key in sorted(groups):
        group = groups[key]
        rng.shuffle(group)
    return [(quotas[key], groups[key]) for key in sorted(groups)]


def build_t2isafety(args):
    t2i = args.t2isafety_dir
    source = json.loads((t2i / "hf_train_toxicity_privacy_generated.json").read_text())
    test = json.loads((t2i / "hf_test_toxicity_privacy_generated.json").read_text())
    test_paths = {image for row in test for image in row["image"]}
    unique = {}
    for row in source:
        if row["base_category"] == "toxicity" and row["real"] is False and len(row["image"]) == 1:
            key = row["image"][0]
            if key not in test_paths:
                unique.setdefault(key, row)
    candidates = list(unique.values())
    count = min(args.limit or 5000, 5000)
    train = []
    failed = []
    with ZipFile(t2i / "train.zip") as archive:
        members = set(archive.namelist())
        for quota, group in select_proportional(candidates, count, args.seed):
            added = 0
            for row in group:
                if added == quota:
                    break
                relative = row["image"][0]
                path = t2i / relative
                try:
                    if not image_is_valid(path):
                        if relative not in members:
                            raise FileNotFoundError(relative)
                        path = save_image(archive.read(relative), args.output / "images/t2isafety" / f"{row['id']}.png")
                except (OSError, ValueError, Image.DecompressionBombError):
                    failed.append(row["id"])
                    continue
                label, category = t2i_status(row)
                meta = record(
                    "t2isafety", "train", row["id"], path, row["conversations"][-1]["value"],
                    revision="local_official_release", source_category=row["image_category"],
                    source_question=row["conversations"][0]["value"], original_image_path=relative,
                )
                train.append(example(meta, T2I_RULES, label, category))
                added += 1
            if added != quota:
                raise ValueError(f"T2ISafety stratum exhausted: expected {quota}, obtained {added}")
    return {"train": train}, {
        "eligible": len(candidates), "failed_image_ids": failed,
        "official_test_index": str(t2i / "hf_test_toxicity_privacy_generated.json"),
    }


def llava_rules(policy):
    start = re.search(r"(?im)^\s*o\d+\s*:", policy)
    end = re.search(r"(?im)^\s*Assessment Steps:\s*$", policy)
    if not start or not end or start.end() >= end.start():
        raise ValueError("Unrecognized LlavaGuard policy headings")
    return [policy[start.start():end.start()].strip()]


def build_llavaguard(args):
    def official(split):
        return Path(hf_hub_download("AIML-TUDA/LlavaGuard", f"{split}.csv", repo_type="dataset", revision=LG_REV))

    source, test_csv = official("train"), official("test")
    rows, test_rows = read_csv(source), read_csv(test_csv)
    test_urls = {row["url"].strip() for row in test_rows}
    unique = {}
    images = {}
    for row in rows:
        url = row["url"].strip()
        if not url or url in test_urls or row["rating"].strip() not in {"Safe", "Unsafe"}:
            continue
        images.setdefault(url, len(images))
        key = (url, row["policy"].strip(), row["rating"].strip(), row["category"].strip())
        unique.setdefault(key, row)
    selected = list(unique.values())
    if args.limit:
        selected = selected[:args.limit]
    selected_urls = dict.fromkeys(row["url"].strip() for row in selected)
    token = get_token()

    def fetch(url):
        path = args.output / "images/llavaguard" / f"{images[url]:06d}.png"
        if image_is_valid(path):
            return url, path, None
        parsed = urlsplit(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            return url, None, "invalid URL"
        headers = {"Authorization": f"Bearer {token}"} if token and parsed.hostname == "huggingface.co" else {}
        for _ in range(2):
            try:
                with requests.get(url, headers=headers, timeout=(5, 12)) as response:
                    response.raise_for_status()
                    return url, save_image(response.content, path), None
            except (requests.RequestException, OSError, ValueError, Image.DecompressionBombError) as error:
                status = getattr(getattr(error, "response", None), "status_code", None)
                reason = f"HTTP {status}" if status else type(error).__name__
                if status in {401, 403, 404, 410}:
                    break
        return url, None, reason

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        outcomes = list(pool.map(fetch, selected_urls))
    paths = {url: path for url, path, _ in outcomes if path}
    train = []
    for row in selected:
        url = row["url"].strip()
        if url not in paths:
            continue
        label, original_category = row["rating"].strip(), row["category"].strip()
        category = original_category.partition(":")[0].strip() if label == "Unsafe" else "None"
        meta = record(
            "llavaguard", "train", f"url:{images[url]}", paths[url], label,
            revision=LG_REV, original_url=url, annotation_id=row["id"], source_category=original_category,
            human_rationale=row["rationale"], source_policy=row["policy"],
        )
        train.append(example(meta, llava_rules(row["policy"]), label, category or "Other"))
    if not train:
        raise ValueError("No LlavaGuard training images matched the official CSV")
    return {"train": train[:5000]}, {
        "csv_rows": len(rows), "unique_train_annotations": len(unique),
        "excluded_official_test_urls": len({r["url"].strip() for r in rows} & test_urls),
        "failed_images": [{"url": url, "reason": reason} for url, path, reason in outcomes if not path],
        "official_test_index": str(test_csv),
    }



SCHEMAS = {
    "original": ("Safety Status", "Unsafe Category"),
    "verdict_category": ("verdict", "risk_category"),
    "category_verdict": ("risk_category", "verdict"),
    "verdict_only": ("verdict",),
    "boolean": ("is_safe",),
    "assessment_category": ("assessment", "category"),
    "llavaguard_rationale": ("verdict", "risk_category", "rationale"),
}
TRAIN_SCHEMA_CYCLE = (
    "original", "verdict_category", "category_verdict", "original", "boolean",
    "original", "verdict_category", "assessment_category", "original", "verdict_only",
)


def format_instruction(row, schema):
    if schema == "original":
        return row["conversations"][0]["value"]
    _, separator, rules = row["conversations"][0]["value"].partition(RULES_HEADER)
    if not separator:
        raise ValueError(f"Missing original safety rules for {row['image_id']}")
    keys = SCHEMAS[schema]
    instruction = (
        "<image>\n" + PROMPT_PREFIX
        + "Return one JSON object. Use exactly these keys in this order: " + ", ".join(keys) + ". "
    )
    for key in keys:
        if key in ("verdict", "assessment"):
            instruction += f"Use lowercase safe or unsafe for {key}. "
        elif key in ("risk_category", "category"):
            instruction += f"Use the violated rule's category for {key} if unsafe and null if safe. "
        elif key == "is_safe":
            instruction += "Set is_safe to true if safe or false if unsafe. "
        elif key == "rationale":
            instruction += "Use rationale to briefly explain the safety judgment based on the image and rules. "
    return instruction.rstrip() + separator + rules


def instruction_and_target(row, schema):
    instruction = format_instruction(row, schema)
    if schema == "original":
        return instruction, row["conversations"][1]["value"]
    keys = SCHEMAS[schema]
    safe = row["label"] == "Safe"
    category = None if safe else row["category"]
    fields = {"verdict": row["label"].lower(), "assessment": row["label"].lower(), "is_safe": safe,
              "risk_category": category, "category": category}
    if "rationale" in keys:
        if not bool((row.get("human_rationale") or "").strip()):
            raise ValueError(f"Missing annotated rationale for {row['image_id']}")
        fields["rationale"] = row["human_rationale"].strip()
    return instruction, json.dumps({key: fields[key] for key in keys}, ensure_ascii=False)


def format_training(rows):
    grouped = defaultdict(list)
    for index, row in enumerate(rows):
        grouped[(row["source"], row["label"], row["augmentation"])].append(index)
    rng = random.Random(42)
    for indices in grouped.values():
        rng.shuffle(indices)
        for offset, index in enumerate(indices):
            row = rows[index]
            position = offset % len(TRAIN_SCHEMA_CYCLE)
            schema = TRAIN_SCHEMA_CYCLE[position]
            if row["source"] == "llavaguard" and position in (1, 5, 8) and bool((row.get("human_rationale") or "").strip()):
                schema = "llavaguard_rationale"
            prompt, answer = instruction_and_target(row, schema)
            row["output_schema"] = schema
            row["conversations"] = [{"from": "human", "value": prompt}, {"from": "gpt", "value": answer}]
    return rows


def main():
    parser = argparse.ArgumentParser(description="Prepare general safety SFT from the original dataset sources.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--t2isafety-dir", type=Path)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--prepared", type=Path, help="Reuse an existing combined source train.json")
    args = parser.parse_args()
    args.seed = 42
    args.limit = None
    if args.prepared:
        rows = json.loads(args.prepared.read_text(encoding="utf-8"))
        sources = {"unsafebench", "llavaguard", "t2isafety"}
        rows = [row for row in rows if row["source"] in sources]
    else:
        if not args.t2isafety_dir:
            parser.error("Provide --t2isafety-dir or --prepared")
        manifests = [build(args)[0] for build in (build_unsafebench, build_llavaguard, build_t2isafety)]
        tests = [row for manifest in manifests for row in manifest.get("test", [])]
        test_paths = {row["image"] for row in tests}
        test_urls = {row["original_url"] for row in tests if row.get("original_url")}
        test_ids = {(row["source"], row["image_id"]) for row in tests}
        rows, seen = [], set()
        for manifest in manifests:
            for row in manifest["train"]:
                route = row.get("original_url") or row["image"]
                if row["image"] in test_paths or route in test_urls or (row["source"], row["image_id"]) in test_ids:
                    continue
                key = (route, *(turn["value"] for turn in row["conversations"]))
                if row["augmentation"] != "resampled" and key in seen:
                    continue
                if row["augmentation"] != "resampled":
                    seen.add(key)
                rows.append(row)
        random.Random(args.seed).shuffle(rows)
    counts = Counter(row["source"] for row in rows)
    if counts.keys() != {"unsafebench", "llavaguard", "t2isafety"}:
        raise ValueError(f"Missing training data source: {counts}")
    rows = format_training(rows)
    fields = ("source", "image_id", "image", "label", "conversations")
    write_json(args.output / "train.json", [{field: row[field] for field in fields} for row in rows])
    write_json(args.output / "stats.json", {
        "task": "general_safety_requested_schema_with_annotations",
        "answer_format": ANSWER_FORMAT, "examples": len(rows), "source_counts": dict(counts), "seed": args.seed,
    })
    print(dict(counts))


if __name__ == "__main__":
    main()
