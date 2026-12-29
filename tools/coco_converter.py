#!/usr/bin/env python3
"""Convert YOLO, Pascal VOC, and VisDrone detection datasets to COCO."""

import json
import math
import shutil
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated
import typer
import yaml
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn
)

from PIL import Image

app = typer.Typer(help=__doc__, add_completion=False, pretty_exceptions_enable=False)
console = Console()
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SPLIT_ALIASES = {
    "train": "train", "val": "val", "valid": "val", "validation": "val",
    "test": "test", "test-dev": "test", "test-challenge": "test-challenge",
}
VISDRONE_CLASSES = [
    "pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle",
    "awning-tricycle", "bus", "motor",
]


class DatasetType(str, Enum):
    yolo = "yolo"
    pascalvoc = "pascalvoc"
    visdrone = "visdrone"


@dataclass(frozen=True)
class Sample:
    image: Path
    annotation: Path | None


@dataclass
class Dataset:
    splits: dict[str, list[Sample]]
    classes: list[str]


@dataclass
class Box:
    category_id: int
    bbox: list[float]
    attributes: dict[str, int] = field(default_factory=dict)
    ignored: bool = False


def image_paths(path):
    if path.is_dir():
        return sorted(p for p in path.rglob("*") if p.is_file()
                      and p.suffix.lower() in IMAGE_EXTENSIONS)
    if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
        return [path]
    if path.is_file() and path.suffix.lower() == ".txt":
        images = []
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                image = Path(line.strip())
                image = image if image.is_absolute() else path.parent / image
                if not image.is_file() or image.suffix.lower() not in IMAGE_EXTENSIONS:
                    raise ValueError(f"{path}: image not found or unsupported: {image}")
                images.append(image)
        return sorted(set(images))
    raise ValueError(f"Image directory or image-list file not found: {path}")


def split_name(path):
    name = path.name.lower()
    for alias in sorted(SPLIT_ALIASES, key=len, reverse=True):
        if name == alias or name.endswith(("-" + alias, "_" + alias)):
            return SPLIT_ALIASES[alias]
    return "train"


def yolo_label(image):
    # Standard images/... -> labels/... layouts, including nested image directories.
    parts = list(image.parts)
    positions = [index for index, part in enumerate(parts[:-1]) if part == "images"]
    if positions:
        parts[positions[-1]] = "labels"
        return Path(*parts).with_suffix(".txt")
    return image.with_suffix(".txt")


def yolo_metadata(source):
    root = source.parent if source.is_file() else source
    metadata = source if source.is_file() else next((
        directory / name for directory in (root, root.parent)
        for name in (
            "data.yaml", "data.yml", "dataset.yaml", "dataset.yml", "classes.txt", "obj.names"
        )
        if (directory / name).is_file()
    ), None)
    if metadata is None:
        raise ValueError(
            "YOLO requires data.yaml/dataset.yaml with names, or classes.txt/obj.names"
        )
    config = {}
    if metadata.suffix.lower() in (".yaml", ".yml"):
        try:
            config = yaml.safe_load(metadata.read_text(encoding="utf-8-sig"))
        except yaml.YAMLError as error:
            raise ValueError(f"{metadata}: invalid YAML: {error}") from error
        if not isinstance(config, dict):
            raise ValueError(f"{metadata}: expected a dataset YAML mapping")
        names = config.get("names")
        if isinstance(names, dict):
            try:
                names = {int(key): value for key, value in names.items()}
            except (TypeError, ValueError) as error:
                raise ValueError(f"{metadata}: class IDs must be integers") from error
            if sorted(names) != list(range(len(names))):
                raise ValueError(f"{metadata}: class IDs must start at zero and be consecutive")
            names = [names[index] for index in range(len(names))]
    else:
        names = [line.strip() for line in metadata.read_text(encoding="utf-8-sig").splitlines()
                 if line.strip()]
    if not isinstance(names, list) or not names or any(
        not isinstance(name, str) or not name.strip() for name in names
    ) or len(set(names)) != len(names):
        raise ValueError("YOLO class names must be a nonempty list of unique strings")
    if "nc" in config and config["nc"] != len(names):
        raise ValueError("YOLO nc does not match the number of class names")
    return root, metadata, config, names


def yolo_dataset(source):
    root, metadata, config, names = yolo_metadata(source)
    splits = {}
    # A parent YAML supplies names for a selected split, not extra sibling splits.
    use_config = metadata is not None and (source.is_file() or metadata.parent == root)
    if use_config:
        root_path = config.get("path") or "."
        if not isinstance(root_path, str):
            raise ValueError(f"{metadata}: path must be a string")
        base = Path(root_path)
        base = base if base.is_absolute() else metadata.parent / base
        for key in ("train", "val", "test"):
            paths = config.get(key)
            if not paths:
                continue
            paths = paths if isinstance(paths, list) else [paths]
            images = []
            for entry in paths:
                if not isinstance(entry, str):
                    raise ValueError(f"{metadata}: {key} paths must be strings")
                path = Path(entry)
                path = path if path.is_absolute() else base / path
                # Common YOLO exports use ../train/images with train/ beside the YAML.
                if not path.exists() and entry.startswith("../"):
                    path = base / entry[3:]
                images.extend(image_paths(path.resolve()))
            splits[key] = [Sample(image, yolo_label(image)) for image in sorted(set(images))]
    if not splits:
        for alias, split in SPLIT_ALIASES.items():
            candidates = (root / "images" / alias, root / alias / "images",
                          root / alias, root / f"{alias}.txt")
            path = next((path for path in candidates if path.exists()), None)
            if path is not None:
                splits.setdefault(split, []).extend(
                    Sample(image, yolo_label(image)) for image in image_paths(path)
                )
        if not splits:
            images = image_paths(root / "images" if (root / "images").is_dir() else root)
            splits[split_name(root)] = [Sample(image, yolo_label(image)) for image in images]
    return Dataset(splits, names)


def voc_tree(path):
    try:
        return ET.parse(path).getroot()
    except ET.ParseError as error:
        raise ValueError(f"{path}: invalid XML: {error}") from error


def is_voc_root(path):
    return path.is_dir() and (
        (path / "JPEGImages").is_dir() or (path / "Annotations").is_dir()
        or (path / "annotations").is_dir() or next(path.glob("*.xml"), None) is not None
    )


def voc_dataset(source):
    roots = [source] if is_voc_root(source) else sorted(
        path for path in source.iterdir() if is_voc_root(path)
    )
    if not roots:
        raise ValueError("No Pascal VOC XML annotations or JPEGImages/ directory found")
    splits, classes = {}, set()
    for root in roots:
        image_dir = next((root / name for name in ("JPEGImages", "images")
                          if (root / name).is_dir()), root)
        annotation_dir = next((root / name for name in ("Annotations", "annotations")
                               if (root / name).is_dir()), root)
        images = image_paths(image_dir)
        by_stem = {}
        for image in images:
            if image.stem in by_stem:
                raise ValueError(f"Ambiguous VOC image stem: {image.stem}")
            by_stem[image.stem] = image
        split_dir = root / "ImageSets" / "Main"
        files = [(split, split_dir / f"{split}.txt") for split in ("train", "val", "test")
                 if (split_dir / f"{split}.txt").is_file()]
        if not any(split in ("train", "val") for split, _ in files) and (
            split_dir / "trainval.txt"
        ).is_file():
            files.insert(0, ("train", split_dir / "trainval.txt"))
        groups = [(split, [line.split()[0] for line in path.read_text().splitlines()
                           if line.strip()]) for split, path in files]
        if not groups:
            groups = [(split_name(root), sorted(by_stem))]
        for split, identifiers in groups:
            for identifier in identifiers:
                annotation = annotation_dir / f"{identifier}.xml"
                if not annotation.is_file() and split == "test":
                    tree, annotation = None, None
                else:
                    tree = voc_tree(annotation)
                filename = tree.findtext("filename", "") if tree is not None else ""
                filename = Path(filename.replace("\\", "/")).name
                image = image_dir / filename if filename else None
                if image is None or not image.is_file():
                    image = by_stem.get(identifier)
                if image is None:
                    raise ValueError(f"{annotation or root}: image not found for {identifier}")
                if tree is not None:
                    for obj in tree.findall("object"):
                        name = obj.findtext("name", "").strip()
                        if not name:
                            raise ValueError(f"{annotation}: object is missing its class name")
                        classes.add(name)
                splits.setdefault(split, []).append(Sample(image, annotation))
    if not classes:
        raise ValueError("Cannot infer VOC classes; include an annotated split")
    return Dataset(splits, sorted(classes))


def visdrone_dataset(source):
    roots = [source] if (source / "images").is_dir() else sorted(
        path for path in source.iterdir() if (path / "images").is_dir()
    )
    if not roots:
        raise ValueError("VisDrone requires images/ and annotations/ in each split directory")
    splits = {}
    for root in roots:
        split = split_name(root)
        for image in image_paths(root / "images"):
            relative = image.relative_to(root / "images").with_suffix(".txt")
            annotation = root / "annotations" / relative
            if not annotation.is_file():
                if split not in ("test", "test-challenge"):
                    raise ValueError(f"Missing VisDrone annotation: {annotation}")
                annotation = None
            splits.setdefault(split, []).append(Sample(image, annotation))
    return Dataset(splits, VISDRONE_CLASSES.copy())


def text_rows(path):
    if path is not None and path.is_file():
        for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
            if line.strip():
                yield number, line.strip()


def yolo_boxes(sample, width, height, classes):
    for number, line in text_rows(sample.annotation):
        try:
            fields = line.split()
            if len(fields) != 5:
                raise ValueError("expected 5 columns: class x_center y_center width height")
            category = int(fields[0])
            if not 0 <= category < len(classes):
                raise ValueError(f"class {category} is not in the class-name metadata")
            x, y, w, h = map(float, fields[1:])
            if not all(math.isfinite(value) and 0 <= value <= 1 for value in (x, y, w, h)):
                raise ValueError("YOLO box coordinates must be finite and normalized to [0, 1]")
        except ValueError as error:
            raise ValueError(f"{sample.annotation}:{number}: {error}") from error
        yield Box(category + 1, [(x - w / 2) * width, (y - h / 2) * height, w * width, h * height])


def voc_boxes(sample, width, height, classes):
    if sample.annotation is None:
        return
    tree = voc_tree(sample.annotation)
    for key, actual in (("width", width), ("height", height)):
        declared = tree.findtext(f"size/{key}")
        if declared is not None and float(declared) != actual:
            raise ValueError(f"{sample.annotation}: XML {key} does not match the image")
    for obj in tree.findall("object"):
        box = obj.find("bndbox")
        if box is None:
            raise ValueError(f"{sample.annotation}: object is missing bndbox")
        x1, y1, x2, y2 = [float(box.findtext(key, "nan"))
                          for key in ("xmin", "ymin", "xmax", "ymax")]
        attributes = {key: int(obj.findtext(key, "0"))
                      for key in ("difficult", "truncated", "occluded")}
        # VOC uses one-based inclusive pixel coordinates; COCO uses zero-based xywh.
        yield Box(classes.index(obj.findtext("name").strip()) + 1,
                  [x1 - 1, y1 - 1, x2 - x1 + 1, y2 - y1 + 1], attributes)


def visdrone_boxes(sample, width, height, classes):
    for number, line in text_rows(sample.annotation):
        try:
            fields = line.rstrip(",").split(",")
            if len(fields) != 8:
                raise ValueError("expected 8 comma-separated VisDrone annotation fields")
            x, y, w, h = map(float, fields[:4])
            score, category, truncation, occlusion = map(int, fields[4:])
            if score not in (0, 1) or not 0 <= category <= 11:
                raise ValueError("expected a ground-truth score of 0/1 and category 0..11")
        except ValueError as error:
            raise ValueError(f"{sample.annotation}:{number}: {error}") from error
        attributes = {"score": score, "truncation": truncation, "occlusion": occlusion}
        yield Box(category, [x, y, w, h], attributes, score == 0 or category in (0, 11))


def clip_bbox(bbox, width, height):
    if not all(math.isfinite(value) for value in bbox):
        raise ValueError("bounding-box coordinates must be finite")
    x, y, w, h = bbox
    if w <= 0 or h <= 0:
        return None
    left, top = max(0, min(width, x)), max(0, min(height, y))
    right, bottom = max(0, min(width, x + w)), max(0, min(height, y + h))
    if right <= left or bottom <= top:
        return None
    return [left, top, right - left, bottom - top]


def convert_dataset(source, dataset_type, output):
    if output.exists():
        raise ValueError(f"Output already exists; choose a new directory: {output}")
    if source.is_file() and (
        dataset_type != DatasetType.yolo or source.suffix.lower() not in (".yaml", ".yml")
    ):
        raise ValueError("Dataset path must be a directory, or a YOLO dataset YAML file")
    discover, read_boxes = {
        DatasetType.yolo: (yolo_dataset, yolo_boxes),
        DatasetType.pascalvoc: (voc_dataset, voc_boxes),
        DatasetType.visdrone: (visdrone_dataset, visdrone_boxes),
    }[dataset_type]
    totals = {"images": 0, "annotations": 0, "ignored_regions": 0, "skipped_boxes": 0}
    with Progress(
        SpinnerColumn("dots", finished_text="[green]✓"),
        TextColumn("[bold cyan]{task.description}"), BarColumn(), TaskProgressColumn(),
        MofNCompleteColumn(), TimeElapsedColumn(), TimeRemainingColumn(), console=console,
    ) as progress:
        task = progress.add_task("Discovering dataset", total=None)
        dataset = discover(source)
        dataset.splits = {split: sorted(set(samples), key=lambda sample: str(sample.image))
                          for split, samples in dataset.splits.items()}
        total_images = sum(len(samples) for samples in dataset.splits.values())
        if not total_images:
            raise ValueError("No supported images found in the dataset")
        categories = [{"id": index, "name": name, "supercategory": "object"}
                      for index, name in enumerate(dataset.classes, 1)]
        progress.update(task, total=total_images + len(dataset.splits))
        output.parent.mkdir(parents=True, exist_ok=True)
        # Publish only a complete dataset; failed conversions leave no partial output.
        with TemporaryDirectory(prefix=".coco-conversion-", dir=output.parent) as temporary:
            staging = Path(temporary) / "dataset"
            (staging / "annotations").mkdir(parents=True)
            for split, samples in sorted(dataset.splits.items()):
                name = split + "2017"
                (staging / name).mkdir()
                coco = {"info": {"description": f"Converted from {dataset_type.value}"},
                        "licenses": [], "images": [], "annotations": [], "categories": categories}
                progress.update(task, description=f"Converting {split}")
                for sample in samples:
                    with Image.open(sample.image) as image:
                        width, height = image.size
                        image.verify()
                    image_id = totals["images"] + 1
                    filename = f"{image_id:012d}{sample.image.suffix.lower()}"
                    image_record = {"id": image_id, "file_name": filename,
                                    "width": width, "height": height,
                                    "source_file_name": sample.image.name}
                    try:
                        for box in read_boxes(sample, width, height, dataset.classes):
                            bbox = clip_bbox(box.bbox, width, height)
                            if bbox is None:
                                totals["skipped_boxes"] += 1
                                continue
                            if box.ignored:
                                region = {"bbox": bbox, "category_id": box.category_id,
                                          "attributes": box.attributes}
                                regions = image_record.setdefault("visdrone_ignored_regions", [])
                                regions.append(region)
                                totals["ignored_regions"] += 1
                                continue
                            totals["annotations"] += 1
                            annotation = {"id": totals["annotations"], "image_id": image_id,
                                          "category_id": box.category_id, "bbox": bbox,
                                          "area": bbox[2] * bbox[3], "iscrowd": 0,
                                          "segmentation": []}
                            if box.attributes:
                                annotation["attributes"] = box.attributes
                            coco["annotations"].append(annotation)
                    except (ValueError, TypeError) as error:
                        raise ValueError(f"{sample.annotation or sample.image}: {error}") from error
                    shutil.copy2(sample.image, staging / name / filename)
                    coco["images"].append(image_record)
                    totals["images"] += 1
                    progress.advance(task)
                annotation_path = staging / "annotations" / f"instances_{name}.json"
                annotation_path.write_text(json.dumps(coco, ensure_ascii=False, allow_nan=False),
                                           encoding="utf-8")
                progress.advance(task)
            if output.exists():
                raise ValueError(f"Output appeared during conversion; not overwriting: {output}")
            staging.rename(output)
    return totals


@app.command()
def main(
    dataset_path: Annotated[Path, typer.Option(
        "--dataset-path", "-i", exists=True, readable=True, resolve_path=True,
        help="Source dataset directory, or a YOLO dataset YAML file.",
    )],
    dataset_type: Annotated[DatasetType, typer.Option(
        "--dataset-type", "-t", case_sensitive=False, help="Source detection annotation format.",
    )],
    output_path: Annotated[Path, typer.Option(
        "--output-path", "-o", file_okay=False, resolve_path=True,
        help="New output directory for copied images and COCO annotations.",
    )],
):
    """Convert a detection dataset, preserving its existing splits."""
    try:
        totals = convert_dataset(dataset_path, dataset_type, output_path)
    except (OSError, ValueError) as error:
        raise typer.BadParameter(str(error)) from error
    console.print(
        f"Converted {totals['images']} images and {totals['annotations']} annotations "
        f"to {output_path}",
        style="bold green", markup=False,
    )
    if totals["skipped_boxes"]:
        console.print(f"Skipped {totals['skipped_boxes']} zero-area or out-of-image boxes.")
    if totals["ignored_regions"]:
        console.print(
            f"Preserved {totals['ignored_regions']} VisDrone ignored regions as image metadata. "
            "Official VisDrone scoring still requires its evaluator.", style="yellow",
        )


if __name__ == "__main__":
    app()
