# Convert detection datasets to COCO

The Typer CLI converts YOLO, Pascal VOC, and VisDrone detection annotations to
COCO JSON and copies the corresponding images. Install the locked dependencies:

```bash
poetry sync
poetry run python tools/coco_converter.py --help
```

The three required options are:

| Option | Short | Meaning |
| --- | --- | --- |
| `--dataset-path` | `-i` | Source directory, or a YOLO dataset YAML file |
| `--dataset-type` | `-t` | `yolo`, `pascalvoc`, or `visdrone` (case insensitive) |
| `--output-path` | `-o` | A new destination directory |

For example:

```bash
poetry run python tools/coco_converter.py \
  --dataset-path /data/VisDrone \
  --dataset-type visdrone \
  --output-path /data/VisDrone-COCO
```

A Rich display shows a spinning indicator, progress bar, percentage, completed
work items, elapsed time, and estimated time remaining. Conversion first discovers
the dataset, then counts each copied image and each written annotation file.

Images are copied byte for byte without resizing or re-encoding. Numbered file
names prevent collisions between source folders and VOC years; each image record
also retains its original basename as `source_file_name`. Image dimensions come
from the actual image, not guessed annotation metadata. COCO boxes are absolute
zero-based `[x, y, width, height]` with positive area; boxes are clipped to image
boundaries, and zero-area/out-of-image boxes are skipped and counted.

The destination must not already exist. Work is staged beside it and published
only after successful conversion. A malformed annotation or interrupted conversion
does not leave a partial dataset at the requested destination. Source files are
never modified.

## Output and YOLOX

Existing splits are preserved; no random split is created. `valid`/`validation`
map to validation, and VisDrone `test-dev` maps to test. A VisDrone
`test-challenge` split is kept separate. An unsplit directory becomes training
data, unless its name identifies a validation or test split.

```text
VisDrone-COCO/
  annotations/
    instances_train2017.json
    instances_val2017.json
    instances_test2017.json
  train2017/
    000000000003.jpg
    ...
  val2017/
    ...
  test2017/
    ...
```

Only splits present in the input are written. A challenge split additionally
produces `test-challenge2017/` and `annotations/instances_test-challenge2017.json`.
The `2017` suffix matches this YOLOX clone's existing directory defaults; it does
not change the source dataset's collection year. Each JSON includes `info`,
`licenses`, `images`, `annotations`, and `categories`. IDs are deterministic and
unique across the converted output; category mappings are shared across splits.

Set `self.data_dir` to the converted root and `self.num_classes` to the number
of categories in your YOLOX experiment. The standard train/validation loader
already uses these directory and annotation names. Activation overrides continue
to work normally.

## YOLO

```bash
poetry run python tools/coco_converter.py -i /data/yolo/data.yaml -t yolo -o /data/yolo-coco
```

The converter supports these common detection layouts:

- `images/train/` with matching `labels/train/`, including nested subdirectories.
- `train/images/` with matching `train/labels/`, plus `val/`, `valid/`, or `test/`.
- Flat images with `.txt` labels beside them, as in Darknet exports.
- YAML split paths pointing to image directories, image-list `.txt` files, or
  lists of these paths. Paths are local; no download scripts are executed.

Supply class names in `data.yaml`, `data.yml`, `dataset.yaml`, or `dataset.yml`
using a `names` list or a zero-based consecutive ID-to-name mapping. Alternatively,
provide `classes.txt` or `obj.names` with one class name per line. Metadata is
searched in the source directory and then its parent. When selecting one split
directory, parent metadata supplies names without importing sibling splits.

YAML `path` is relative to the YAML file unless absolute. Split paths are relative
to that root. For common exports, an unresolved `../train/images` path also falls
back to `train/images` beside the root. Paths inside image-list files are relative
to the list file unless absolute.

Each label row must be `class_id x_center y_center width height`, with normalized
coordinates in `[0, 1]`. YOLO IDs `0..N-1` become COCO IDs `1..N`. Empty or missing
label files are retained as background/unlabeled images, following YOLO detection
conventions. Class-name metadata is required even if some classes have no boxes;
names are never inferred from the classes present in a single split. Segmentation,
pose, and oriented-box label formats are not accepted as detection boxes.

## Pascal VOC

```bash
poetry run python tools/coco_converter.py -i /data/VOCdevkit -t pascalvoc -o /data/VOC-COCO
```

Supported inputs include a `VOC2007`/`VOC2012` directory, a `VOCdevkit` containing
multiple years, and flat XML/image exports in `train/`, `valid/`, and `test/`
directories. Separate `JPEGImages/` + `Annotations/` or `images/` + `annotations/`
directories are also supported.

`ImageSets/Main/train.txt`, `val.txt`, and `test.txt` define the splits when
available. `trainval.txt` is used as training only when neither a train nor a
validation split is defined. Category names are collected across the selected
annotations and sorted consistently. An unlabeled VOC test split can be included
alongside annotated splits; a test-only source cannot supply its class names.

VOC's one-based inclusive coordinates become zero-based COCO coordinates: a box
`[1, 1, image_width, image_height]` covers the full image. If XML dimensions are
present, they must match the image. `difficult`, `truncated`, and `occluded` are
preserved under annotation `attributes`. Difficult objects remain positive
annotations; difficulty is not relabeled as COCO crowd status. This conversion
does not reproduce the official VOC difficult-object evaluation protocol.

## VisDrone-DET

Pass either the parent containing `VisDrone2019-DET-train`, `-val`, and `-test-dev`
directories, or one split directory with `images/` and `annotations/` inside it.
Test and challenge images without annotations are retained with empty targets.
Missing training/validation annotation files are errors.

The [official VisDrone format](https://github.com/VisDrone/VisDrone2018-DET-toolkit#readme)
uses eight comma-separated fields: `left, top, width, height, score, category,
truncation, occlusion`. Trailing commas are accepted. The standard ten detection
classes retain IDs `1..10`. Occlusion, truncation, and the source score are retained
as annotation attributes.

Regions with source score `0`, category `0` (ignored region), or category `11`
(others) are excluded from positive annotations. Their boxes, original category
IDs, and attributes are preserved in each image's `visdrone_ignored_regions`
metadata. They are not added as extra object classes.

**The standard YOLOX COCO loader/evaluator does not consume that ignored-region
metadata.** It does not mask those pixels during training or implement official
VisDrone scoring. The conversion retains the information needed for a future
VisDrone-aware loader/evaluator; ordinary COCO AP on the converted data should
be reported as such, rather than as an equivalent official VisDrone score.

## Verify

```bash
poetry run pytest -q tests/tools/test_coco_converter.py
```

Tests convert small generated datasets in all three formats, verify coordinates,
class mappings, split membership, copied bytes, ignored metadata, and failure
cleanup, and load the output with pycocotools and YOLOX's COCO loader.
