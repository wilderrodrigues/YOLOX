import json
import pytest
import yaml
from typer.testing import CliRunner

from PIL import Image
from pycocotools.coco import COCO

from yolox.data import COCODataset

from tools.coco_converter import app

runner = CliRunner()


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def make_image(path, color="red"):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (10, 8), color=color).save(path)
    return path.read_bytes()


def invoke(source, kind, output):
    return runner.invoke(app, ["--dataset-path", str(source), "--dataset-type", kind,
                               "--output-path", str(output)])


def converted(output, split="train"):
    return json.loads((output / "annotations" / f"instances_{split}2017.json").read_text())


def voc_xml(filename, name="dog", difficult=0):
    return f"""<annotation>
      <filename>{filename}</filename><size><width>10</width><height>8</height></size>
      <object><name>{name}</name><difficult>{difficult}</difficult><truncated>1</truncated>
        <bndbox><xmin>1</xmin><ymin>1</ymin><xmax>10</xmax><ymax>8</ymax></bndbox>
      </object></annotation>"""


def test_yolo_yaml_preserves_splits_images_and_coco_loader_compatibility(tmp_path):
    source, output = tmp_path / "yolo", tmp_path / "coco"
    images = [source / "images" / split / "same.png" for split in ("train", "val", "test")]
    originals = [make_image(image, color) for image, color in zip(images, ("red", "blue", "green"))]
    write(source / "labels/train/same.txt", "0 0.5 0.5 0.4 0.5\n")
    write(source / "labels/val/same.txt", "1 0.5 0.5 1 1\n")
    write(source / "data.yaml", yaml.safe_dump({
        "names": ["cat", "dog"], "nc": 2, "train": "images/train",
        "val": "images/val", "test": "images/test",
    }))
    result = invoke(source, "YOLO", output)
    assert result.exit_code == 0, result.output
    assert "100%" in result.output
    image_ids, annotation_ids = [], []
    for split, image, original in zip(("train", "val", "test"), images, originals):
        data = converted(output, split)
        assert [category["name"] for category in data["categories"]] == ["cat", "dog"]
        record, = data["images"]
        assert (record["width"], record["height"]) == (10, 8)
        copied = output / f"{split}2017" / record["file_name"]
        assert copied.read_bytes() == original == image.read_bytes()
        assert not copied.is_symlink()
        image_ids.append(record["id"])
        annotation_ids.extend(ann["id"] for ann in data["annotations"])
        coco = COCO(str(output / "annotations" / f"instances_{split}2017.json"))
        assert coco.getImgIds() == [record["id"]]
    assert len(set(image_ids)) == 3
    assert len(set(annotation_ids)) == 2
    annotation, = converted(output)["annotations"]
    assert annotation["bbox"] == [3., 2., 4., 4.]
    assert annotation["area"] == 16
    assert annotation["iscrowd"] == 0
    assert converted(output, "test")["annotations"] == []
    dataset = COCODataset(data_dir=str(output), img_size=(8, 10))
    assert dataset._classes == ("cat", "dog")
    assert dataset.load_anno(0).tolist() == [[3., 2., 7., 6., 0.]]
    assert dataset.load_image(0).shape == (8, 10, 3)


def test_yolo_names_file_nested_labels_backgrounds_and_collisions(tmp_path):
    source, output = tmp_path / "input", tmp_path / "output"
    write(source / "classes.txt", "bird\n")
    make_image(source / "images/train/a/same.jpg")
    make_image(source / "images/train/b/same.jpg", "blue")
    make_image(source / "images/train/background.jpg")
    write(source / "labels/train/a/same.txt", "0 0.5 0.5 0.5 0.5\n")
    write(source / "labels/train/b/same.txt", "0 0.5 0.5 0.25 0.25\n")
    result = invoke(source, "yolo", output)
    assert result.exit_code == 0, result.output
    data = converted(output)
    assert len(data["images"]) == 3
    assert len(data["annotations"]) == 2
    assert len({image["file_name"] for image in data["images"]}) == 3


def test_yolo_yaml_file_dict_names_lists_relative_root_and_duplicate_entries(tmp_path):
    source, output = tmp_path / "source", tmp_path / "output"
    image = source / "data" / "images" / "space name.png"
    make_image(image)
    write(source / "data/labels/space name.txt", "1 0.5 0.5 0.2 0.5\n")
    write(source / "data/train.txt", "./images/space name.png\n./images/space name.png\n")
    config = source / "dataset.yaml"
    write(config, yaml.safe_dump({"path": "data", "train": ["train.txt", "images"],
                                  "names": {0: "person", 1: "car"}}))
    result = invoke(config, "yolo", output)
    assert result.exit_code == 0, result.output
    assert "100%" in result.output
    data = converted(output)
    assert len(data["images"]) == 1
    assert data["annotations"][0]["category_id"] == 2


def test_yolo_single_split_uses_parent_names_without_importing_sibling_splits(tmp_path):
    root = tmp_path / "yolo"
    write(root / "data.yaml", yaml.safe_dump({
        "names": ["car"], "train": "train/images", "val": "valid/images",
    }))
    for split in ("train", "valid"):
        make_image(root / split / "images" / "one.jpg")
        write(root / split / "labels/one.txt", "0 0.5 0.5 0.2 0.2\n")
    result = invoke(root / "valid", "yolo", tmp_path / "out")
    assert result.exit_code == 0, result.output
    assert not (tmp_path / "out/train2017").exists()
    assert len(converted(tmp_path / "out", "val")["images"]) == 1


def test_yolo_flat_darknet_layout(tmp_path):
    source, output = tmp_path / "flat", tmp_path / "out"
    make_image(source / "one.jpg")
    write(source / "obj.names", "car\n")
    write(source / "one.txt", "0 0.5 0.5 0.2 0.5\n")
    result = invoke(source, "yolo", output)
    assert result.exit_code == 0, result.output
    assert converted(output)["annotations"][0]["bbox"] == [4., 2., 2., 4.]


def test_yolo_export_parent_relative_path_fallback(tmp_path):
    source, output = tmp_path / "export", tmp_path / "out"
    make_image(source / "train/images/one.jpg")
    write(source / "train/labels/one.txt", "0 0.5 0.5 0.2 0.2\n")
    write(source / "data.yaml", yaml.safe_dump({
        "names": ["car"], "train": "../train/images",
    }))
    result = invoke(source, "yolo", output)
    assert result.exit_code == 0, result.output
    assert len(converted(output)["annotations"]) == 1


def test_pascalvoc_class_mapping_one_based_coordinates_and_attributes(tmp_path):
    source, output = tmp_path / "VOC2007", tmp_path / "out"
    for stem, category in (("one", "dog"), ("two", "cat")):
        make_image(source / "JPEGImages" / f"{stem}.jpg")
        write(source / "Annotations" / f"{stem}.xml", voc_xml(f"{stem}.jpg", category, 1))
    write(source / "ImageSets/Main/train.txt", "one\n")
    write(source / "ImageSets/Main/val.txt", "two\n")
    write(source / "ImageSets/Main/trainval.txt", "one\ntwo\n")
    result = invoke(source, "PascalVOC", output)
    assert result.exit_code == 0, result.output
    train, val = converted(output), converted(output, "val")
    assert train["categories"] == val["categories"]
    assert [category["name"] for category in train["categories"]] == ["cat", "dog"]
    annotation, = train["annotations"]
    assert annotation["category_id"] == 2
    assert annotation["bbox"] == [0, 0, 10, 8]
    assert annotation["area"] == 80
    assert annotation["attributes"]["difficult"] == 1
    assert annotation["iscrowd"] == 0
    assert len(val["images"]) == 1


def test_pascalvoc_devkit_merges_years_and_trainval_fallback_with_unlabeled_test(tmp_path):
    source, output = tmp_path / "VOCdevkit", tmp_path / "out"
    for year in ("VOC2007", "VOC2012"):
        make_image(source / year / "JPEGImages/same.jpg")
        write(source / year / "Annotations/same.xml", voc_xml("same.jpg"))
        write(source / year / "ImageSets/Main/trainval.txt", "same\n")
    make_image(source / "VOC2007/JPEGImages/test.jpg")
    write(source / "VOC2007/ImageSets/Main/test.txt", "test\n")
    result = invoke(source, "pascalvoc", output)
    assert result.exit_code == 0, result.output
    assert len(converted(output)["images"]) == 2
    assert len(converted(output)["annotations"]) == 2
    assert converted(output, "test")["annotations"] == []


def test_pascalvoc_flat_export_split_directories(tmp_path):
    source, output = tmp_path / "export", tmp_path / "out"
    for split in ("train", "valid"):
        make_image(source / split / "one.png")
        write(source / split / "one.xml", voc_xml("one.png"))
    result = invoke(source, "pascalvoc", output)
    assert result.exit_code == 0, result.output
    assert len(converted(output)["images"]) == 1
    assert len(converted(output, "val")["images"]) == 1


def test_visdrone_splits_ignore_metadata_clipping_and_unlabeled_test(tmp_path):
    source, output = tmp_path / "visdrone", tmp_path / "out"
    for split in ("train", "val", "test-dev", "test-challenge"):
        root = source / f"VisDrone2019-DET-{split}"
        make_image(root / "images/one.jpg")
        if split != "test-challenge":
            write(root / "annotations/one.txt", "\n".join([
                "1,2,4,3,1,1,0,1,", "8,6,9,9,1,10,1,2",
                "0,0,3,3,0,0,0,0", "1,1,2,2,0,11,0,0",
                "2,2,1,1,0,4,0,0", "1,1,0,2,1,2,0,0",
                "20,20,2,2,1,3,0,0",
            ]))
    result = invoke(source, "visdrone", output)
    assert result.exit_code == 0, result.output
    assert "100%" in result.output
    assert "ignored regions" in result.output
    for split in ("train", "val", "test"):
        data = converted(output, split)
        assert len(data["categories"]) == 10
        assert [annotation["category_id"] for annotation in data["annotations"]] == [1, 10]
        assert data["annotations"][1]["bbox"] == [8, 6, 2, 2]
        assert data["annotations"][1]["area"] == 4
        assert data["annotations"][1]["attributes"]["occlusion"] == 2
        regions = data["images"][0]["visdrone_ignored_regions"]
        assert [region["category_id"] for region in regions] == [0, 11, 4]
        COCO(str(output / "annotations" / f"instances_{split}2017.json"))
    challenge = converted(output, "test-challenge")
    assert len(challenge["images"]) == 1
    assert challenge["annotations"] == []


@pytest.mark.parametrize("row", [
    "0 0.5 0.5 0.2", "0 nan 0.5 0.2 0.2",
    "0 0.5 0.5 -1 0.2", "3 0.5 0.5 0.2 0.2",
])
def test_bad_yolo_annotation_does_not_publish_partial_output(tmp_path, row):
    source, output = tmp_path / "source", tmp_path / "out"
    original = make_image(source / "images/a.png")
    make_image(source / "images/b.png")
    write(source / "classes.txt", "car\n")
    write(source / "labels/a.txt", "0 0.5 0.5 0.2 0.2\n")
    write(source / "labels/b.txt", row)
    result = invoke(source, "yolo", output)
    assert result.exit_code != 0
    assert "b.txt" in result.output
    assert not output.exists()
    assert not list(tmp_path.glob(".coco-conversion-*"))
    assert (source / "images/a.png").read_bytes() == original


def test_existing_output_is_never_overwritten(tmp_path):
    source, output = tmp_path / "source", tmp_path / "out"
    source.mkdir()
    write(output / "keep.txt", "existing data")
    result = invoke(source, "visdrone", output)
    assert result.exit_code != 0
    assert "already exists" in result.output
    assert (output / "keep.txt").read_text() == "existing data"


@pytest.mark.parametrize("kind", ["yolo", "pascalvoc", "visdrone"])
def test_empty_source_is_rejected(tmp_path, kind):
    source, output = tmp_path / "empty", tmp_path / "out"
    source.mkdir()
    result = invoke(source, kind, output)
    assert result.exit_code != 0
    assert not output.exists()


def test_voc_wrong_image_dimensions_fail_cleanly(tmp_path):
    source, output = tmp_path / "voc", tmp_path / "out"
    make_image(source / "JPEGImages/one.jpg")
    write(source / "Annotations/one.xml", voc_xml("one.jpg").replace("<width>10", "<width>20"))
    result = invoke(source, "pascalvoc", output)
    assert result.exit_code != 0
    assert "does not match the image" in result.output
    assert not output.exists()


def test_yolo_missing_names_fail_with_actionable_message(tmp_path):
    source = tmp_path / "source"
    make_image(source / "images/one.jpg")
    result = invoke(source, "yolo", tmp_path / "out")
    assert result.exit_code != 0
    assert "class" in result.output.lower()


def test_cli_help_exposes_the_three_required_options():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for option in ("--dataset-path", "--dataset-type", "--output-path"):
        assert option in result.output
