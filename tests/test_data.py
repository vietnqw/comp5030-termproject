import numpy as np
from PIL import Image

from src.data import ANIMAL, BACKGROUND, BORDER, VOC07, OxfordPet


def test_oxford_pet_box_and_species(tmp_path):
    root = tmp_path / "oxford-iiit-pet"
    (root / "images").mkdir(parents=True)
    (root / "annotations/trimaps").mkdir(parents=True)
    (root / "annotations/test.txt").write_text("Bengal_1 6 1 2\nkeeshond_7 19 2 12\npug_1 3 2 1\n")
    mask = np.full((480, 960), BACKGROUND, dtype=np.uint8)
    mask[100:300, 200:600] = BORDER
    mask[110:290, 210:590] = ANIMAL
    mask[:2, :300] = BORDER  # a false line, as in many of the real masks
    for name in ("Bengal_1", "pug_1"):
        Image.new("RGB", (960, 480)).save(root / f"images/{name}.jpg")
        Image.fromarray(mask).save(root / f"annotations/trimaps/{name}.png")

    # keeshond_7 has a blank mask in the real dataset, so it is skipped.
    (photo, small_mask, box, is_cat), (_, _, _, dog_is_cat) = OxfordPet("test", tmp_path)
    assert photo.shape == (3, 240, 480) and small_mask.shape == (240, 480)  # half size
    assert box.tolist() == [105, 55, 295, 145]  # around the animal only, also at half size
    assert is_cat and not dog_is_cat


def test_voc07_boxes(tmp_path):
    root = tmp_path / "VOCdevkit/VOC2007"
    for folder in ("ImageSets/Main", "JPEGImages", "Annotations"):
        (root / folder).mkdir(parents=True)
    (root / "ImageSets/Main/trainval.txt").write_text("000005\n")
    Image.new("RGB", (50, 40)).save(root / "JPEGImages/000005.jpg")
    box = "<object><bndbox><xmin>{}</xmin><ymin>{}</ymin><xmax>{}</xmax><ymax>{}</ymax></bndbox></object>"
    (root / "Annotations/000005.xml").write_text(
        f"<annotation>{box.format(1, 1, 50, 40)}{box.format(11, 6, 20, 30)}</annotation>")
    photo, boxes = VOC07(tmp_path)[0]
    assert photo.shape == (3, 40, 50)
    assert boxes.tolist() == [[0, 0, 50, 40], [10, 5, 20, 30]]
