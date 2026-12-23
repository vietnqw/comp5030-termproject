from scripts.figures import corloc_by_size


def test_corloc_by_size_groups_photos_from_small_to_large():
    rows = [{"box_iou": x} for x in [0.9, 0.1, 0.5, 0.4]]
    assert corloc_by_size(rows, [0.4, 0.1, 0.3, 0.2], groups=2) == [0, 100]
