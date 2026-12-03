import numpy as np
import pytest

from detectron2.data import transforms as T
from detectron2.data.transforms import augmentation as aug_mod
from detectron2.data.transforms import augmentation_impl as impl_mod


def grid(h, w):
    return np.arange(h * w, dtype=np.uint8).reshape(h, w)


# ---------------------------------------------------------------- core classes


def test_alias_names_work():
    # apply_transform_gens applies augmentations, from the package and the module
    for apply in (T.apply_transform_gens, aug_mod.apply_transform_gens):
        out, tfms = apply([T.Resize((2, 3))], grid(4, 6))
        assert out.shape == (2, 3)
        assert len(tfms) == 1
        assert isinstance(tfms, T.TransformList)
        assert isinstance(tfms[0], T.ResizeTransform)
        flipped, flips = apply([T.HFlipTransform(3)], grid(2, 3))
        assert flipped.tolist() == [[2, 1, 0], [5, 4, 3]]
        assert len(flips) == 1

    # StandardAugInput makes an AugInput
    for make in (T.StandardAugInput, aug_mod.StandardAugInput):
        inp = make(grid(2, 3), boxes=np.array([[0.0, 0.0, 1.0, 2.0]], dtype=np.float32))
        assert isinstance(inp, T.AugInput)
        assert isinstance(inp, aug_mod.AugInput)
        assert inp.image.tolist() == [[0, 1, 2], [3, 4, 5]]
        assert inp.sem_seg is None
        inp.transform(T.HFlipTransform(3))
        assert inp.image.tolist() == [[2, 1, 0], [5, 4, 3]]
        np.testing.assert_allclose(inp.boxes, [[2.0, 0.0, 3.0, 2.0]])

    # TransformGen is a base for augmentations
    for base in (T.TransformGen, aug_mod.TransformGen):
        with pytest.raises(NotImplementedError):
            base().get_transform(grid(2, 2))

        class Flip(base):
            def get_transform(self, image):
                return T.HFlipTransform(image.shape[1])

        gen = Flip()
        assert isinstance(gen, T.Augmentation)
        assert isinstance(gen, aug_mod.Augmentation)
        inp = T.AugInput(grid(2, 3))
        tfm = gen(inp)
        assert isinstance(tfm, T.HFlipTransform)
        assert inp.image.tolist() == [[2, 1, 0], [5, 4, 3]]
        out, tfms = T.apply_augmentations([gen], grid(2, 3))
        assert out.tolist() == [[2, 1, 0], [5, 4, 3]]
        assert len(tfms) == 1

    # the built-in augmentations are TransformGens too
    assert isinstance(T.Resize((2, 3)), T.TransformGen)
    assert isinstance(T.RandomFlip(prob=1.0), aug_mod.TransformGen)

    # the modules' names make what the package's names make
    lst = aug_mod.AugmentationList([T.Resize((2, 3))])
    assert isinstance(lst, T.AugmentationList)
    inp = T.AugInput(grid(4, 6))
    tfms = lst(inp)
    assert inp.image.shape == (2, 3)
    assert len(tfms) == 1
    flip = impl_mod.RandomFlip(prob=1.0)
    assert isinstance(flip, T.RandomFlip)
    assert isinstance(flip.get_transform(grid(2, 3)), T.HFlipTransform)


def test_base_augmentation_has_no_policy():
    with pytest.raises(NotImplementedError):
        T.Augmentation().get_transform(grid(2, 2))


def test_aug_input_checks_image():
    with pytest.raises(AssertionError, match="Needs an numpy array"):
        T.AugInput([[1, 2], [3, 4]])
    with pytest.raises(AssertionError):
        T.AugInput(np.zeros((2,), dtype=np.uint8))
    with pytest.raises(AssertionError):
        T.AugInput(np.zeros((2, 2, 2, 2), dtype=np.uint8))
    inp = T.AugInput(np.zeros((2, 3, 3), dtype=np.float32))
    assert inp.image.shape == (2, 3, 3)
    assert inp.boxes is None
    assert inp.sem_seg is None


def test_aug_input_transform_updates_all_attributes_in_place():
    image = grid(4, 6)
    boxes = np.array([[0.0, 0.0, 6.0, 4.0], [2.0, 2.0, 4.0, 4.0]], dtype=np.float32)
    sem_seg = grid(4, 6) % 3
    inp = T.AugInput(image, boxes=boxes, sem_seg=sem_seg)
    result = inp.transform(T.HFlipTransform(6))
    assert result is None
    assert inp.image.tolist() == image[:, ::-1].tolist()
    assert inp.sem_seg.tolist() == sem_seg[:, ::-1].tolist()
    np.testing.assert_allclose(inp.boxes, [[0.0, 0.0, 6.0, 4.0], [2.0, 2.0, 4.0, 4.0]])
    # a second transform works on the result of the first
    inp.transform(T.CropTransform(1, 1, 2, 2))
    assert inp.image.tolist() == [[10, 9], [16, 15]]
    assert inp.sem_seg.shape == (2, 2)
    np.testing.assert_allclose(inp.boxes, [[-1.0, -1.0, 5.0, 3.0], [1.0, 1.0, 3.0, 3.0]])

    # without boxes and sem_seg only the image changes
    only = T.AugInput(grid(4, 6))
    only.transform(T.HFlipTransform(6))
    assert only.image.tolist() == image[:, ::-1].tolist()
    assert only.boxes is None
    assert only.sem_seg is None


def test_aug_input_apply_augmentations_returns_transform_list():
    inp = T.AugInput(grid(4, 6), boxes=np.array([[0.0, 0.0, 6.0, 4.0]], dtype=np.float32))
    tfms = inp.apply_augmentations([T.Resize((2, 3)), T.HFlipTransform(3)])
    assert isinstance(tfms, T.TransformList)
    assert len(tfms) == 2
    assert isinstance(tfms[0], T.ResizeTransform)
    assert isinstance(tfms[1], T.HFlipTransform)
    assert inp.image.shape == (2, 3)
    np.testing.assert_allclose(inp.boxes, [[0.0, 0.0, 3.0, 2.0]])
    # the returned transforms repeat the change on other data
    np.testing.assert_allclose(tfms.apply_coords(np.array([[6.0, 4.0], [0.0, 0.0]])), [[0.0, 2.0], [3.0, 0.0]])
    # an empty list changes nothing
    empty = T.AugInput(grid(2, 2))
    none = empty.apply_augmentations([])
    assert isinstance(none, T.TransformList)
    assert len(none) == 0
    assert empty.image.tolist() == [[0, 1], [2, 3]]


def test_apply_augmentations_function_with_array_and_with_input():
    image = grid(4, 6)
    out, tfms = T.apply_augmentations([T.Resize((2, 3)), T.RandomFlip(prob=1.0)], image)
    assert isinstance(out, np.ndarray)
    assert out.shape == (2, 3)
    assert isinstance(tfms, T.TransformList)
    assert [type(t).__name__ for t in tfms] == ["ResizeTransform", "HFlipTransform"]
    # the given array is left alone
    assert image.tolist() == grid(4, 6).tolist()

    inp = T.AugInput(grid(4, 6), sem_seg=grid(4, 6))
    got, tfms2 = aug_mod.apply_augmentations([T.RandomFlip(prob=1.0)], inp)
    assert isinstance(got, T.AugInput)
    assert got.image.tolist() == image[:, ::-1].tolist()
    assert got.sem_seg.tolist() == image[:, ::-1].tolist()
    assert inp.image.tolist() == image[:, ::-1].tolist()
    assert len(tfms2) == 1


def test_augmentation_call_applies_and_returns_the_transform():
    inp = T.AugInput(grid(4, 6))
    tfm = T.Resize((2, 3))(inp)
    assert isinstance(tfm, T.ResizeTransform)
    assert inp.image.shape == (2, 3)
    # calling again starts from the resized image
    tfm2 = T.Resize(4)(inp)
    assert inp.image.shape == (4, 4)
    np.testing.assert_allclose(tfm2.apply_coords(np.array([[3.0, 2.0]])), [[4.0, 4.0]])


def test_augmentation_call_passes_attributes_named_by_get_transform():
    calls = []

    class NeedsSeg(T.Augmentation):
        def get_transform(self, image, sem_seg):
            calls.append((image.shape, sem_seg.shape))
            return T.NoOpTransform()

    class NeedsOther(T.Augmentation):
        def get_transform(self, image, depth):
            return T.NoOpTransform()

    class VarArgs(T.Augmentation):
        def get_transform(self, image, *rest):
            return T.NoOpTransform()

    class Wrong(T.Augmentation):
        def get_transform(self, image):
            return "not a transform"

    inp = T.AugInput(grid(4, 6), sem_seg=grid(4, 6))
    assert isinstance(NeedsSeg()(inp), T.NoOpTransform)
    assert calls == [((4, 6), (4, 6))]
    with pytest.raises(AttributeError, match="needs input attribute 'depth'"):
        NeedsOther()(inp)
    with pytest.raises(TypeError, match="variable-length arguments"):
        VarArgs()(inp)
    with pytest.raises(AssertionError, match="must return an instance of Transform"):
        Wrong()(inp)
    assert inp.image.tolist() == grid(4, 6).tolist()


def test_augmentation_repr_shows_non_default_arguments():
    assert repr(T.RandomFlip()) == "RandomFlip()"
    assert str(T.RandomFlip(0.25)) == "RandomFlip(prob=0.25)"
    assert repr(T.RandomFlip(horizontal=False, vertical=True)) == "RandomFlip(horizontal=False, vertical=True)"
    assert repr(T.Resize(5)) == "Resize(shape=(5, 5))"
    assert repr(T.Resize([3, 4], interp=0)) == "Resize(shape=(3, 4), interp=0)"
    assert repr(T.RandomCrop("relative", (0.5, 0.25))) == "RandomCrop(crop_type='relative', crop_size=(0.5, 0.25))"
    assert repr(T.RandomContrast(0.5, 1.5)) == "RandomContrast(intensity_min=0.5, intensity_max=1.5)"
    assert repr(T.RandomBrightness(1, 2)) == "RandomBrightness(intensity_min=1, intensity_max=2)"
    assert repr(T.RandomSaturation(0.0, 1.0)) == "RandomSaturation(intensity_min=0.0, intensity_max=1.0)"
    assert repr(T.RandomLighting(0.1)) == "RandomLighting(scale=0.1)"
    assert repr(T.RandomExtent((0.5, 1.0), (0.0, 0.0))) == "RandomExtent(scale_range=(0.5, 1.0), shift_range=(0.0, 0.0))"
    assert repr(T.FixedSizeCrop((3, 4))) == "FixedSizeCrop(crop_size=(3, 4))"
    assert repr(T.FixedSizeCrop((3, 4), pad=False, pad_value=0.0)) == "FixedSizeCrop(crop_size=(3, 4), pad=False, pad_value=0.0)"
    assert (
        repr(T.ResizeScale(0.5, 2.0, 10, 20))
        == "ResizeScale(min_scale=0.5, max_scale=2.0, target_height=10, target_width=20)"
    )
    assert repr(T.ResizeShortestEdge(8, 16)) == "ResizeShortestEdge(short_edge_length=(8, 8), max_size=16)"
    assert (
        repr(T.ResizeShortestEdge([4, 8, 12], sample_style="choice"))
        == "ResizeShortestEdge(short_edge_length=[4, 8, 12], sample_style='choice')"
    )
    assert repr(T.RandomRotation(30, expand=False)) == "RandomRotation(angle=(30, 30), expand=False)"


def test_augmentation_list_repr_and_call():
    augs = T.AugmentationList([T.RandomFlip(prob=1.0), T.Resize(2), T.NoOpTransform()])
    assert repr(augs) == "AugmentationList[RandomFlip(prob=1.0), Resize(shape=(2, 2)), NoOpTransform()]"
    assert str(augs) == repr(augs)
    assert repr(T.AugmentationList([])) == "AugmentationList[]"
    inp = T.AugInput(np.array([[0, 255], [0, 255]], dtype=np.uint8))
    tfms = augs(inp)
    assert isinstance(tfms, T.TransformList)
    assert [type(t).__name__ for t in tfms] == ["HFlipTransform", "ResizeTransform", "NoOpTransform"]
    assert inp.image.tolist() == [[255, 0], [255, 0]]
    with pytest.raises(AssertionError):
        T.AugmentationList(["flip"])
    # a list may hold a list
    nested = T.AugmentationList([T.AugmentationList([T.Resize(3)]), T.Resize(1)])
    inp2 = T.AugInput(grid(4, 6))
    out = nested(inp2)
    assert len(out) == 2
    assert inp2.image.shape == (1, 1)


# ---------------------------------------------------------------- built-in augmentations


def test_random_apply_extremes_and_checks():
    image = grid(4, 6)
    always = T.RandomApply(T.Resize((2, 3)), prob=1.0)
    never = T.RandomApply(T.Resize((2, 3)), prob=0.0)
    for _ in range(5):
        assert isinstance(always.get_transform(image), T.ResizeTransform)
        assert isinstance(never.get_transform(image), T.NoOpTransform)
    inp = T.AugInput(grid(4, 6))
    assert isinstance(never(inp), T.NoOpTransform)
    assert inp.image.shape == (4, 6)
    assert isinstance(always(inp), T.ResizeTransform)
    assert inp.image.shape == (2, 3)
    # a plain transform is wrapped
    wrapped = impl_mod.RandomApply(T.HFlipTransform(6), prob=1.0)
    assert isinstance(wrapped.get_transform(image), T.HFlipTransform)
    inp2 = T.AugInput(grid(4, 6))
    assert isinstance(wrapped(inp2), T.HFlipTransform)
    assert inp2.image.tolist() == image[:, ::-1].tolist()
    for bad in (-0.1, 1.5):
        with pytest.raises(AssertionError, match="Probablity must be between 0.0 and 1.0"):
            T.RandomApply(T.NoOpTransform(), prob=bad)
    with pytest.raises(AssertionError):
        T.RandomApply("flip")


def test_random_apply_rand_range():
    aug = T.RandomApply(T.NoOpTransform())
    rand_range = getattr(aug, "_rand_range")
    for _ in range(20):
        assert 0.0 <= rand_range() < 1.0
        assert 2.0 <= rand_range(2.0, 3.0) < 3.0
        assert 0.0 <= T.RandomApply._rand_range(aug, 0.5) < 0.5
    assert rand_range(0.0) == 0.0
    assert rand_range(4.0, 4.0) == 4.0
    many = rand_range(3.0, 3.0, size=[2, 3])
    assert many.shape == (2, 3)
    assert many.tolist() == [[3.0, 3.0, 3.0], [3.0, 3.0, 3.0]]


def test_random_flip():
    image = grid(2, 3)
    h = T.RandomFlip(prob=1.0).get_transform(image)
    assert isinstance(h, T.HFlipTransform)
    assert h.apply_image(image).tolist() == [[2, 1, 0], [5, 4, 3]]
    np.testing.assert_allclose(h.apply_coords(np.array([[0.0, 1.0]])), [[3.0, 1.0]])
    v = T.RandomFlip(prob=1.0, horizontal=False, vertical=True).get_transform(image)
    assert v.apply_image(image).tolist() == [[3, 4, 5], [0, 1, 2]]
    np.testing.assert_allclose(v.apply_coords(np.array([[0.0, 0.5]])), [[0.0, 1.5]])
    assert isinstance(T.RandomFlip(prob=0.0).get_transform(image), T.NoOpTransform)
    with pytest.raises(ValueError, match="Cannot do both horiz and vert"):
        T.RandomFlip(horizontal=True, vertical=True)
    with pytest.raises(ValueError, match="At least one of horiz or vert has to be True"):
        T.RandomFlip(horizontal=False, vertical=False)


def test_resize_and_random_resize():
    image = grid(4, 6)
    assert T.Resize(3).get_transform(image).apply_image(image).shape == (3, 3)
    assert T.Resize([2, 5]).get_transform(image).apply_image(image).shape == (2, 5)
    tfm = T.RandomResize([(2, 3)]).get_transform(image)
    assert isinstance(tfm, T.ResizeTransform)
    assert tfm.apply_image(image).shape == (2, 3)
    shapes = set()
    aug = T.RandomResize([(2, 3), (8, 4)])
    for _ in range(40):
        shapes.add(aug.get_transform(image).apply_image(image).shape)
    assert shapes <= {(2, 3), (8, 4)}
    # interp is handed on
    near = T.Resize((2, 3), interp=0).get_transform(image).apply_image(image)
    assert near.tolist() == [[7, 9, 11], [19, 21, 23]]


@pytest.mark.parametrize(
    "args, expected",
    [
        ((480, 640, 800, 1333), (800, 1067)),
        ((640, 480, 800, 1333), (1067, 800)),
        ((480, 1280, 800, 1333), (500, 1333)),
        ((10, 10, 5, 100), (5, 5)),
        ((10, 20, 10, 20), (10, 20)),
        ((10, 20, 10, 19), (10, 19)),
        ((3, 7, 5, 1000), (5, 12)),
        ((1, 1, 1, 1), (1, 1)),
    ],
)
def test_resize_shortest_edge_get_output_shape(args, expected):
    assert T.ResizeShortestEdge.get_output_shape(*args) == expected
    assert impl_mod.ResizeShortestEdge.get_output_shape(*args) == expected


def test_resize_shortest_edge_get_transform():
    image = grid(4, 6)
    tfm = T.ResizeShortestEdge(8).get_transform(image)
    assert tfm.apply_image(image).shape == (8, 12)
    assert T.ResizeShortestEdge(8, max_size=9).get_transform(image).apply_image(image).shape == (6, 9)
    assert T.ResizeShortestEdge([2, 2]).get_transform(image).apply_image(image).shape == (2, 3)
    choice = T.ResizeShortestEdge([8], sample_style="choice").get_transform(image)
    assert choice.apply_image(image).shape == (8, 12)
    # a sampled size of 0 means no resize
    assert isinstance(T.ResizeShortestEdge(0).get_transform(image), T.NoOpTransform)
    assert isinstance(T.ResizeShortestEdge([0], sample_style="choice").get_transform(image), T.NoOpTransform)
    ranged = T.ResizeShortestEdge([2, 4])
    for _ in range(30):
        assert ranged.get_transform(image).apply_image(image).shape in {(2, 3), (3, 5), (3, 4), (4, 6)}
    with pytest.raises(AssertionError, match="short_edge_length must be two values"):
        T.ResizeShortestEdge([1, 2, 3])
    with pytest.raises(AssertionError):
        T.ResizeShortestEdge(8, sample_style="fixed")


def test_resize_scale_with_fixed_scale():
    image = grid(4, 6)
    # the scaled target box is 8x8: the image fits by width
    assert T.ResizeScale(1.0, 1.0, 8, 8).get_transform(image).apply_image(image).shape == (5, 8)
    assert T.ResizeScale(2.0, 2.0, 4, 6).get_transform(image).apply_image(image).shape == (8, 12)
    assert T.ResizeScale(0.5, 0.5, 4, 6).get_transform(image).apply_image(image).shape == (2, 3)
    ranged = T.ResizeScale(0.5, 2.0, 4, 6)
    for _ in range(20):
        h, w = ranged.get_transform(image).apply_image(image).shape
        assert 2 <= h <= 8
        assert 3 <= w <= 12


def test_random_rotation():
    image = grid(3, 4)
    tfm = T.RandomRotation(90).get_transform(image)
    assert isinstance(tfm, T.RotationTransform)
    assert tfm.apply_image(image).tolist() == [[3, 7, 11], [2, 6, 10], [1, 5, 9], [0, 4, 8]]
    assert isinstance(T.RandomRotation(0).get_transform(image), T.NoOpTransform)
    assert isinstance(T.RandomRotation([360, 360]).get_transform(image), T.NoOpTransform)
    chosen = T.RandomRotation([180], sample_style="choice").get_transform(image)
    assert chosen.apply_image(image).tolist() == [[11, 10, 9, 8], [7, 6, 5, 4], [3, 2, 1, 0]]
    fixed = T.RandomRotation(90, expand=False, center=(0.0, 0.0)).get_transform(image)
    assert fixed.apply_image(image).shape == (3, 4)
    np.testing.assert_allclose(fixed.apply_coords([[0, 0], [4, 3]]), [[0.0, 0.0], [3.0, -4.0]], atol=1e-9)
    # the relative centre (1, 1) is the bottom right corner
    corner = T.RandomRotation(90, expand=False, center=(1.0, 1.0)).get_transform(image)
    np.testing.assert_allclose(corner.apply_coords([[4, 3]]), [[4.0, 3.0]], atol=1e-9)
    with pytest.raises(AssertionError):
        T.RandomRotation(90, sample_style="fixed")


def test_fixed_size_crop():
    image = grid(4, 6)
    # larger than the image: padded at the right and the bottom
    tfms = T.FixedSizeCrop((6, 8)).get_transform(image)
    assert isinstance(tfms, T.TransformList)
    assert len(tfms) == 2
    padded = tfms.apply_image(image)
    assert padded.shape == (6, 8)
    assert padded[:4, :6].tolist() == image.tolist()
    assert set(padded[4:, :].ravel().tolist()) == {128}
    assert set(padded[:, 6:].ravel().tolist()) == {128}
    seg = tfms.apply_segmentation(image)
    assert seg[:4, :6].tolist() == image.tolist()
    assert set(seg[4:, :].ravel().tolist()) == {255}
    custom = T.FixedSizeCrop((5, 6), pad_value=7.0, seg_pad_value=9).get_transform(image)
    assert custom.apply_image(image)[4].tolist() == [7, 7, 7, 7, 7, 7]
    assert custom.apply_segmentation(image)[4].tolist() == [9, 9, 9, 9, 9, 9]
    # without pad the smaller image comes back
    nopad = T.FixedSizeCrop((6, 8), pad=False).get_transform(image)
    assert len(nopad) == 1
    assert nopad.apply_image(image).tolist() == image.tolist()
    # same size: nothing changes
    assert T.FixedSizeCrop((4, 6)).get_transform(image).apply_image(image).tolist() == image.tolist()
    # smaller: a window of the crop size from inside the image
    small = T.FixedSizeCrop((2, 3))
    for _ in range(20):
        out = small.get_transform(image).apply_image(image)
        assert out.shape == (2, 3)
        y0, x0 = divmod(int(out[0, 0]), 6)
        assert 0 <= y0 <= 2 and 0 <= x0 <= 3
        assert out.tolist() == image[y0 : y0 + 2, x0 : x0 + 3].tolist()
    # one side smaller, one larger
    mixed = T.FixedSizeCrop((2, 8)).get_transform(image).apply_image(image)
    assert mixed.shape == (2, 8)
    assert set(mixed[:, 6:].ravel().tolist()) == {128}


def test_random_crop_get_crop_size():
    assert T.RandomCrop("relative", (0.5, 0.25)).get_crop_size((10, 20)) == (5, 5)
    assert T.RandomCrop("relative", (1.0, 1.0)).get_crop_size((7, 9)) == (7, 9)
    assert T.RandomCrop("relative", (0.25, 0.25)).get_crop_size((10, 10)) == (3, 3)
    assert T.RandomCrop("absolute", (4, 30)).get_crop_size((10, 20)) == (4, 20)
    assert T.RandomCrop("absolute", (40, 3)).get_crop_size((10, 20)) == (10, 3)
    assert T.RandomCrop("absolute_range", (5, 5)).get_crop_size((10, 20)) == (5, 5)
    assert T.RandomCrop("absolute_range", (30, 40)).get_crop_size((10, 20)) == (10, 20)
    assert T.RandomCrop("relative_range", (1.0, 1.0)).get_crop_size((10, 20)) == (10, 20)
    ranged = T.RandomCrop("absolute_range", (3, 12))
    rel = impl_mod.RandomCrop("relative_range", (0.5, 0.5))
    for _ in range(30):
        ch, cw = ranged.get_crop_size((10, 20))
        assert 3 <= ch <= 10 and 3 <= cw <= 12
        rh, rw = rel.get_crop_size((10, 20))
        assert 5 <= rh <= 10 and 10 <= rw <= 20
    with pytest.raises(AssertionError):
        T.RandomCrop("absolute_range", (5, 3)).get_crop_size((10, 20))
    with pytest.raises(AssertionError):
        T.RandomCrop("fixed", (5, 3))


def test_random_crop_get_transform():
    image = grid(4, 6)
    full = T.RandomCrop("relative", (1.0, 1.0)).get_transform(image)
    assert isinstance(full, T.CropTransform)
    assert full.apply_image(image).tolist() == image.tolist()
    aug = T.RandomCrop("absolute", (2, 3))
    for _ in range(20):
        tfm = aug.get_transform(image)
        out = tfm.apply_image(image)
        assert out.shape == (2, 3)
        y0, x0 = divmod(int(out[0, 0]), 6)
        assert 0 <= y0 <= 2 and 0 <= x0 <= 3
        assert out.tolist() == image[y0 : y0 + 2, x0 : x0 + 3].tolist()
        np.testing.assert_allclose(tfm.apply_coords(np.array([[x0, y0]], dtype=np.float64)), [[0.0, 0.0]])
    # a crop larger than the image is clipped to it
    assert T.RandomCrop("absolute", (9, 9)).get_transform(image).apply_image(image).tolist() == image.tolist()


def test_random_crop_category_area_constraint():
    image = np.arange(28, dtype=np.uint8).reshape(4, 7)
    sem_seg = np.zeros((4, 7), dtype=np.uint8)
    sem_seg[:, [1, 3, 5, 6]] = 1
    # disabled constraint: a plain random crop
    plain = T.RandomCrop_CategoryAreaConstraint("absolute", (4, 7))
    assert plain.get_transform(image, sem_seg).apply_image(image).tolist() == image.tolist()
    # of the six windows that are two columns wide only the last one holds a single category
    aug = T.RandomCrop_CategoryAreaConstraint("absolute", (4, 2), single_category_max_area=0.75)
    for _ in range(40):
        tfm = aug.get_transform(image, sem_seg)
        assert isinstance(tfm, T.CropTransform)
        seg = tfm.apply_segmentation(sem_seg)
        assert seg.shape == (4, 2)
        assert sorted(set(seg.ravel().tolist())) == [0, 1]
        x0 = int(tfm.apply_image(image)[0, 0])
        assert 0 <= x0 <= 4
        assert tfm.apply_image(image).tolist() == image[:, x0 : x0 + 2].tolist()
    # with one category everywhere no window is valid and a crop is still returned
    flat = np.zeros((4, 7), dtype=np.uint8)
    assert aug.get_transform(image, flat).apply_image(image).shape == (4, 2)
    # through __call__ the input's sem_seg is used and cropped too
    inp = T.AugInput(image.copy(), sem_seg=sem_seg.copy())
    aug(inp)
    assert inp.image.shape == (4, 2)
    assert sorted(set(inp.sem_seg.ravel().tolist())) == [0, 1]


def test_random_extent_with_fixed_range():
    image = grid(4, 6)
    same = T.RandomExtent((1.0, 1.0), (0.0, 0.0)).get_transform(image)
    assert isinstance(same, T.ExtentTransform)
    assert same.apply_image(image).tolist() == image.tolist()
    np.testing.assert_allclose(same.apply_coords(np.array([[6.0, 4.0], [1.0, 2.0]])), [[6.0, 4.0], [1.0, 2.0]], atol=1e-6)
    half = T.RandomExtent((0.5, 0.5), (0.0, 0.0)).get_transform(image)
    assert half.apply_image(image).tolist() == [[7, 8, 9], [13, 14, 15]]
    np.testing.assert_allclose(half.apply_coords(np.array([[3.0, 2.0]])), [[1.5, 1.0]], atol=1e-6)
    double = T.RandomExtent((2.0, 2.0), (0.0, 0.0)).get_transform(image)
    big = double.apply_image(image)
    assert big.shape == (8, 12)
    assert big[2:6, 3:9].tolist() == image.tolist()
    assert set(big[:2].ravel().tolist()) == {0}


def test_color_augmentations_with_fixed_intensity():
    image = np.array([[[10, 20, 30], [50, 60, 70]]], dtype=np.uint8)
    same = T.RandomBrightness(1.0, 1.0).get_transform(image)
    assert same.apply_image(image).tolist() == image.tolist()
    assert T.RandomBrightness(2.0, 2.0).get_transform(image).apply_image(image).tolist() == [
        [[20, 40, 60], [100, 120, 140]]
    ]
    assert set(T.RandomBrightness(0.0, 0.0).get_transform(image).apply_image(image).ravel().tolist()) == {0}
    # brightness above the range saturates at 255
    assert T.RandomBrightness(10.0, 10.0).get_transform(image).apply_image(image).tolist() == [
        [[100, 200, 255], [255, 255, 255]]
    ]
    # contrast 0 leaves the mean (40), contrast 1 the image
    assert set(T.RandomContrast(0.0, 0.0).get_transform(image).apply_image(image).ravel().tolist()) == {40}
    assert T.RandomContrast(1.0, 1.0).get_transform(image).apply_image(image).tolist() == image.tolist()
    assert T.RandomContrast(2.0, 2.0).get_transform(image).apply_image(image).tolist() == [
        [[0, 0, 20], [60, 80, 100]]
    ]
    # saturation 0 gives the grey value 0.299 R + 0.587 G + 0.114 B in every channel
    grey = T.RandomSaturation(0.0, 0.0).get_transform(image).apply_image(image)
    assert grey.tolist() == [[[18, 18, 18], [58, 58, 58]]]
    assert T.RandomSaturation(1.0, 1.0).get_transform(image).apply_image(image).tolist() == image.tolist()
    # lighting with scale 0 adds nothing
    assert T.RandomLighting(0.0).get_transform(image).apply_image(image).tolist() == image.tolist()
    # colour augmentations leave coordinates and segmentation alone
    tfm = T.RandomContrast(0.5, 1.5).get_transform(image)
    assert tfm.apply_coords(np.array([[1.0, 2.0]])).tolist() == [[1.0, 2.0]]
    assert tfm.apply_segmentation(np.array([[1, 2]], dtype=np.uint8)).tolist() == [[1, 2]]
    grey_image = grid(2, 2)
    with pytest.raises(AssertionError, match="RandomSaturation only works on RGB images"):
        T.RandomSaturation(0.5, 1.5).get_transform(grey_image)
    with pytest.raises(AssertionError, match="RandomLighting only works on RGB images"):
        T.RandomLighting(0.1).get_transform(grey_image)


def test_min_iou_random_crop():
    image = np.zeros((20, 30, 3), dtype=np.uint8)
    aug = T.MinIoURandomCrop()
    assert isinstance(aug.get_transform(image, None), T.NoOpTransform)
    # no min IoU to choose: only "keep the image" and "any crop" remain
    boxes = np.array([[5.0, 5.0, 25.0, 15.0]], dtype=np.float32)
    free = T.MinIoURandomCrop(min_ious=())
    kinds = set()
    for _ in range(40):
        tfm = free.get_transform(image, boxes)
        assert isinstance(tfm, (T.NoOpTransform, T.CropTransform))
        kinds.add(isinstance(tfm, T.CropTransform))
        h, w = tfm.apply_image(image).shape[:2]
        assert 5 <= h <= 20 and 8 <= w <= 30
    # with a min IoU of 1 a crop must cover the box exactly or the image is kept whole
    whole = np.array([[0.0, 0.0, 30.0, 20.0]], dtype=np.float32)
    strict = impl_mod.MinIoURandomCrop(min_ious=(1.0, 1.0, 1.0, 1.0), mode_trials=3, crop_trials=2)
    for _ in range(10):
        tfm = strict.get_transform(image, whole)
        assert tfm is None or isinstance(tfm, (T.NoOpTransform, T.CropTransform))
