# Inputs at the edges of Instances that the tests leave open; each function gives one input.
import torch

from detectron2.structures import Boxes, Instances


def show(inst):
    out = {}
    for name, value in inst.get_fields().items():
        if isinstance(value, Boxes):
            value = value.tensor
        if isinstance(value, torch.Tensor):
            value = value.tolist()
        out[name] = value
    return [list(inst.image_size), sorted(out.items())]


def scenario_get_missing_field():
    return Instances((3, 4), labels=["a", "b"]).get("scores")


def scenario_get_on_instances_without_fields():
    return Instances((3, 4)).get("scores")


def scenario_remove_missing_field():
    return Instances((3, 4), labels=["a", "b"]).remove("scores")


def scenario_remove_same_field_twice():
    inst = Instances((3, 4), labels=["a", "b"])
    inst.remove("labels")
    return inst.remove("labels")


def scenario_has_after_remove_and_set_again():
    inst = Instances((3, 4), labels=["a", "b"])
    seen = [inst.has("labels")]
    inst.remove("labels")
    seen.append(inst.has("labels"))
    inst.set("labels", ["c"])
    seen.append(inst.has("labels"))
    seen.append(len(inst))
    return seen


def scenario_entry_added_to_get_fields_result():
    inst = Instances((3, 4), labels=["a", "b"])
    inst.get_fields()["ids"] = [1, 2]
    return [inst.has("ids"), inst.ids, str(inst)]


def scenario_image_size_given_as_list():
    inst = Instances([3, 4], ids=[1])
    return [inst.image_size, str(inst)]


def scenario_str_of_single_empty_list_field():
    return str(Instances((0, 0), ids=[]))


def scenario_str_of_nested_list_field():
    return str(Instances((5, 6), polygons=[[1.0, 2.0], [3.0]], names=["x", "y"]))


def scenario_str_after_int_index():
    return str(Instances((5, 6), names=["x", "y", "z"])[1])


def scenario_membership_test_with_in():
    return "ids" in Instances((5, 6), ids=[1, 2])


def scenario_list_conversion_of_instances():
    return list(Instances((5, 6), ids=[1, 2]))


def scenario_len_after_all_fields_removed():
    inst = Instances((5, 6), ids=[1, 2], names=["x", "y"])
    inst.remove("ids")
    inst.remove("names")
    return len(inst)


def scenario_set_second_field_longer_than_first():
    inst = Instances((5, 6), ids=[1, 2])
    inst.set("names", ["x", "y", "z"])
    return show(inst)


def scenario_set_tensor_field_shorter_than_list_field():
    inst = Instances((5, 6), ids=[1, 2])
    inst.scores = torch.zeros(1, 2)
    return show(inst)


def scenario_zero_length_fields_of_three_kinds():
    inst = Instances((5, 6), ids=[], scores=torch.zeros(0), boxes=Boxes(torch.zeros(0, 4)))
    return [len(inst), show(inst)]


def scenario_index_list_of_ints_on_tensor_fields():
    inst = Instances((5, 6), scores=torch.tensor([0.5, 0.25, 0.125]), ids=torch.tensor([7, 8, 9]))
    return show(inst[[2, 0]])


def scenario_index_reversed_slice_on_list_field():
    return show(Instances((5, 6), names=["x", "y", "z"])[::-1])


def scenario_index_empty_slice_on_list_field():
    picked = Instances((5, 6), names=["x", "y", "z"])[1:1]
    return [len(picked), show(picked)]


def scenario_index_int_equal_to_length():
    return Instances((5, 6), names=["x", "y", "z"])[3]


def scenario_index_int_below_negative_length():
    return Instances((5, 6), names=["x", "y", "z"])[-4]


def scenario_index_int_on_instances_without_fields():
    return Instances((5, 6))[0]


def scenario_index_slice_on_instances_without_fields():
    return show(Instances((5, 6))[0:1])


def scenario_index_boolean_mask_of_boxes_and_scores():
    inst = Instances(
        (5, 6),
        boxes=Boxes(torch.tensor([[0.0, 0.0, 1.0, 1.0], [1.0, 1.0, 2.0, 3.0]])),
        scores=torch.tensor([0.5, 0.75]),
    )
    return show(inst[inst.scores > 0.6])


def scenario_index_twice_int_then_int():
    inst = Instances((5, 6), scores=torch.tensor([0.5, 0.75, 1.0]))
    return show(inst[2][0])


def scenario_cat_field_missing_in_second():
    first = Instances((2, 2), ids=[1], names=["x"])
    second = Instances((2, 2), ids=[2])
    return show(Instances.cat([first, second]))


def scenario_cat_extra_field_in_second():
    first = Instances((2, 2), ids=[1])
    second = Instances((2, 2), ids=[2], names=["y"])
    return show(Instances.cat([first, second]))


def scenario_cat_first_without_fields():
    first = Instances((2, 2))
    second = Instances((2, 2), ids=[2], names=["y"])
    return show(Instances.cat([first, second]))


def scenario_cat_two_without_fields():
    return show(Instances.cat([Instances((2, 2)), Instances((2, 2))]))


def scenario_cat_empty_list():
    return Instances.cat([])


def scenario_cat_tuple_of_instances():
    first = Instances((2, 2), ids=[1])
    second = Instances((2, 2), ids=[2, 3])
    return show(Instances.cat((first, second)))


def scenario_cat_list_holding_a_dict():
    return Instances.cat([Instances((2, 2), ids=[1]), {"ids": [2]}])


def scenario_cat_different_image_sizes():
    return Instances.cat([Instances((2, 2), ids=[1]), Instances((2, 3), ids=[2])])


def scenario_cat_string_fields():
    return Instances.cat([Instances((2, 2), text="ab"), Instances((2, 2), text="cd")])


def scenario_cat_dict_fields():
    return Instances.cat([Instances((2, 2), meta={"a": 1}), Instances((2, 2), meta={"b": 2})])


def scenario_cat_same_instances_three_times():
    inst = Instances((2, 2), ids=[1, 2], scores=torch.tensor([0.5, 0.25]))
    return show(Instances.cat([inst, inst, inst]))


def scenario_cat_boxes_with_empty_boxes():
    first = Instances((4, 4), boxes=Boxes(torch.zeros(0, 4)))
    second = Instances((4, 4), boxes=Boxes(torch.tensor([[0.0, 1.0, 2.0, 3.0]])))
    out = Instances.cat([first, second])
    return [len(out), show(out)]


def scenario_cat_then_index_then_cat_again():
    first = Instances((4, 4), ids=torch.tensor([1, 2]))
    second = Instances((4, 4), ids=torch.tensor([3]))
    joined = Instances.cat([first, second])
    return show(Instances.cat([joined[1:], joined[0]]))


def scenario_to_float64_with_list_and_int_tensor_fields():
    inst = Instances((4, 4), ids=torch.tensor([1, 2]), names=["x", "y"])
    out = inst.to(torch.float64)
    return [str(out.ids.dtype), show(out)]


def scenario_to_cpu_called_twice():
    inst = Instances((4, 4), boxes=Boxes(torch.tensor([[0.0, 1.0, 2.0, 3.0]])), names=["x"])
    out = inst.to("cpu").to("cpu")
    return [str(out.boxes.tensor.device), show(out)]
