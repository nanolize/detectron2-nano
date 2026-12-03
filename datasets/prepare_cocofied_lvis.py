#!/usr/bin/env python3
import copy
import json
import os

# Rows: LVIS synset, COCO category id. After
# https://github.com/lvis-dataset/lvis-api/blob/master/data/coco_to_synset.json
_SYNSET_ROWS = """
person.n.01 1
bicycle.n.01 2
car.n.01 3
motorcycle.n.01 4
airplane.n.01 5
bus.n.01 6
train.n.01 7
truck.n.01 8
boat.n.01 9
traffic_light.n.01 10
fireplug.n.01 11
stop_sign.n.01 13
parking_meter.n.01 14
bench.n.01 15
bird.n.01 16
cat.n.01 17
dog.n.01 18
horse.n.01 19
sheep.n.01 20
beef.n.01 21
elephant.n.01 22
bear.n.01 23
zebra.n.01 24
giraffe.n.01 25
backpack.n.01 27
umbrella.n.01 28
bag.n.04 31
necktie.n.01 32
bag.n.06 33
frisbee.n.01 34
ski.n.01 35
snowboard.n.01 36
ball.n.06 37
kite.n.03 38
baseball_bat.n.01 39
baseball_glove.n.01 40
skateboard.n.01 41
surfboard.n.01 42
tennis_racket.n.01 43
bottle.n.01 44
wineglass.n.01 46
cup.n.01 47
fork.n.01 48
knife.n.01 49
spoon.n.01 50
bowl.n.03 51
banana.n.02 52
apple.n.01 53
sandwich.n.01 54
orange.n.01 55
broccoli.n.01 56
carrot.n.01 57
frank.n.02 58
pizza.n.01 59
doughnut.n.02 60
cake.n.03 61
chair.n.01 62
sofa.n.01 63
pot.n.04 64
bed.n.01 65
dining_table.n.01 67
toilet.n.02 70
television_receiver.n.01 72
laptop.n.01 73
mouse.n.04 74
remote_control.n.01 75
computer_keyboard.n.01 76
cellular_telephone.n.01 77
microwave.n.02 78
oven.n.01 79
toaster.n.02 80
sink.n.01 81
electric_refrigerator.n.01 82
book.n.01 84
clock.n.01 85
vase.n.01 86
scissors.n.01 87
teddy.n.01 88
hand_blower.n.01 89
toothbrush.n.01 90
"""
COCO_SYNSET_CATEGORIES = [
    {"synset": synset, "coco_cat_id": int(cat_id)}
    for synset, cat_id in (row.split() for row in _SYNSET_ROWS.strip().split("\n"))
]


def cocofy_lvis(input_filename, output_filename):
    """
    Writes the LVIS json file without the categories that COCO does not have, and with COCO's
    (non-contiguous) ids for the others, so that lvis-api can evaluate COCO AP on it.
    """
    with open(input_filename, "r") as f:
        lvis_json = json.load(f)

    lvis_annos = lvis_json.pop("annotations")
    cocofied_lvis = copy.deepcopy(lvis_json)
    lvis_json["annotations"] = lvis_annos

    synset_to_coco_cat_id = {x["synset"]: x["coco_cat_id"] for x in COCO_SYNSET_CATEGORIES}
    # LVIS category id -> COCO category id, None for the categories to drop
    coco_cat_ids = {
        cat["id"]: synset_to_coco_cat_id.get(cat["synset"]) for cat in lvis_json["categories"]
    }
    used_coco_cat_ids = set()

    new_annos = []
    for ann in lvis_annos:
        coco_cat_id = coco_cat_ids[ann["category_id"]]
        if coco_cat_id is None:
            continue
        new_ann = copy.deepcopy(ann)
        new_ann["category_id"] = coco_cat_id
        new_ann["id"] = len(new_annos) + 1
        new_annos.append(new_ann)
        used_coco_cat_ids.add(coco_cat_id)
    cocofied_lvis["annotations"] = new_annos

    for image in cocofied_lvis["images"]:
        for key in ["not_exhaustive_category_ids", "neg_category_ids"]:
            image[key] = [
                coco_cat_ids[cat_id] for cat_id in image[key] if coco_cat_ids[cat_id] is not None
            ]
            used_coco_cat_ids.update(image[key])

    new_categories = []
    for cat in lvis_json["categories"]:
        coco_cat_id = coco_cat_ids[cat["id"]]
        if coco_cat_id in used_coco_cat_ids:
            new_cat = copy.deepcopy(cat)
            new_cat["id"] = coco_cat_id
            new_categories.append(new_cat)
    cocofied_lvis["categories"] = new_categories

    with open(output_filename, "w") as f:
        json.dump(cocofied_lvis, f)
    print("{} is COCOfied and stored in {}.".format(input_filename, output_filename))


if __name__ == "__main__":
    dataset_dir = os.path.join(os.getenv("DETECTRON2_DATASETS", "datasets"), "lvis")
    for s in ["lvis_v0.5_train", "lvis_v0.5_val"]:
        print("Start COCOfing {}.".format(s))
        cocofy_lvis(
            os.path.join(dataset_dir, "{}.json".format(s)),
            os.path.join(dataset_dir, "{}_cocofied.json".format(s)),
        )
