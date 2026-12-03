#!/usr/bin/env python
# Converts a torchvision ResNet checkpoint to a detectron2 one:
#   ./convert-torchvision-to-d2.py resnet50.pth r50.pkl
# To use the result, set MODEL.WEIGHTS to it, MODEL.PIXEL_MEAN: [123.675, 116.280, 103.530],
# MODEL.PIXEL_STD: [58.395, 57.120, 57.375], MODEL.RESNETS.STRIDE_IN_1X1: False,
# MODEL.RESNETS.DEPTH to the depth of the network and INPUT.FORMAT: "RGB".

import pickle as pkl
import sys

import torch

if __name__ == "__main__":
    obj = torch.load(sys.argv[1], map_location="cpu")

    newmodel = {}
    for old_k in list(obj.keys()):
        k = old_k if "layer" in old_k else "stem." + old_k
        for t in [1, 2, 3, 4]:
            k = k.replace(f"layer{t}", f"res{t + 1}")
        for t in [1, 2, 3]:
            k = k.replace(f"bn{t}", f"conv{t}.norm")
        k = k.replace("downsample.0", "shortcut").replace("downsample.1", "shortcut.norm")
        print(old_k, "->", k)
        newmodel[k] = obj.pop(old_k).detach().numpy()

    with open(sys.argv[2], "wb") as f:
        pkl.dump({"model": newmodel, "__author__": "torchvision", "matching_heuristics": True}, f)
    if obj:
        print("Unconverted keys:", obj.keys())
