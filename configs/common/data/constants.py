constants = dict(
    imagenet_rgb256_mean=[123.675, 116.28, 103.53],
    imagenet_rgb256_std=[58.395, 57.12, 57.375],
    imagenet_bgr256_mean=[103.530, 116.280, 123.675],
    # Detectron1 and MSRA pretrained models have the std ([57.375, 57.120, 58.395]) absorbed
    # into their conv1 weights, so they need std 1.
    imagenet_bgr256_std=[1.0, 1.0, 1.0],
)
