# Copyright (c) Facebook, Inc. and its affiliates.
import random
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional
import torch
from torch import nn

SampledData = Any
ModelOutput = Any


class ScoreBasedFilter:
    def __init__(self, min_score: float = 0.8):
        self.min_score = min_score

    def __call__(self, model_output: ModelOutput) -> ModelOutput:
        for output in model_output:
            instances = output["instances"]
            if instances.has("scores"):
                output["instances"] = instances[instances.scores >= self.min_score]
        return model_output


class InferenceBasedLoader:
    """Yields annotation batches sampled from what `model` predicts on the images of `data_loader`."""

    def __init__(
        self,
        model: nn.Module,
        data_loader: Iterable[List[Dict[str, Any]]],
        data_sampler: Optional[Callable[[ModelOutput], List[SampledData]]] = None,
        data_filter: Optional[Callable[[ModelOutput], ModelOutput]] = None,
        shuffle: bool = True,
        batch_size: int = 4,
        inference_batch_size: int = 4,
        drop_last: bool = False,
        category_to_class_mapping: Optional[dict] = None,
    ):
        """
        `data_loader` batches hold dicts with "images" ([N, C, H, W]) and "categories";
        `batch_size` is that of the produced data, `inference_batch_size` that of the model inputs.
        """
        self.model = model
        self.model.eval()
        self.data_loader = data_loader
        self.data_sampler = data_sampler
        self.data_filter = data_filter
        self.shuffle = shuffle
        self.batch_size = batch_size
        self.inference_batch_size = inference_batch_size
        self.drop_last = drop_last
        if category_to_class_mapping is None:
            category_to_class_mapping = {}
        self.category_to_class_mapping = category_to_class_mapping

    def __iter__(self) -> Iterator[List[SampledData]]:
        for batch in self.data_loader:
            images_and_categories = [
                {"image": image, "category": category}
                for element in batch
                for image, category in zip(element["images"], element["categories"])
            ]
            if not images_and_categories:
                continue
            if self.shuffle:
                random.shuffle(images_and_categories)
            yield from self._produce_data(images_and_categories)

    def _produce_data(
        self, images_and_categories: List[Dict[str, Any]]
    ) -> Iterator[List[SampledData]]:
        data_batches = []
        images_and_categories = list(images_and_categories)
        for start in range(0, len(images_and_categories), self.inference_batch_size):
            batch = [
                {"image": entry["image"].to(self.model.device), "category": entry["category"]}
                for entry in images_and_categories[start : start + self.inference_batch_size]
            ]
            with torch.no_grad():
                data = self.model(batch)
            for output, entry in zip(data, batch):
                assert len(entry["image"].shape) == 3
                output["image"] = entry["image"]
                instance_class = self.category_to_class_mapping.get(entry["category"], 0)
                output["instances"].dataset_classes = torch.tensor(
                    [instance_class] * len(output["instances"])
                )
            if self.data_filter is not None:
                data = self.data_filter(data)
            if self.data_sampler is not None:
                data = self.data_sampler(data)
            data_batches.extend(d for d in data if len(d["instances"]))
            if len(data_batches) >= self.batch_size:
                yield data_batches[: self.batch_size]
                data_batches = data_batches[self.batch_size :]
        if not self.drop_last and data_batches:
            yield data_batches
