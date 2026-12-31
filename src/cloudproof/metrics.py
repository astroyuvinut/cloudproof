from dataclasses import dataclass

import torch

from cloudproof.data import IGNORE


@dataclass
class WaterScore:
    hit: int = 0
    false_alarm: int = 0
    miss: int = 0

    def add(self, water: torch.Tensor, label: torch.Tensor) -> None:
        known = label != IGNORE
        real = label == 1
        self.hit += int((water & real).sum())
        self.false_alarm += int((water & ~real & known).sum())
        self.miss += int((~water & real).sum())

    @property
    def iou(self) -> float:
        total = self.hit + self.false_alarm + self.miss
        return self.hit / total if total else float("nan")

    @property
    def precision(self) -> float:
        total = self.hit + self.false_alarm
        return self.hit / total if total else float("nan")

    @property
    def recall(self) -> float:
        total = self.hit + self.miss
        return self.hit / total if total else float("nan")
