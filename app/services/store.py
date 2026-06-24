from __future__ import annotations

from app.domain.models import DatasetKnowledgeBase


class DatasetRegistry:
    def __init__(self) -> None:
        self._items: dict[str, DatasetKnowledgeBase] = {}

    def put(self, knowledge_base: DatasetKnowledgeBase) -> None:
        self._items[knowledge_base.dataset_id] = knowledge_base

    def get(self, dataset_id: str) -> DatasetKnowledgeBase | None:
        return self._items.get(dataset_id)

    def list(self) -> list[DatasetKnowledgeBase]:
        return list(self._items.values())


REGISTRY = DatasetRegistry()
