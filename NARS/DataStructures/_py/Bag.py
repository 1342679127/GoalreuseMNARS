"""Deterministic, priority-sorted storage used by both NARS control paths.

Historically ``Bag`` split its contents into priority buckets and used a
``Distributor`` (and, for some bags, random indexing) to choose a bucket. A
bag is now one stable list sorted by budget priority. Every selection is made
from that list: the first item is always the highest-priority item and the
last item is always the lowest-priority item.
"""

from collections import OrderedDict
from typing import Any, Callable, Union

from pynars.Config import Config
from pynars.Narsese import Item
from pynars.NAL.Functions.BudgetFunctions import Budget_decay, Budget_merge


class Bag:
    class LUT:
        def __init__(self, key=None, *args, **kwargs):
            self.lut = OrderedDict(*args, **kwargs)
            self.key = key

        def get(self, key, default=None):
            if self.key is not None:
                key = self.key(key)
            return self.lut.get(hash(key), default)

        def pop(self, key, default=None):
            if self.key is not None:
                key = self.key(key)
            return self.lut.pop(hash(key), default)

        def __getitem__(self, key):
            if self.key is not None:
                key = self.key(key)
            return self.lut[hash(key)]

        def __setitem__(self, key, value):
            if self.key is not None:
                key = self.key(key)
            self.lut[hash(key)] = value

        def __contains__(self, item: object) -> bool:
            return hash(item) in self.lut

        def __len__(self):
            return len(self.lut)

        def clear(self):
            self.lut.clear()

    def __init__(
        self,
        capacity: int,
        n_buckets: int = None,
        take_in_order: bool = True,
        key: Callable[[Item], Any] = None,
    ) -> None:
        """Create a capacity-bounded, descending-priority list.

        ``n_buckets`` and ``take_in_order`` remain accepted only for source
        compatibility with the old Bag API. Buckets and random selection are
        deliberately not used.
        """
        self.capacity = capacity
        self.item_lut = self.LUT(key=key)
        self.items = []
        self.n_levels = n_buckets if n_buckets is not None else Config.num_buckets
        self.busyness = 0.5

    @staticmethod
    def get_priority(item: Item) -> float:
        budget = getattr(item, "budget", None)
        return budget.priority if budget is not None else 0.0

    def _sort(self) -> None:
        """Keep highest priority first while preserving insertion order on ties."""
        self.items.sort(key=self.get_priority, reverse=True)

    def _remove_item(self, item: Item) -> bool:
        for index, candidate in enumerate(self.items):
            if candidate is item:
                self.items.pop(index)
                return True
        return False

    def compute_composite_score(self, item, current_cycle=0):
        """Return the existing working-memory score based on priority."""
        return self.get_priority(item)

    def put_batch(self, new_items: list, current_cycle: int = 0) -> list:
        """Insert a batch and retain the highest-scoring ``capacity`` items."""
        existing_items = list(self.items)
        scored = [
            (item, self.compute_composite_score(item, current_cycle))
            for item in existing_items + new_items
        ]
        scored.sort(key=lambda entry: entry[1], reverse=True)

        kept = scored[:self.capacity]
        eliminated = [item for item, _ in scored[self.capacity:]]

        self.item_lut.clear()
        self.items.clear()
        for item, _ in kept:
            self.put(item)
        return eliminated

    def take(self, remove: bool = True) -> Union[Item, None]:
        """Return the highest-priority item from the sorted list."""
        if not self.items:
            return None
        self._sort()  # priorities can be updated by callers while stored
        item = self.items[0]
        if remove:
            self.items.pop(0)
            self.item_lut.pop(item)
        return item

    def take_by_key(self, key, remove: bool = True) -> Union[Item, None]:
        item = self.item_lut.get(key, None)
        if item is not None and remove:
            self.item_lut.pop(key)
            self._remove_item(item)
        return item

    def take_min(self, remove: bool = True) -> Union[Item, None]:
        """Return the lowest-priority item from the sorted list."""
        if not self.items:
            return None
        self._sort()
        item = self.items[-1]
        if remove:
            self.items.pop()
            self.item_lut.pop(item)
        return item

    def take_max(self, remove: bool = True) -> Union[Item, None]:
        """Return the highest-priority item from the sorted list."""
        # ★ Bug 2 修复：子类（如 Channel）覆盖了 take() 时不接受 remove 参数，
        # self.take(remove) 会走 MRO 找到子类 take() 导致 TypeError。
        # 强制走 Bag.take。
        return Bag.take(self, remove)

    def put(self, item: Item, key=None):
        if key is None:
            key = item

        old_item = self.take_by_key(key, remove=False)
        if old_item is not None:
            Budget_merge(old_item.budget, item.budget)
            self._sort()
            return None

        self._sort()
        item_popped = None
        if len(self.items) >= self.capacity:
            lowest = self.items[-1]
            if self.get_priority(item) >= self.get_priority(lowest):
                self.items.pop()
                self.item_lut.pop(lowest)
                item_popped = lowest
            else:
                return item

        self.item_lut[key] = item
        self.items.append(item)
        self._sort()
        return item_popped

    def put_back(self, item: Item, key=None):
        Budget_decay(item.budget)
        return self.put(item, key)

    @classmethod
    def decay(cls, item: Item):
        Budget_decay(item.budget)

    @classmethod
    def merge(cls, item_base: Item, item_merged: Item):
        Budget_merge(item_base.budget, item_merged.budget)

    def count(self):
        return len(self.items)

    def __contains__(self, item):
        return item in self.item_lut

    def __iter__(self):
        self._sort()
        return iter(self.items)

    def __len__(self):
        return len(self.item_lut)

    def reset(self):
        self.item_lut.clear()
        self.items.clear()

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__}: #items={len(self)}, capacity={self.capacity}>"
