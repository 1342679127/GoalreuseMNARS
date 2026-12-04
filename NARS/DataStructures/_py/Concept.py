# pynars/NARS/DataStructures/_py/Concept.py

from typing import Tuple, Type, List, Union
from pynars.NAL.Functions import Or
from pynars.NAL.Functions.Tools import calculate_solution_quality, distribute_budget_among_links
from pynars.NAL.Functions.BudgetFunctions import Budget_merge
from pynars.Narsese import Belief, Task, Item, Budget, Sentence, Term, Task, Judgement, Goal
from pynars.Narsese._py.Sentence import Quest, Question
from .Link import *
from .Table import Table
from .Bag import Bag
from pynars.Config import Config, Enable
from pynars.Narsese import place_holder


class Concept(Item):
    '''Ref: OpenNARS 3.0.4 Concept.java'''

    task_links: Bag
    term_links: Bag

    question_table: Table
    quest_table: Table
    executable_preconditions: Table
    belief_table: Table
    general_executable_preconditions: Table
    desire_table: Table

    termLinkTemplates: List[TermLink]
    _subterms: List[Term]

    def __init__(self, term: Term, budget: Budget, capacity_table: int = None) -> None:
        super().__init__(hash(term), budget)
        self._term = term

        capacity_table = Config.capacity_table if capacity_table is None else capacity_table
        nlevels_term_link_bag = Config.nlevels_term_link
        capacity_term_link_bag = Config.capacity_term_link
        nlevels_task_link_bag = Config.nlevels_task_link
        capacity_task_link_bag = Config.capacity_task_link

        self._term = term
        self.belief_table = Table(capacity_table)
        self.desire_table = Table(capacity_table)
        self.question_table = Table(capacity_table)
        self.quest_table = Table(capacity_table)
        self.term_links = Bag(capacity_term_link_bag, nlevels_term_link_bag)
        self.task_links = Bag(capacity_task_link_bag, nlevels_task_link_bag)

        self.executable_preconditions = Table(capacity_table)
        self.general_executable_preconditions = Table(capacity_table)

        self.task_links = Bag(Config.capacity_task_link, Config.nlevels_task_link)
        self.term_links = Bag(Config.capacity_term_link, Config.nlevels_term_link)

        # ---- 统计属性 ----
        self.out_degree = 0
        self.in_degree = 0
        self.global_utility = 0.0
        self.local_stats = {}        # context_id -> {'n': 0, 'q': 0.0}

        # ---- 短期记忆新鲜度 ----
        self.storage_budget = 1.0
        self.last_used_cycle = 0

        # ---- 长期记忆：线性用进废退 ----
        Q = budget.priority
        self.original_q = Q                       # 兼容旧引用
        self.peak_q = Q                           # 峰值 = 原始 Q 值
        self.baseline_q = Q * 0.25                # 保底 = Q × 0.25
        self.current_q = self.baseline_q          # 当前值 = 保底
        self.use_count = 0                        # 被使用次数
        self.last_reset_cycle = 0
        self.in_long_term = False

        # ---- UCB 统计 ----
        self.total_reward_ucb = 0.0
        self.visit_count = 0                      # 概念被选中的次数（N_parent）
        # ===== 新增：后宫选根机制标签 =====
        self.is_named = False   # 是否有资格当正宫（正宫池入场券）
        self.is_virgin = False  # 是否是处女（刚入宫，拥有绝对插队权）



    @property
    def term(self) -> Term:
        return self._term

    def get_belief(self) -> Belief:
        if Enable.temporal_reasoning:
            raise
        return self.belief_table.first()

    def match_belief(self, sentence: Union[Judgement, Question, Goal]) -> Belief:
        belief_table: List[Task] = self.belief_table
        if len(belief_table) == 0:
            return None
        qualities = [(calculate_solution_quality(sentence, task.sentence), task) for task in belief_table]
        _, item_max = max(qualities, key=lambda quality: quality[0])
        return item_max

    def add_belief(self, task: Task) -> Union[Judgement, None]:
        self.belief_table.add(task, task.truth.c)

    def get_desire(self, task: Task) -> Union[Judgement, None]:
        self.desire_table.first(task, task.truth.c)

    def match_desire(self, goal: Goal) -> Task:
        desire_table: List[Task] = self.desire_table
        if len(desire_table) == 0:
            return None
        qualities = [(calculate_solution_quality(goal, task.sentence), task) for task in desire_table]
        _, item_max = max(qualities, key=lambda quality: quality[0])
        return item_max

    def add_desire(self, task: Task) -> Union[Task, None]:
        self.desire_table.add(task, task.truth.c)

    def accept(self, task: Task, concepts: Bag = None, conceptualize: bool = True):
        if concepts is None:
            return
        budget = task.budget
        if budget.is_above_thresh:
            if conceptualize:
                concept = Concept._conceptualize(concepts, self.term, budget)
                if concept is None:
                    return
            self._build_task_links(concepts, task)
            self._build_term_links(concepts, task, budget)

    def update_priority(self, p, concepts: Bag):
        concepts.take_by_key(key=self, remove=True)
        self.budget.priority = Or(self.budget.priority, p)
        concepts.put(item=self)

    def update_durability(self, d, concepts: Bag):
        concepts.take_by_key(key=self, remove=True)
        self.budget.durability = (Config.concept_update_durability_weight * d
                                  + (1 - Config.concept_update_durability_weight) * self.budget.durability)
        concepts.put(item=self)

    def update_quality(self, q, concepts: Bag):
        concepts.take_by_key(key=self, remove=True)
        self.budget.quality = (Config.concept_update_quality_weight * q
                               + (1 - Config.concept_update_quality_weight) * self.budget.quality)
        concepts.put(item=self)

    def _build_task_links(self, concepts: Bag, task: Task):
        budget = task.budget
        task_link = TaskLink(self, task, budget, True, index=[])
        self._insert_task_link(task_link, concepts)
        if self.term.is_atom:
            return
        sub_budget = budget.distribute(self.term.count() - 1)
        for term in self.term.components:
            if term == place_holder:
                continue
            concept = Concept._conceptualize(concepts, term, sub_budget)
            if concept is None:
                continue
            indices = Link.get_index(self.term, term)
            for index in indices:
                task_link = TaskLink(concept, task, sub_budget, index=index)
                concept._insert_task_link(task_link, concepts)

    def _build_term_links(self, concepts: Bag, task: Task, sub_budget: Budget):
        if self.term.is_atom:
            return
        if not sub_budget.is_above_thresh:
            return

        def traverse_and_link(current_term, parent_concept):
            if current_term.is_atom:
                sub_concept = Concept._conceptualize(concepts, current_term, sub_budget)
                if sub_concept is not None:
                    parent_concept._insert_term_link(
                        TermLink(parent_concept, sub_concept, sub_budget, True, index=[]),
                        concepts
                    )
                    sub_concept._insert_term_link(
                        TermLink(sub_concept, parent_concept, sub_budget, False, index=[]),
                        concepts
                    )
                return
            if current_term.is_statement or current_term.is_compound:
                for sub_term in current_term.terms:
                    traverse_and_link(sub_term, parent_concept)
                return
            if hasattr(current_term, 'is_operation') and current_term.is_operation:
                if hasattr(current_term, 'terms') and current_term.terms:
                    for arg in current_term.terms:
                        traverse_and_link(arg, parent_concept)
                return
            if hasattr(current_term, 'terms') and current_term.terms:
                for sub_term in current_term.terms:
                    traverse_and_link(sub_term, parent_concept)

        for component in self.term.components:
            traverse_and_link(component, self)

    def _insert_task_link(self, task_link: TaskLink, concepts: Bag):
        self.task_links.put(task_link)
        # ★ 度中心性增量
        self.out_degree += 1
        target = task_link.target
        if hasattr(target, 'inc_in_degree'):
            target.inc_in_degree()
        self.update_priority(task_link.budget.priority, concepts)
        self.update_durability(task_link.budget.durability, concepts)

    def _insert_term_link(self, term_link: TermLink, concepts: Bag):
        self.term_links.put(term_link)
        # ★ 度中心性增量
        self.out_degree += 1
        target = term_link.target
        if hasattr(target, 'inc_in_degree'):
            target.inc_in_degree()
        self.update_priority(term_link.budget.priority, concepts)
        self.update_durability(term_link.budget.durability, concepts)

    @classmethod
    def _conceptualize(cls, concepts: Bag, term: Term, budget: Budget):
        if Enable.temporal_reasoning:
            raise
        if term.is_var:
            return None
        concept = concepts.take_by_key(term, True)
        if concept is not None:
            Budget_merge(concept.budget, budget)
        else:
            concept = Concept(term, budget)
        concept_popped = concepts.put_back(concept)
        if concept_popped is not None and concept == concept_popped:
            concept = None
        return concept

    # ---- 短期记忆新鲜度 ----
    def refresh_storage_budget(self, current_cycle: int):
        self.storage_budget = 1.0
        self.last_used_cycle = current_cycle

    def get_current_m(self, current_cycle: int) -> float:
        delta_t = current_cycle - self.last_used_cycle
        if delta_t <= 0:
            return self.storage_budget
        m = 2.0 ** (-delta_t / 10.0)
        return min(1.0, m)

    def is_expired(self, current_cycle: int, threshold: float = 0.05) -> bool:
        return self.get_current_m(current_cycle) < threshold

    # ---- 长期记忆 ----
    def get_np(self, current_cycle: int) -> float:
        """长期记忆当前值：直接返回 current_q（无时间衰减）"""
        return self.current_q

    def reset_np(self, new_q: float, current_cycle: int):
        """
        长期记忆被使用一次，从 baseline_q 均匀线性加到 peak_q。
        6 次封顶，最高 = peak_q = 原始 Q 值。
        """
        self.use_count += 1
        n = min(self.use_count, 6)
        gap = self.peak_q - self.baseline_q
        self.current_q = self.baseline_q + gap * (n / 6.0)
        self.last_reset_cycle = current_cycle
        self.budget.priority = self.current_q

    def update_original_q(self, new_original: float):
        """当原始优先级更新时，同步更新保底"""
        self.original_q = new_original
        if self.current_q > self.original_q:
            self.current_q = self.original_q

    # ---- UCB 统计 ----
    def update_reward_ucb(self, reward: float):
        self.total_reward_ucb += reward

    def get_ucb_q(self) -> float:
        if self.visit_count <= 0:
            return 0.0
        return self.total_reward_ucb / self.visit_count

    # ---- 统计方法 ----
    def inc_out_degree(self):
        self.out_degree += 1

    def inc_in_degree(self):
        self.in_degree += 1

    def add_global_utility(self, value):
        self.global_utility += value

    def get_local_n(self, context_id):
        return self.local_stats.get(context_id, {}).get('n', 0)

    def get_local_q(self, context_id):
        return self.local_stats.get(context_id, {}).get('q', 0.0)

    def inc_local_n(self, context_id):
        if context_id not in self.local_stats:
            self.local_stats[context_id] = {'n': 0, 'q': 0.0}
        self.local_stats[context_id]['n'] += 1

    def add_local_q(self, context_id, value):
        if context_id not in self.local_stats:
            self.local_stats[context_id] = {'n': 0, 'q': 0.0}
        self.local_stats[context_id]['q'] += value

    def clear_local_stats(self, context_id):
        if context_id in self.local_stats:
            del self.local_stats[context_id]

    # ---- 基本方法 ----
    def __eq__(self, concept: Type['Concept']):
        return concept.term == self.term

    def __hash__(self):
        return hash(self.term)

    def __str__(self):
        return f'{self.budget} {self.term}'

    def __repr__(self):
        return f'<Concept: {self.term.repr()}>'