import math
import random
from os import remove
from pynars.NAL.Functions.BudgetFunctions import Budget_forward, Budget_backward
from pynars.NAL.Functions.StampFunctions import Stamp_merge
from pynars.NAL.Functions.Tools import truth_to_quality
from pynars.NARS.DataStructures._py.Channel import Channel
from pynars.NAL.Functions.BudgetFunctions import Budget_decay
from pynars.NARS.DataStructures._py.Link import TaskLink, TermLink
from pynars.NARS.InferenceEngine import TemporalEngine
# from pynars.NARS.Operation import Interface_Awareness
from pynars.Narsese._py.Budget import Budget
from pynars.Narsese._py.Sentence import Judgement, Stamp, Tense, Question, Goal
from pynars.Narsese._py.Statement import Statement
from pynars.Narsese._py.Compound import Compound
from pynars.Narsese._py.Connector import Connector
from pynars.Narsese._py.Task import Belief
from pynars.Narsese._py.Evidence import Base
from pynars.Narsese import Term, Copula, Item
from ..DataStructures import Bag, Memory, NarseseChannel, Buffer, Task, Concept, EventBuffer
from ..InferenceEngine import GeneralEngine, TemporalEngine, VariableEngine, KanrenEngine
from pynars import Config
from pynars.Config import Enable
from typing import Callable, List, Tuple, Union
import pynars.NARS.Operation as Operation
from pynars import Global
from time import time
from pynars.NAL.Functions.Tools import project_truth, project
from ..GlobalEval import GlobalEval
from ..InferenceEngine.KanrenEngine import util
from .GoalDrivenEngine import GoalDrivenEngine   # 添加这行

class GoalContext:
    """每个目标的推理上下文"""
    def __init__(self, goal_task):
        self.goal = goal_task                 # Task 对象，类型为 Goal
        self.used_concepts = set()            # 本目标推理过程中涉及的概念（局部）
        self.chain = []                       # 成功推理链（概念列表，从目标到初始）
        self.parent_map = {}                  # child -> parent 映射
        self.reward_count = {}                # concept -> 奖励次数（用于统计）
        self.is_success = False               # 是否已达成

class Reasoner:
    avg_inference = 0
    num_runs = 0
    
    all_theorems = Bag(100, 100, take_in_order=False)
    theorems_per_cycle = 1

    structural_enabled = True
    immediate_enabled = True
    compositional_enabled = True

    class TheoremItem(Item):
        def __init__(self, theorem, budget: Budget) -> None:
            super().__init__(hash(theorem), budget)
            self._theorem = theorem

    def __init__(self, n_memory, capacity, config='./config.json', 
                 nal_rules={1, 2, 3, 4, 5, 6, 7, 8, 9}, inference: str = 'kanren') -> None:
        
        Config.load(config)
        self.global_eval = GlobalEval()
    
        if inference == 'kanren':
            self.inference = KanrenEngine()
            if self.structural_enabled:
                for theorem in self.inference.theorems:
                    item = self.TheoremItem(theorem, Budget(0.5, 0.8, 0.5))
                    self.all_theorems.put(item)
        else:
            self.inference = GeneralEngine(add_rules=nal_rules)
        
        self.variable_inference = VariableEngine(add_rules=nal_rules)
        self.temporal_inference = TemporalEngine(add_rules=nal_rules)
    
        # ★ 先定义 memory 和 global_goals
        #先架空只调注意self.memory = Memory(n_memory, global_eval=self.global_eval)
        # 把容量拉爆，不让底层Bag因为塞满而淘汰概念
        self.memory = Memory(10000000, global_eval=self.global_eval)
        self.global_goals = []                # ★ 必须在这里定义
    
        # ★ 然后再创建 GoalDrivenEngine（传入已定义的 self.memory 和 self.global_goals）
        self.goal_driven_engine = GoalDrivenEngine(
            memory=self.memory,
            global_goals=self.global_goals,
            reasoner=self
        )
    
        self.overall_experience = Buffer(capacity)
        self.internal_experience = Buffer(capacity)
        self.event_buffer = EventBuffer(3)
        self.narsese_channel = NarseseChannel(capacity)
        self.perception_channel = Channel(capacity)
        self.channels: List[Channel] = [
            self.narsese_channel,
            self.perception_channel
        ]
    
        self.sequence_buffer = Buffer(capacity)
        self.operations_buffer = Buffer(capacity)
    
        self.u_top_level_attention = 0.5
    
        self.cycles_count = 0
        self.last_cycle_duration = 0
        self.avg_cycle_duration = 0
    
        # ---- 新增属性和开关 ----
        self.use_new_engine = True
        self.cycle_counter = 0
        self.observe_interval = 6
        self.goal_contexts = {}
        # -------------------------
        self.long_term_memory = Bag(100000000, 100, take_in_order=False)
        # ===== 新增：UCB 选边参数 =====
        self.C_exploration = 1.4      # UCB 探索常数，可调
        self.epsilon_tie = 1e-4       # 判定 UCB 分数"相近"的阈值
        self._last_selected_task_link = None   # 最近一次选中的 task_link
        self._last_selected_term_link = None   # 最近一次选中的 term_link
        # ================================
        
        
    def reset(self):
        self.memory.reset()
        self.overall_experience.reset()
        self.internal_experience.reset()
        self.narsese_channel.reset()
        self.perception_channel.reset()
        for channel in self.channels:
            channel.reset()

        self.sequence_buffer.reset()
        self.operations_buffer.reset()

        if self.structural_enabled:
            if type(self.inference) is KanrenEngine:
                # reset theorems priority
                self.all_theorems.reset()
                for theorem in self.inference.theorems:
                    item = self.TheoremItem(theorem, Budget(0.5, 0.8, 0.5))
                    self.all_theorems.put(item)

        # reset metrics
        self.avg_inference = 0
        self.num_runs = 0
        
        
        
        if self.use_new_engine:
            self.cycle_counter = 0
            self.global_goals.clear()
            self.goal_contexts.clear()

 
    def cycles(self, n_cycle: int):
        tasks_all_cycles = []
        for _ in range(n_cycle):
            tasks_all_cycles.append(self.cycle())
        return tasks_all_cycles

    def input_narsese(self, text, go_cycle: bool = False) -> Tuple[bool, Union[Task, None], Union[Task, None]]:
        success, task, task_overflow = self.narsese_channel.put(text)
        if go_cycle:
            tasks = self.cycle()
            return success, task, task_overflow, tasks
        return success, task, task_overflow


        '''
    def _clean_expired_concepts(self):
        """移除 m 值低于阈值（0.05）的概念"""
        to_remove = []
        # 遍历所有概念（注意：不能用迭代器直接删除）
        for concept in list(self.memory.concepts):
            if concept.is_expired(self.cycle_counter):
                to_remove.append(concept)
        
        for concept in to_remove:
            # 从 Memory 的 Bag 中移除（连带所有链接一起删除）
            
            self.long_term_memory.put(concept)       # 放入长期记忆
            self.memory.concepts.take_by_key(concept, remove=True)   # 从活跃记忆移除
            # 可选：打印日志
            print(f"[遗忘] 概念 {concept.term} 已移除 (m={concept.get_current_m(self.cycle_counter):.3f})")

            '''
    def _clean_expired_concepts(self):
        """移除 m 值低于阈值（0.05）的概念"""
        # ★ 架空：绝对不清理任何概念！让正宫娘娘们永生！
        return
    
    def cycle(self):
        start_cycle_time_in_seconds = time()
        Global.States.reset()
        tasks_derived: List[Task] = []

        judgement_revised, goal_revised, answers_question, answers_quest = None, None, None, None
        task_operation_return, task_executed = None, None

        # ★ 工作记忆全员衰减
        for concept in self.memory.concepts:
            Budget_decay(concept.budget)

        self.cycle_counter += 1
        print(f"\n[cycle] 周期 {self.cycle_counter}")
        if self.cycle_counter % 6 == 0:
            judgement_revised, goal_revised, answers_question, answers_quest = self.observe(tasks_derived)
        else:
            self.consider(tasks_derived)

        for task_derived in tasks_derived:
            if task_derived.is_question or task_derived.is_quest:
                continue
            self.internal_experience.put(task_derived)
            if task_derived.is_goal:
                existing = any(g.term == task_derived.term for g in self.global_goals)
                if not existing:
                    self.global_goals.append(task_derived)

        Global.time += 1

        # ★ 长期记忆淘汰（代替衰减）
        if self.cycle_counter % 10 == 0:
            # ★ 架空：不搞长期记忆了，全当没这回事
            # print(f"[cycle] 触发长期记忆衰减（周期 {self.cycle_counter}）")
            # self.memory.decay_long_term(self.cycle_counter)
            #self.memory.evict_long_term(self.cycle_counter)
            pass

            

        thresh_complexity = 200
        tasks_derived = [task for task in tasks_derived if task.term.complexity <= thresh_complexity]

        self.do_cycle_metrics(start_cycle_time_in_seconds)
        return tasks_derived, judgement_revised, goal_revised, answers_question, answers_quest, (task_operation_return, task_executed)

    def _find_predecessors(self, concept):
        """查找全局中所有能推出 concept 的前提概念"""
        predecessors = []
        # 遍历记忆中的所有概念（或通过链接表高效查找）
        for c in self.memory.concepts:
            # 检查 c 的 term_links 和 task_links 是否有指向 concept 的链接
            # 更精确：检查是否存在一个已存储的推理规则能由 c 推出 concept
            # 简化为检查链接目标是否为 concept
            for link in c.term_links:
                if link.target == concept:
                    predecessors.append(c)
                    break
            for link in c.task_links:
                if link.target == concept:
                    predecessors.append(c)
                    break
        return predecessors

    def _select_best_premise(self, candidates, ctx):
        """根据指标选择最佳前提（公式留空，默认按优先级排序）"""
        if not candidates:
            return None
        # 此处可自定义公式，暂用优先级
        return max(candidates, key=lambda c: (
            c.budget.priority + 
            c.out_degree * 0.01 + 
            c.in_degree * 0.01 + 
            c.reward * 0.1
        ))

    def _apply_reasoning(self, premise_concept, conclusion_concept, goal):
        """执行推理，返回新任务（复用现有规则）"""
        # 构建 Task 对象
        premise_task = premise_concept.belief_table.first()  # 取第一个信念作为前提
        if premise_task is None:
            return None
        # 目标作为结论
        goal_task = goal  # 但 goal 是目标，推理方向是反向，所以用 abduction
        from pynars.NAL.Inference import syllogistic__abduction
        # 构造推理参数
        new_task = syllogistic__abduction(goal_task, premise_task, None, None)
        return new_task

    def _is_initial_state(self, concept):
        """判断概念是否为已知事实（例如已有高置信度信念）"""
        belief = concept.belief_table.first()
        if belief and belief.truth.c > 0.8:
            return True
        return False

    def _reward_chain(self, chain):
        """对推理链上的所有概念给予奖励"""
        reward_value = 0.1  # 固定奖励值，可调整
        for c in chain:
            c.add_reward(reward_value)
            # 也可更新预算质量等
            c.budget.quality = min(1.0, c.budget.quality + reward_value * 0.1)


    def add_goal(self, goal_task):
        """向全局目标表添加一个目标"""
        if goal_task.is_goal:
            self.global_goals.append(goal_task)
            # 同时确保目标概念存在
            concept = self.memory.take_by_key(goal_task.term, remove=False)
            if concept is None:
                Concept._conceptualize(self.memory.concepts, goal_task.term, goal_task.budget)
                
                
    def _old_cycle(self):
        start_cycle_time_in_seconds = time()
        """Everything to do by NARS in a single working cycle"""
        Global.States.reset()
        tasks_derived: List[Task] = []

        judgement_revised, goal_revised, answers_question, answers_quest = None, None, None, None
        task_operation_return, task_executed = None, None

        random_number: float = random.random()

        data_structure_accessed_busyness = None
        if random_number < self.u_top_level_attention:
            judgement_revised, goal_revised, answers_question, answers_quest = self.observe(
                tasks_derived)

            if answers_question is not None and len(answers_question) != 0:
                for each in answers_question:
                    if each.term.word == "<A ==> S>":
                        print(1)

            data_structure_accessed_busyness = self.overall_experience.busyness
        else:
            self.consider(tasks_derived)
            data_structure_accessed_busyness = self.memory.busyness

        self.u_top_level_attention = Config.Config.r_top_level_attention_adjust * data_structure_accessed_busyness \
            + (1 - Config.Config.r_top_level_attention_adjust) * \
            self.u_top_level_attention

        #   put the derived tasks into the internal-experience.
        for task_derived in tasks_derived:
            self.internal_experience.put(task_derived)

        # handle the sense of time
        Global.time += 1
        thresh_complexity = 20
        tasks_derived = [
            task for task in tasks_derived if task.term.complexity <= thresh_complexity]

        """done with cycle"""
        self.do_cycle_metrics(start_cycle_time_in_seconds)

        return tasks_derived, judgement_revised, goal_revised, answers_question, answers_quest, (
            task_operation_return, task_executed)

        pass
    
    def consider(self, tasks_derived: List[Task]):
        concept: Concept = self.memory.take(remove=True)
        if concept is not None:
            if hasattr(concept, 'get_current_m'):
                m = concept.get_current_m(self.cycle_counter)
                print(f"[consider] 选中概念: {concept.term}, 周期 {self.cycle_counter}, m={m:.3f}, priority={concept.budget.priority:.3f}")
            else:
                print(f"[consider] 选中概念: {concept.term}, 周期 {self.cycle_counter}, priority={concept.budget.priority:.3f}")

            # 长期记忆提升到工作记忆
            if concept.in_long_term:
                self.memory.long_term_memory.take_by_key(concept, remove=True)
                concept.in_long_term = False
                self.memory.concepts.put(concept)
                # ★ 长期记忆被使用一次，线性增长
                concept.reset_np(concept.budget.priority, self.cycle_counter)
                print(f"[consider] 长期记忆提升: {concept.term} current_q={concept.current_q:.3f}")

            # 刷新短期新鲜度
            if hasattr(concept, 'refresh_storage_budget'):
                concept.refresh_storage_budget(self.cycle_counter)

            # 放回工作记忆
            self.memory.concepts.put(concept)

            # 执行推理
            tasks_inference_derived = self.goal_driven_engine.step()
            tasks_derived.extend(tasks_inference_derived)
    
    def observe(self, tasks_derived: List[Task]):
        """
            OBSERVE
            Process Channels/Buffers
        """
        judgement_revised, goal_revised, answers_question, answers_quest = None, None, None, None
        # step 1. Take out an Item from `Channels`, and then put it into the `Overall Experience` and Event Buffers
        for channel in self.channels:
            task_in: Task = channel.take()
            if task_in is not None:
                self.overall_experience.put(task_in)
                if self.event_buffer.can_task_enter(task_in):
                    self.event_buffer.put(task_in)
                    # when there's a new event, run the temporal chaining
                    temporal_results = self.event_buffer.generate_temporal_sentences()
                    for result in temporal_results:
                        self.overall_experience.put(result)
    
        # step 2. Take out an Item from the `Internal Experience`, with putting it back afterwards, and then put it
        # into the `Overall Experience`
        task: Task = self.internal_experience.take(remove=True)
        if task is not None:
            self.overall_experience.put(task)
            self.internal_experience.put_back(task)
    
        # step 3. Process a task in the global experience buffer
        task: Task = self.overall_experience.take()
        if task is not None and not task.processed:
            task.processed = True
            # concept = self.memory.take_by_key(task.term, remove=False)
            # if task.is_goal:
            # goal_revised = self.process_goal(task, concept)
            judgement_revised, goal_revised, answers_question, answers_quest, (
                task_operation_return, task_executed), _tasks_derived = self.memory.accept(task)
            if task_operation_return is not None:
                tasks_derived.append(task_operation_return)
            # if task_executed is not None: tasks_derived.append(task_executed)
            tasks_derived.extend(_tasks_derived)
            # self.sequence_buffer.put_back(task) # globalBuffer.putBack(task,
            # narParameters.GLOBAL_BUFFER_FORGET_DURATIONS, this)
    
            if Enable.temporal_reasoning:
                # TODO: Temporal Inference
                # Ref: OpenNARS 3.1.0 line 409~411
                # if (!task.sentence.isEternal() && !(task.sentence.term instanceof Operation)) {
                #     globalBuffer.eventInference(task, cont, false); //can be triggered by Buffer itself in the future
                # }
                raise
    
            if judgement_revised is not None:
                self.internal_experience.put(judgement_revised)
            if goal_revised is not None:
                self.internal_experience.put(goal_revised)
            if answers_question is not None:
                for answer in answers_question:
                    self.internal_experience.put(answer)
            if answers_quest is not None:
                for answer in answers_quest:
                    self.internal_experience.put(answer)
            # update busyness
            self.global_eval.update_busyness(task.budget.priority)
    

            # ★ 新增：工作记忆批量整理，淘汰低分概念移入长期记忆
            # 注意：put_batch([], current_cycle) 会在不新增概念的情况下重新排序并淘汰最低分概念
            # ★ 架空：不淘汰任何概念了
            # eliminated = self.memory.concepts.put_batch([], self.cycle_counter)
            # for concept in eliminated:
            #     self.memory.move_to_long_term(concept, self.cycle_counter)
            pass

    
        """ update alertness
        Note: 
            according to [Wang, P., Talanov, M., & Hammer, P. (2016). The emotional mechanisms in NARS. In Artificial General Intelligence: 9th International Conference, AGI 2016, New York, NY, USA, July 16-19, 2016, Proceedings 9 (pp. 150-159). Springer International Publishing.](https://cis.temple.edu/~pwang/Publication/emotion.pdf)
                > summarizes the average difference between recently processed input and the corresponding anticipations, so as to roughly indicate the extent to which the current environment is familiar.
            The current code hasn't implemented `EventBuffer` yet.
            The intuitive meaning of `alertness` is 
                > the extent to which the system’s knowledge is insufficient
                (see [The Conceptual Design of OpenNARS 3.1.0](https://cis.temple.edu/tagit/publications/PAGI-TR-11.pdf))
            We tentatively exploit the truth of a revised task to indicate alertness
        """
        if judgement_revised is not None:
            self.global_eval.update_alertness(
                judgement_revised.truth.c - task.truth.c)
        else:
            self.global_eval.update_alertness(0.0)
            # TODO: handling temporal induction and mental operation
            #       Is it implemented correctly?
    
            #   temporal induction in NAL-7
            if Enable.temporal_reasoning and task is not None and task.is_judgement and task.is_external_event:
                concept_task: Concept = self.memory.take_by_key(
                    task.term, remove=False)
                # t1 = time()
                tasks_derived.extend(
                    self.temporal_inference.step(
                        task, concept_task,
                        self.sequence_buffer,
                        self.operations_buffer
                    )
                )
                # t2 = time()
                # print(f"time: {t2-t1}")
            else:
                pass  # TODO: select a task from `self.sequence_buffer`?
    
            #   mental operation of NAL-9
            if Enable.operation:  # it should be `Enable.mental_operation`?
                # self.memory.
                concept_task: Concept = self.memory.take_by_key(
                    task.term, remove=False)
                task_operation_return, task_executed, belief_awared = self.mental_operation(
                    task, concept_task, answers_question, answers_quest)
                if task_operation_return is not None:
                    tasks_derived.append(task_operation_return)
                if task_executed is not None:
                    tasks_derived.append(task_executed)
                if belief_awared is not None:
                    tasks_derived.append(belief_awared)
    
        return judgement_revised, goal_revised, answers_question, answers_quest,


    def mental_operation(self, task: Task, concept: Concept, answers_question: Task, answers_quest: Task):
        # handle the mental operations in NAL-9
        task_operation_return, task_executed, belief_awared = None, None, None

        # belief-awareness
        for answers in (answers_question, answers_quest):
            if answers is None:
                continue
            for answer in answers:
                belief_awared = Operation.aware__believe(answer)

        if task is not None:
            # question-awareness
            if task.is_question:
                belief_awared = Operation.aware__wonder(task)
            # quest-awareness
            elif task.is_quest:
                belief_awared = Operation.aware__evaluate(task)

                # execute mental operation
        if task is not None and task.is_executable:
            task_operation_return, task_executed = Operation.execute(
                task, concept, self.memory)

            # update well-being
            self.global_eval.update_wellbeing(task_executed.truth.e)

        return task_operation_return, task_executed, belief_awared

    def register_operator(self, name_operator: str, callback: Callable):
        '''register an operator and return the operator if successful (otherwise, return None)'''
        if not Operation.is_registered_by_name(name_operator):
            from pynars.Narsese import Operator as Op
            op = Op(name_operator)
            Operation.register(op, callback)
            return op
        return None

#################################################

    # INFERENCE STEP 
    def inference_step(self, concept: Concept):
        if type(self.inference) is GeneralEngine:
            return self.inference.step(concept)
    
        '''One step inference.'''
        tasks_derived = []
    
        Global.States.record_concept(concept)
    
        # ★ 新增：概念作为推理起点，visit_count += 1（父节点 N + 1）
        concept.visit_count += 1
    
        # ★ 修改：用 UCB 选 task_link（只读，不消耗 bag）
        task_link: TaskLink = self._select_link_by_ucb(
            concept, concept.task_links, is_forward=True
        )
        self._last_selected_task_link = task_link
    
        if task_link is None:
            return tasks_derived
    
        # ★ task_link 被选中一次，visit_count += 1（边 N + 1）
        task_link.visit_count += 1
    
        task: Task = task_link.target
    
        # ===== 双前提推理循环（保留：novel 检查、证据基础检查） =====
        term_links = []
        term_link_valid = None
        is_valid = False
        belief = None
    
        # ★ 先取出全部 term_links（消耗 bag）
        for _ in range(len(concept.term_links)):
            term_link = concept.term_links.take(remove=True)
            if term_link is not None:
                term_links.append(term_link)
    
        # ★ 按 UCB 分数从高到低排序（只读，不消耗 bag）
        ordered_term_links = self._order_links_by_ucb(
            concept, term_links, is_forward=True
        )
    
        # ★ 按序尝试，找到第一个通过检查的
        for term_link in ordered_term_links:
            # ★ term_link 被尝试一次，visit_count += 1（边 N + 1）
            term_link.visit_count += 1
    
            # ---------- DEBUG 日志 ----------
            novel_result = task_link.novel(term_link, Global.time, record_immediately=False)
            print(f"[DEBUG] term_link.target.term={term_link.target.term}, novel_result={novel_result}")
            # ---------------------------------
    
            if not novel_result:
                continue
    
            concept_target: Concept = term_link.target
            belief = concept_target.get_belief()
    
            if belief is None:
                continue
    
            if task == belief:
                continue
            elif not belief.evidential_base.is_overlaped(task.evidential_base):
                term_link_valid = term_link
                is_valid = True
                self._last_selected_term_link = term_link
                break
    
        # ===== 以下全部保留原始代码，一字不动 =====
    
        ### IMMEDIATE
        if self.immediate_enabled:
            if not task.immediate_rules_applied:
                Global.States.record_premises(task)
    
                results = []
    
                backward = task.is_question or task.is_goal
                res, cached = self.inference.inference_immediate(task.sentence, backward=backward)
    
                if not cached:
                    results.extend(res)
    
                for term, truth in results:
                    stamp_task = task.stamp
    
                    if task.is_question and term[1] == 'cnv':
                        question_derived = Question(term[0], stamp_task)
                        task_derived = Task(question_derived)
                        task_derived.immediate_rules_applied = True
                        task_derived.term._normalize_variables()
                        tasks_derived.append(task_derived)
    
                    if task.is_goal and term[1] == 'cnv':
                        goal_derived = Goal(term[0], stamp_task, truth)
                        task_derived = Task(goal_derived)
                        task_derived.immediate_rules_applied = True
                        task_derived.term._normalize_variables()
                        tasks_derived.append(task_derived)
    
                    if task.is_judgement:
                        budget = Budget_forward(truth, task_link.budget, None)
                        budget.priority = budget.priority * 1 / term[0].complexity
                        sentence_derived = Judgement(term[0], stamp_task, truth)
                        task_derived = Task(sentence_derived, budget)
                        task_derived.immediate_rules_applied = True
                        task_derived.term._normalize_variables()
                        tasks_derived.append(task_derived)
    
                task.immediate_rules_applied = True
    
        ### STRUCTURAL
        if self.structural_enabled:
            if task.is_judgement or task.is_goal or task.is_question:
                Global.States.record_premises(task)
    
                results = []
    
                theorems = []
                for _ in range(min(self.theorems_per_cycle, len(self.all_theorems))):
                    theorem = self.all_theorems.take(remove=True)
                    theorems.append(theorem)
    
                for theorem in theorems:
                    res, cached = self.inference.inference_structural(task.sentence, theorem._theorem)
    
                    if not cached:
                        if res:
                            new_priority = theorem.budget.priority + 0.1
                            theorem.budget.priority = min(0.99, new_priority)
                        else:
                            new_priority = theorem.budget.priority - 0.1
                            theorem.budget.priority = max(0.1, new_priority)
                    self.all_theorems.put(theorem)
    
                    results.extend(res)
    
                    for term, truth in results:
                        stamp_task: Stamp = task.stamp
    
                        if task.is_question:
                            pass
    
                        if task.is_goal:
                            goal_derived = Goal(term[0], stamp_task, truth)
                            task_derived = Task(goal_derived)
                            task_derived.term._normalize_variables()
                            tasks_derived.append(task_derived)
    
                        if task.is_judgement:
                            budget = Budget_forward(truth, task_link.budget, None)
                            budget.priority = budget.priority * 1 / term[0].complexity
                            sentence_derived = Judgement(term[0], stamp_task, truth)
                            task_derived = Task(sentence_derived, budget)
                            task_derived.term._normalize_variables()
                            tasks_derived.append(task_derived)
    
        # ===== 双前提推理（普通判断） =====
        if is_valid and task.is_judgement:
            print(f"[DEBUG] Calling inference with task={task.sentence}, belief={belief.sentence}")
            res, cached = self.inference.inference(task.sentence, belief.sentence)
            print(f"[DEBUG] inference result: {res}")
            Global.States.record_premises(task, belief)
    
            results = []
    
            # COMPOSITIONAL
            if self.compositional_enabled:
                if task.is_eternal and belief.is_eternal:
                    res, cached = self.inference.inference_compositional(task.sentence, belief.sentence)
    
                    if not cached:
                        results.extend(res)
    
            # Temporal Projection and Eternalization
            if belief is not None:
                if not belief.is_eternal and (belief.is_judgement or belief.is_goal):
                    truth_belief = project_truth(task.sentence, belief.sentence)
                    belief = belief.eternalize(truth_belief)
    
            # SYLLOGISTIC
            print(f"[DEBUG] Calling KanrenEngine.inference with task={task.sentence}, belief={belief.sentence}")
            res, cached = self.inference.inference(task.sentence, belief.sentence)
            print(f"[DEBUG] KanrenEngine.inference result: {res}")
    
            if not cached:
                results.extend(res)
    
            for term, truth in results:
                budget = Budget_forward(truth, task_link.budget, term_link_valid.budget)
    
                conclusion = term[0]
    
                stamp_task: Stamp = task.stamp
                stamp_belief: Stamp = belief.stamp
    
                order_mark = None
                whole = part = None
    
                if task.sentence.term.copula and task.sentence.term.copula == Copula.PredictiveImplication:
                    whole = task
                    part = belief
                if belief.sentence.term.copula and belief.sentence.term.copula == Copula.PredictiveImplication:
                    whole = belief
                    part = task
    
                if part and whole:
                    if part.term == whole.sentence.term.subject:
                        order_mark = Copula.PredictiveImplication
                    if part.term == whole.sentence.term.predicate:
                        order_mark = Copula.RetrospectiveImplication
    
                stamp = Stamp_merge(stamp_task, stamp_belief, order_mark)
    
                def add_task(term):
                    sentence_derived = Judgement(term, stamp, truth)
                    task_derived = Task(sentence_derived, budget)
                    task_derived.term._normalize_variables()
                    tasks_derived.append(task_derived)
    
                add_task(conclusion)
    
                if type(conclusion) is Statement:
                    if conclusion.is_predictive or conclusion.is_retrospective:
                        add_task(conclusion.temporal_swapped())
    
            if term_link is not None:
                for derived_task in tasks_derived:
                    reward: float = max(derived_task.budget.priority, task.achieving_level())
                    term_link.reward_budget(reward)
    
        # ===== 双前提推理（反向推理，针对 Question） =====
        if is_valid and task.is_question:
            print(f"[DEBUG] ---- Double premise (Question) ----")
            print(f"[DEBUG] task.term={task.term}, task.term type={type(task.term)}")
            print(f"[DEBUG] belief.term={belief.term}, belief.term type={type(belief.term)}")
            print(f"[DEBUG] Calling KanrenEngine.backward with task={task.sentence}, belief={belief.sentence}")
            results = []
            res, cached = self.inference.backward(task.sentence, belief.sentence)
            print(f"[DEBUG] KanrenEngine.backward result for Question: {res}")
            if not cached:
                results.extend(res)
            for term, _ in results:
                question_derived = Question(term[0], task.stamp)
                task_derived = Task(question_derived)
                tasks_derived.append(task_derived)
    
        # ===== 双前提推理（反向推理，针对 Goal） =====
        if is_valid and task.is_goal:
            print(f"[DEBUG] ---- Double premise (Goal) ----")
            print(f"[DEBUG] Calling backward with task={task.sentence}, belief={belief.sentence}")
            res, cached = self.inference.backward(task.sentence, belief.sentence)
            print(f"[DEBUG] backward result: {res}")
            results = []
            res, cached = self.inference.backward(task.sentence, belief.sentence)
            print(f"[DEBUG] KanrenEngine.backward result for Goal: {res}")
            if not cached:
                results.extend(res)
    
            for term, truth in results:
                conclusion = term[0]
    
                if type(conclusion) is Compound \
                        and conclusion.connector == Connector.Conjunction:
                    if type(belief.term) is Compound or type(belief.term) is Statement:
                        if belief.term.is_predictive:
                            conclusion = conclusion.predictive()
                        if belief.term.is_concurrent:
                            conclusion = conclusion.concurrent()
    
                goal_derived = Goal(conclusion, task.stamp, truth)
                task_derived = Task(goal_derived)
                tasks_derived.append(task_derived)
    
        # ★ 放回所有 term_links（保留原逻辑）
        for term_link in term_links:
            concept.term_links.put_back(term_link)
    
        return list(filter(lambda t: t.is_question or t.truth.c > 0, tasks_derived))

    def do_cycle_metrics(self, start_cycle_time_in_seconds: float):
        #  record some metrics
        total_cycle_duration_in_seconds = time() - start_cycle_time_in_seconds
        self.last_cycle_duration = total_cycle_duration_in_seconds # store the cycle duration
        # calculate average
        self.cycles_count += 1
        self.avg_cycle_duration += (self.last_cycle_duration - self.avg_cycle_duration) / self.cycles_count






    # ================================================================
    # ★ 新增：UCB 选边核心方法
    # ================================================================

    def _select_link_by_ucb(self, concept, link_list, is_forward=True):
        candidates = list(link_list)
        if not candidates:
            return None

        N_parent = concept.visit_count + 1

        best_link = None
        best_score = -float('inf')
        best_ties = []

        for link in candidates:
            N_edge = link.visit_count
            Q_avg = link.average_reward

            if N_edge == 0:
                ucb_score = float('inf')
            else:
                exploration = self.C_exploration * math.sqrt(
                    math.log(N_parent) / N_edge
                )
                ucb_score = Q_avg + exploration

            if ucb_score > best_score + self.epsilon_tie:
                best_score = ucb_score
                best_link = link
                best_ties = [link]
            elif abs(ucb_score - best_score) <= self.epsilon_tie:
                best_ties.append(link)

        # ================= 修改区：第三层拓扑破平 =================
        if len(best_ties) > 1:
            # 使用 T1 * (∑T2) 进行破平排序
            best_ties.sort(
                key=lambda l: self._calc_tie_break_score(l, is_forward), 
                reverse=True
            )
            best_link = best_ties[0]
        # ========================================================

        return best_link
        """
        从 link_list 里用 UCB 公式选一条最优的边。
        link_list 可以是 list 或 Bag（会被转成 list 只读）。
        不消耗原 bag。
        
        Args:
            concept: 父概念（提供 N_parent）
            link_list: 候选边列表（task_links 或 term_links）
            is_forward: True 正向（平局比出度），False 反向（平局比入度）
        """
        candidates = list(link_list)
        if not candidates:
            return None

        N_parent = concept.visit_count + 1   # +1 防止 log(0)

        best_link = None
        best_score = -float('inf')
        best_ties = []

        for link in candidates:
            N_edge = link.visit_count
            Q_avg = link.average_reward

            if N_edge == 0:
                # 从未探索的边优先（给予无穷大）
                ucb_score = float('inf')
            else:
                exploration = self.C_exploration * math.sqrt(
                    math.log(N_parent) / N_edge
                )
                ucb_score = Q_avg + exploration

            if ucb_score > best_score + self.epsilon_tie:
                best_score = ucb_score
                best_link = link
                best_ties = [link]
            elif abs(ucb_score - best_score) <= self.epsilon_tie:
                best_ties.append(link)

        # 平局：用度中心性破平
        if len(best_ties) > 1:
            if is_forward:
                best_ties.sort(
                    key=lambda l: (self._get_target_concept(l).out_degree
                                   if self._get_target_concept(l) is not None else 0),
                    reverse=True
                )
            else:
                best_ties.sort(
                    key=lambda l: (self._get_target_concept(l).in_degree
                                   if self._get_target_concept(l) is not None else 0),
                    reverse=True
                )
            best_link = best_ties[0]

        return best_link

    def _calc_tie_break_score(self, link, is_forward=True):
        """
        计算第三层破平分数：T1 * (∑T2)
        T1: 指向该边目标节点的真值 (A推B的强度)
        ∑T2: 目标节点所有出边的真值之和 (B推白的有效出度)
        """
        target_concept = self._get_target_concept(link)
        if target_concept is None:
            return 0.0

        # 1. 计算 T1 (前置边的真值)
        T1 = 0.1 # 默认兜底，防止全是0
        if hasattr(link.target, 'truth') and link.target.truth is not None:
            # 如果是 TaskLink，target 是 Task，直接拿 truth
            T1 = link.target.truth.e
        elif hasattr(target_concept, 'belief_table') and target_concept.belief_table:
            # 如果是 TermLink，去目标 Concept 拿 belief 真值
            belief = target_concept.belief_table.first()
            if belief and belief.truth:
                T1 = belief.truth.e

        # 2. 计算 ∑T2 (目标节点的有效出度)
        valid_out_degree = 0.0
        # 遍历目标节点的出边（这里主要算 term_links，因为那是它往外推的关系）
        if hasattr(target_concept, 'term_links'):
            for out_link in target_concept.term_links:
                out_target = self._get_target_concept(out_link)
                if out_target and hasattr(out_target, 'belief_table') and out_target.belief_table:
                    out_belief = out_target.belief_table.first()
                    if out_belief and out_belief.truth:
                        valid_out_degree += out_belief.truth.e
                else:
                    # 如果出边连不到真值（比如悬空），给个极小的基础分
                    valid_out_degree += 0.01 
        
        # 如果完全没有出边，给一个极小的保底，防止乘法直接归零
        if valid_out_degree == 0.0:
            valid_out_degree = 0.01

        # 3. 返回 T1 * 有效出度
        return T1 * valid_out_degree

    def _order_links_by_ucb(self, concept, link_list, is_forward=True):
        candidates = list(link_list)
        if not candidates:
            return []







        N_parent = concept.visit_count + 1

        def ucb_score(link):
            N_edge = link.visit_count
            Q_avg = link.average_reward
            if N_edge == 0:
                return float('inf')
            return Q_avg + self.C_exploration * math.sqrt(
                math.log(N_parent) / N_edge
            )

        def sort_key(link):
            # ================= 修改区：带上拓扑破平分 =================
            # 第一要素：UCB 分数
            score = ucb_score(link)
            if score == float('inf'):
                # 如果是从未探索的，直接排最前面，不需要比破平
                return (float('inf'), 0)
            
            # 第二要素：T1 * (∑T2) 的有效出度
            tie_score = self._calc_tie_break_score(link, is_forward)
            return (score, tie_score)
            # ========================================================

        return sorted(candidates, key=sort_key, reverse=True)
        """
        按 UCB 分数从高到低排序 link_list（只读，不消耗原 bag）。
        """
        candidates = list(link_list)
        if not candidates:
            return []

        N_parent = concept.visit_count + 1

        def ucb_score(link):
            N_edge = link.visit_count
            Q_avg = link.average_reward
            if N_edge == 0:
                return float('inf')
            return Q_avg + self.C_exploration * math.sqrt(
                math.log(N_parent) / N_edge
            )

        def sort_key(link):
            target = self._get_target_concept(link)
            degree = 0
            if target is not None:
                degree = target.out_degree if is_forward else target.in_degree
            return (ucb_score(link), degree)

        return sorted(candidates, key=sort_key, reverse=True)

    def _get_target_concept(self, link):
        """
        从 link 拿到目标概念：
        - TermLink.target 就是 Concept
        - TaskLink.target 是 Task，需要用 term 去 memory 查概念
        """
        if hasattr(link.target, 'term'):
            return self.memory.take_by_key(link.target.term, remove=False)
        else:
            return link.target

    # ================================================================















