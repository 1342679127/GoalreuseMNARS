# -*- coding: utf-8 -*-
import math
from pynars import Global
from pynars.NARS.DataStructures._py.Concept import Concept
from pynars.NARS.DataStructures._py.Link import TaskLink, TermLink
from pynars.NARS.InferenceEngine.GeneralEngine.GeneralEngine import GeneralEngine
from pynars.NARS.InferenceEngine.KanrenEngine.KanrenEngine import KanrenEngine
from pynars.Narsese import Budget, Task, Goal, Truth, Judgement, Compound, Copula, Connector
from pynars.NAL.Functions.StampFunctions import Stamp_merge
from pynars.NAL.Functions.Tools import project_truth

_ = GeneralEngine()


class GoalContext:
    __slots__ = ('goal', 'used_concepts', 'chain', 'parent_map',
                 'is_success', 'current_node', 'step_counter', 'context_id')
    def __init__(self, goal, context_id):
        self.goal = goal
        self.context_id = context_id
        self.used_concepts = set()
        self.chain = []
        self.parent_map = {}
        self.is_success = False
        self.current_node = None
        self.step_counter = 0


class GoalDrivenEngine:
    _VERBOSE = False
    def __init__(self, memory, global_goals, reasoner, max_steps=10):
        self.memory = memory
        self.global_goals = global_goals
        self.reasoner = reasoner
        self.max_steps = max_steps

        self.contexts = {}
        self.context_counter = 0
        self.step_count = 0
        self.last_inference_detail = {}

        # UCB 参数
        self.C_exploration = 1.4
        self.epsilon_tie = 0.1
        self.ACHIEVE_THRESHOLD = 0.01
        self.MAX_ROLLOUT_DEPTH = 300
        self.MAX_FORWARD_PER_STEP = 3
        self.FORWARD_TRUTH_MIN = 0.1
        self.FORWARD_COMPLEXITY_MAX = 200

        # 父子传播
        self.goal_parent = {}
        self.goal_achieving = {}

        # 推理引擎
        self.inference = GeneralEngine()
        self.kanren_engine = KanrenEngine()
        
        # 记录上一次的目标，用于“小别胜新婚”
        self.last_goal_term = None
        # 在 self.last_goal_term = None 之后加：
        self.last_path_info = None
        
        
    def reset(self):
        self.contexts.clear()
        self.context_counter = 0
        self.step_count = 0
        self.last_inference_detail = {}
        self.goal_parent.clear()
        self.goal_achieving.clear()
        self.last_goal_term = None

    # ================================================================
    # 选正宫：严酷宫禁，只选被目标册封的
    # ================================================================
    def _select_root_concept_by_naming(self):
        virgins = []
        wives = []

        for concept in list(self.memory.concepts):
            if getattr(concept, 'is_named', False):
                if getattr(concept, 'is_virgin', False):
                    virgins.append(concept)
                else:
                    wives.append(concept)

        def calc_topo_score(c):
            total = 0.0
            for link in c.task_links:
                task = link.target
                if task is not None and task.truth is not None:
                    total += task.truth.e
            return total


        if virgins:
            if len(virgins) > 1:
                virgins.sort(key=calc_topo_score, reverse=True)
            selected = virgins[0]
            print(f"  >>> 选根：翻牌子选到【处女】: {selected.term}")
            return selected

        if not wives:
            return None

        wives.sort(key=calc_topo_score, reverse=True)
        selected = wives[0]
        print(f"  >>> 选根：无处女，正宫竞争，选到: {selected.term}")
        return selected

    # ================================================================
    # 纯净 UCB 选边：从 belief_table 里找真正相连的边
    # ================================================================
    def _select_belief_by_ucb(self, concept, edge_stats, parent_visits,
                              skip_terms=None, premise1_link=None):
        if skip_terms is None:
            skip_terms = set()
    
        candidates = []
        for link in concept.task_links:
            task = link.target
            if not task.is_judgement or not task.term.is_statement:
                continue
            if skip_terms and task.term in skip_terms:
                continue
            if premise1_link is not None and not premise1_link.novel(link, Global.time, record_immediately=False):
                continue
            if task.term.subject == concept.term:
                other_term = task.term.predicate
            elif task.term.predicate == concept.term:
                other_term = task.term.subject
            else:
                continue
            target = self.memory.take_by_key(other_term, remove=False)
            if target is None:
                continue
            candidates.append((link, target, task))
    
        return self._select_from_candidates(candidates, concept, edge_stats, parent_visits)
    
    def _build_candidates_for_mid(self, mid_concept, p1_link):
        """内层首次探索 B 时，遍历 B.task_links 构建候选集。
        前置 novel 只检查不记录（record_immediately=False）。
        """
        candidates = []
        for link in mid_concept.task_links:
            task = link.target
            if not task.is_judgement or not task.term.is_statement:
                continue
            if task.term.subject == mid_concept.term:
                other_term = task.term.predicate
            elif task.term.predicate == mid_concept.term:
                other_term = task.term.subject
            else:
                continue
            if not p1_link.novel(link, Global.time, record_immediately=False):
                continue
            target = self.memory.take_by_key(other_term, remove=False)
            if target is None:
                continue
            candidates.append((link, target, task))
        return candidates
        
    def _select_from_candidates(self, candidates, concept, edge_stats, parent_visits):
        """从候选集跑 UCB 选 top1，返回 (link, target, task) 或 None。"""
        if not candidates:
            return None
    
        def get_tie_break_score(c):
            task = c[2]
            target = c[1]
            edge_truth = task.truth.e if (task.truth is not None) else 0.0
            target_potential = 0.0
            for link in target.task_links:
                t = link.target
                if t is not None and t.truth is not None:
                    target_potential += t.truth.e
            return target_potential * edge_truth
    
        unexplored = [c for c in candidates
                      if edge_stats.get(id(c[0]), {}).get('n', 0) == 0]
        if unexplored:
            unexplored.sort(key=get_tie_break_score, reverse=True)
            return unexplored[0]
    
        N_parent = parent_visits.get(id(concept), 0) + 1
        log_N = math.log(N_parent)
        scored = []
        for link, target, task in candidates:
            stat = edge_stats.get(id(link), {'n': 0, 'w': 0.0})
            n = stat['n']
            w = stat['w']
            Q = w / n if n > 0 else 0.0
            ucb = Q + self.C_exploration * math.sqrt(log_N / n)
            scored.append((link, target, task, ucb))
    
        scored.sort(key=lambda x: x[3], reverse=True)
    
        if len(scored) >= 2 and abs(scored[0][3] - scored[1][3]) < self.epsilon_tie:
            top_k = [s for s in scored if abs(s[3] - scored[0][3]) < self.epsilon_tie]
            top_k.sort(key=get_tie_break_score, reverse=True)
            return top_k[0][:3]
        return scored[0][:3]  
    
    def _cache_remove(self, p1_key, link):
        """从缓存列表移除指定 link 的候选（按 id 过滤）。"""
        if p1_key in self._mid_cache:
            self._mid_cache[p1_key] = [
                c for c in self._mid_cache[p1_key] if c[0] is not link
            ]
    
    # ================================================================
    # 核心主循环：死磕正宫，三锁防毒，铁血废后
    # ================================================================
    def step(self):
        self.step_count += 1
        tasks_derived = []
        V = self._VERBOSE
    
        if V:
            print("\n" + "=" * 80)
            print(f"STEP {self.step_count} 开始 (死磕到底，绝不废后)")
            print("=" * 80)
    
        goal = self._select_goal()
        if goal is None:
            return tasks_derived
        
        a = self._get_achieving_level(goal)
        if a >= self.ACHIEVE_THRESHOLD:
            self._propagate_achievement(goal.term, a)
        if a >= 0.95:
            if V:
                print(f"★ 目标已达成 (实现程度 {a:.3f})")
            return tasks_derived
    
        goal_term = goal.term
        if not goal_term.is_statement:
            return tasks_derived
    
        if self.last_goal_term != goal_term:
            if V:
                print(f"  >>> 目标刷新！触发【小别胜新婚】")
            for term in goal_term.sub_terms:
                if term.is_statement:
                    continue
                is_pure_property = (term.is_compound and getattr(term, 'connector', None) == Connector.IntensionalSet)
                if not is_pure_property:
                    g_concept = self.memory.take_by_key(term, remove=False)
                    if g_concept:
                        g_concept.is_named = True
                        g_concept.is_virgin = True
                        if V:
                            print(f"      - 【正宫】入宫: {term}")
            self.last_goal_term = goal_term
    
        root_concept = self._select_root_concept_by_naming()
        if root_concept is None:
            return tasks_derived
                
        if getattr(root_concept, 'is_virgin', False):
            root_concept.is_virgin = False
        
        root_concept.visit_count += 1
        if V:
            print(f"2. 选中正宫: {root_concept.term}")
    
        dead_mids = set() 
    
        edge_stats = getattr(self, '_external_edge_stats', None)
        if edge_stats is None:
            edge_stats = {}
        parent_visits = {}
        path = []
    
        self._mid_cache = {}
    
        # [新增] 主链 / 干扰统计
        main_chain_terms = getattr(self, '_main_chain_terms', set())
        interference_atoms = getattr(self, '_interference_atoms', set())
        main_hits = 0
        main_total = 0
        visited_interference = set()
    
        success_count = 0
        while success_count < self.MAX_ROLLOUT_DEPTH:
            chosen1 = self._select_belief_by_ucb(root_concept, edge_stats, parent_visits, skip_terms=dead_mids)
            if not chosen1:
                if V:
                    print(f"  正宫 {root_concept.term} 所有可用通房耗尽，本轮结束。")
                break
                
            premise1 = chosen1[2]
            
            if premise1.term.subject == root_concept.term:
                mid_term = premise1.term.predicate
            elif premise1.term.predicate == root_concept.term:
                mid_term = premise1.term.subject
            else:
                dead_mids.add(premise1.term)
                continue
    
            if V:
                print(f"  正宫挑中通房: {premise1.term} (中项: {mid_term})")
            mid_concept = self.memory.take_by_key(mid_term, remove=False)
            if mid_concept is None:
                dead_mids.add(premise1.term)
                continue
    
            got_success_this_round = False
            p1_key = id(chosen1[0])
    
            while True:
                if p1_key not in self._mid_cache:
                    candidates = self._build_candidates_for_mid(mid_concept, chosen1[0])
                    self._mid_cache[p1_key] = candidates
    
                cached = self._mid_cache[p1_key]
                if not cached:
                    if V:
                        print(f"  通房 {mid_term} 耗尽，彻底抛弃，换下一个通房。")
                    dead_mids.add(premise1.term)
                    break
    
                chosen2 = self._select_from_candidates(cached, mid_concept, edge_stats, parent_visits)
                if chosen2 is None:
                    if V:
                        print(f"  通房 {mid_term} 耗尽，彻底抛弃，换下一个通房。")
                    dead_mids.add(premise1.term)
                    break
    
                premise2 = chosen2[2]
    
                if premise2.term.subject != mid_concept.term and premise2.term.predicate != mid_concept.term:
                    self._cache_remove(p1_key, chosen2[0])
                    continue
    
                if premise2.term == premise1.term or (premise2.term.subject == premise1.term.predicate and premise2.term.predicate == premise1.term.subject):
                    self._cache_remove(p1_key, chosen2[0])
                    continue
    
                if not chosen1[0].novel(chosen2[0], Global.time):
                    self._cache_remove(p1_key, chosen2[0])
                    continue
    
                if premise1.evidential_base.is_overlaped(premise2.evidential_base):
                    if V:
                        print(f"    [锁二] 证据重叠，防乱伦。")
                    self._cache_remove(p1_key, chosen2[0])
                    continue
    
                chosen1[0].visit_count += 1
                chosen2[0].visit_count += 1
    
                edge_stats.setdefault(id(chosen1[0]), {'n': 0, 'w': 0.0})['n'] += 1
                edge_stats.setdefault(id(chosen2[0]), {'n': 0, 'w': 0.0})['n'] += 1
                parent_visits[id(root_concept)] = parent_visits.get(id(root_concept), 0) + 1
                parent_visits[id(mid_concept)] = parent_visits.get(id(mid_concept), 0) + 1
    
                try:
                    res, cached_res = self.reasoner.inference.inference(
                        premise1.sentence, premise2.sentence
                    )
                except Exception:
                    self._cache_remove(p1_key, chosen2[0])
                    continue
    
                valid_results = []
                for item in res:
                    try:
                        (term, rule_name), truth = item
                    except Exception:
                        continue
                    
                    if not term.is_statement or term.copula != Copula.Inheritance:
                        continue
                    if not term.subject.is_atom or not term.predicate.is_atom:
                        continue
                    if term == premise1.term or term == premise2.term:
                        continue
                        
                    if term.subject == premise1.term.predicate and term.predicate == premise2.term.subject:
                        continue
    
                    existing = self.memory.take_by_key(term, remove=False)
                    if existing and existing.belief_table and existing.belief_table.first():
                        continue
    
                    valid_results.append((term, truth))
    
                if valid_results:
                    if V:
                        print(f"    ★ 临幸成功！生皇子: {valid_results[0][0]}")
                    
                    main_total += 1
                    try:
                        if (premise1.term in main_chain_terms) and (premise2.term in main_chain_terms):
                            main_hits += 1
                        for t in (premise1.term.subject, premise1.term.predicate,
                                  premise2.term.subject, premise2.term.predicate):
                            if t in interference_atoms:
                                visited_interference.add(t)
                    except Exception:
                        pass
    
                    for term, truth in valid_results:
                        new_task = Task(Judgement(term, premise1.stamp, truth), premise1.budget)
                        self.memory.accept(new_task)
                        tasks_derived.append(new_task)
    
                        ach_level = self._get_achieving_level(goal)
                        if ach_level >= self.ACHIEVE_THRESHOLD:
                            if V:
                                print(f"  ★ 发现最终目标已达成！{goal.term}")
                            self._propagate_achievement(goal.term, ach_level)
                    
                    path.append((chosen1[0], chosen2[0]))
                    self._cache_remove(p1_key, chosen2[0])
                    got_success_this_round = True
                    break
    
                self._cache_remove(p1_key, chosen2[0])
    
            if got_success_this_round:
                success_count += 1
    
        G = self._get_achieving_level(goal)
        for p1_link, p2_link in path:
            edge_stats.setdefault(id(p1_link), {'n': 0, 'w': 0.0})['w'] += G
            edge_stats.setdefault(id(p2_link), {'n': 0, 'w': 0.0})['w'] += G
    
        # [新增] 完整 last_path_info
        all_truths = []
        path_ids = set()
        for p1_link, p2_link in path:
            path_ids.add(id(p1_link))
            path_ids.add(id(p2_link))
            for link in (p1_link, p2_link):
                if link.target is not None and link.target.truth is not None:
                    all_truths.append(link.target.truth.e)
    
        self.last_path_info = {
            'path_length': len(path),
            'path_avg_truth': (sum(all_truths) / len(all_truths)) if all_truths else None,
            'path_min_truth': min(all_truths) if all_truths else None,
            'path_edge_ids': path_ids,
            'success_count': success_count,
            'main_chain_hit_rate': (main_hits / main_total) if main_total > 0 else None,
            'n_interference_visited': len(visited_interference),
        }
    

        
        return tasks_derived
    # ================================================================
    # 以下为配套辅助函数，原汁原味保留，确保不报错
    # ================================================================
    def _select_goal_by_ucb(self, root_concept):
        """老版保留，旧逻辑用，现在的死磕逻辑用不到，但留着防报错"""
        candidates = []
        for link in root_concept.task_links:
            task = link.target
            if not hasattr(task, 'is_goal') or not task.is_goal or not task.term.is_statement:
                continue
            if task.term.predicate != root_concept.term:
                continue
            candidates.append((link, task))

        if not candidates:
            return None

        unexplored = [c for c in candidates if c[0].visit_count == 0]
        if unexplored:
            unexplored.sort(key=lambda c: c[1].truth.e if c[1].truth else 0.0, reverse=True)
            chosen_link, chosen_task = unexplored[0]
            chosen_link.visit_count += 1
            return (chosen_link, chosen_task)

        N_parent = root_concept.visit_count + 1
        scored = []
        for link, task in candidates:
            Q_avg = link.total_reward / link.visit_count
            ucb = Q_avg + self.C_exploration * math.sqrt(math.log(N_parent) / link.visit_count)
            scored.append((link, task, ucb))
        scored.sort(key=lambda x: x[2], reverse=True)
        best_link, best_task, _ = scored[0]
        best_link.visit_count += 1
        return (best_link, best_task)

    def _propagate_achievement(self, goal_term, level):
        old = self.goal_achieving.get(goal_term, 0.0)
        if level <= old:
            return
        self.goal_achieving[goal_term] = level

        parent_info = self.goal_parent.get(goal_term)
        if parent_info is None:
            return
        parent_term, belief_truth = parent_info
        parent_level = min(level, belief_truth)
        self._propagate_achievement(parent_term, parent_level)

    def _select_goal(self):
        if not self.global_goals:
            return None
        sorted_goals = sorted(self.global_goals, key=lambda g: g.truth.e, reverse=True)
        top4 = sorted_goals[:4]
        deltas = [(g, g.truth.e - self._get_achieving_level(g)) for g in top4]
        if not deltas:
            return None
        return max(deltas, key=lambda x: x[1])[0]

    def _get_achieving_level(self, goal):
        concept = self.memory.take_by_key(goal.term, remove=False)
        if concept is None:
            return 0.0
        belief = concept.match_belief(goal.sentence)
        if belief is not None:
            return belief.truth.e
        return 0.0

    def _get_or_create_context(self, goal):
        gid = id(goal)
        if gid not in self.contexts:
            self.context_counter += 1
            ctx = GoalContext(goal, self.context_counter)
            self.contexts[gid] = ctx
        return self.contexts[gid]

    def _print_candidate_links(self, concept):
        N_parent = concept.visit_count + 1

        def _emit(link, kind):
            N_edge = link.visit_count
            target = link.target
            deg_out = getattr(target, 'out_degree', 0)
            deg_in = getattr(target, 'in_degree', 0)
            if N_edge == 0:
                q_avg = 0.0
                ucb_str = "∞"
            else:
                q_avg = link.total_reward / N_edge
                ucb = q_avg + self.C_exploration * math.sqrt(
                    math.log(N_parent) / N_edge
                )
                ucb_str = f"{ucb:.3f}"
            term_str = str(target.term)[:40]
            print(f"   [{kind}] {term_str:<40} | 边N={N_edge:>2} | "
                  f"Q={q_avg:.3f} | 出={deg_out} 入={deg_in} | UCB={ucb_str}")

        task_links = list(concept.task_links)
        term_links = list(concept.term_links)
        if task_links:
            print("   ── task_links ──")
            for link in task_links:
                _emit(link, 'T')
        if term_links:
            print("   ── term_links ──")
            for link in term_links:
                _emit(link, 'L')

    def _get_all_concepts(self):
        if isinstance(self.memory.concepts, dict):
            return list(self.memory.concepts.values())
        else:
            return list(self.memory.concepts)