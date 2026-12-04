# -*- coding: utf-8 -*-
"""四实验全自动跑测：G1/G2/G3 消融 + G4 warm/cold"""
import os, sys, json, random, glob, math, re, gc, time
from datetime import datetime
from collections import defaultdict
from statistics import mean

project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from pynars.NARS.Control.Reasoner import Reasoner
from pynars.Narsese import parser
from pynars.Narsese._py.Evidence import Base
from pynars.Narsese._py.Sentence import Stamp
from pynars import Global


_orig_stdout = None
_devnull = None


def setup_quiet():
    global _orig_stdout, _devnull
    _orig_stdout = sys.stdout
    _devnull = open(os.devnull, 'w', encoding='utf-8')
    sys.stdout = _devnull


def log(msg):
    global _orig_stdout, _devnull
    if _orig_stdout is not None:
        sys.stdout = _orig_stdout
        print(msg, flush=True)
        sys.stdout = _devnull
    else:
        print(msg, flush=True)


def restore_stdout():
    global _orig_stdout, _devnull
    if _orig_stdout is not None:
        sys.stdout = _orig_stdout
        _orig_stdout = None
    if _devnull is not None:
        _devnull.close()
        _devnull = None


def maybe_collect(done, every=5):
    if done % every == 0:
        gc.collect()


# ============================================================
# 用例加载
# ============================================================
def load_case_lines(path):
    lines = []
    with open(path, 'r', encoding='utf-8') as f:
        for raw in f:
            s = raw.strip()
            if not s or s.startswith('//'):
                continue
            if '//' in s:
                s = s.split('//', 1)[0].strip()
            if s:
                lines.append(s)
    return lines


def parse_combined_cases(file_path):
    cases = []
    current_name = None
    current_facts = []
    current_goals = []

    with open(file_path, 'r', encoding='utf-8') as f:
        for raw in f:
            line = raw.rstrip('\n')
            stripped = line.strip()

            m = re.match(r'^//\s*实例\s*(\d+)', stripped)
            if m:
                if current_name is not None:
                    cases.append({'name': current_name, 'facts': current_facts, 'goals': current_goals})
                current_name = f"case{m.group(1).zfill(2)}"
                current_facts = []
                current_goals = []
                continue

            if not stripped or stripped.startswith('//'):
                continue
            if '//' in stripped:
                stripped = stripped.split('//', 1)[0].strip()
            if not stripped:
                continue

            if stripped.endswith('!'):
                current_goals.append(stripped)
            else:
                current_facts.append(stripped)

    if current_name is not None:
        cases.append({'name': current_name, 'facts': current_facts, 'goals': current_goals})
    return cases


def load_cases(source):
    if os.path.isfile(source):
        return parse_combined_cases(source)
    if os.path.isdir(source):
        cases = []
        for fp in sorted(glob.glob(os.path.join(source, '*.txt'))):
            name = os.path.splitext(os.path.basename(fp))[0]
            lines = load_case_lines(fp)
            facts, goals = [], []
            for s in lines:
                if s.endswith('!'):
                    goals.append(s)
                else:
                    facts.append(s)
            cases.append({'name': name, 'facts': facts, 'goals': goals})
        return cases
    return []


def build_main_chain_sets(facts, main_chain_len=5):
    """返回 set[Term]，step() 里直接 in 检查，不调 str()"""
    main_chain_terms = set()
    main_chain_atoms = set()
    all_atoms = set()
    for i, f in enumerate(facts):
        try:
            t = parser.parse(f)
            if not t.term.is_statement:
                continue
            s_term, p_term = t.term.subject, t.term.predicate
            all_atoms.add(s_term)
            all_atoms.add(p_term)
            if i < main_chain_len:
                main_chain_terms.add(t.term)
                main_chain_atoms.add(s_term)
                main_chain_atoms.add(p_term)
        except Exception:
            pass
    return main_chain_terms, (all_atoms - main_chain_atoms)


# ============================================================
# 破平 / 二值化
# ============================================================
def install_tie_break(engine, mode):
    if mode == 'original':
        return

    def centrality_truth_score(c, concept):
        task = c[2]
        target = c[1]
        edge_truth = task.truth.e if (task.truth is not None) else 0.0
        target_potential = 0.0
        for link in target.task_links:
            t = link.target
            if t is not None and t.truth is not None:
                target_potential += t.truth.e
        return target_potential * edge_truth
        
    def select_from_candidates_with_tie_break(candidates, concept, edge_stats, parent_visits):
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
            if mode == 'random':
                return random.choice(unexplored)
            elif mode == 'centrality_truth':
                unexplored.sort(key=lambda c: centrality_truth_score(c, concept), reverse=True)
                return unexplored[0]
            return unexplored[0]

        N_parent = parent_visits.get(id(concept), 0) + 1
        log_N = math.log(N_parent)
        scored = []
        for link, target, task in candidates:
            stat = edge_stats.get(id(link), {'n': 0, 'w': 0.0})
            n, w = stat['n'], stat['w']
            q = w / n if n > 0 else 0.0
            ucb = q + engine.C_exploration * math.sqrt(log_N / n)
            scored.append((link, target, task, ucb))
        scored.sort(key=lambda x: x[3], reverse=True)

        if len(scored) >= 2 and abs(scored[0][3] - scored[1][3]) < engine.epsilon_tie:
            engine._tie_break_count = getattr(engine, '_tie_break_count', 0) + 1
            top_k = [s for s in scored if abs(s[3] - scored[0][3]) < engine.epsilon_tie]
            if mode == 'random':
                chosen = random.choice(top_k)
            elif mode == 'centrality_truth':
                top_k.sort(key=lambda c: centrality_truth_score(c, concept), reverse=True)
                chosen = top_k[0]
            else:
                chosen = top_k[0]
        else:
            chosen = scored[0]

        return (chosen[0], chosen[1], chosen[2])

    if not hasattr(engine, '_orig_select_for_tiebreak'):
        engine._orig_select_for_tiebreak = engine._select_belief_by_ucb

    def patched_select(concept, edge_stats, parent_visits, skip_terms=None, premise1_link=None):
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
            target = engine.memory.take_by_key(other_term, remove=False)
            if target is None:
                continue
            candidates.append((link, target, task))
        return select_from_candidates_with_tie_break(candidates, concept, edge_stats, parent_visits)

    engine._select_belief_by_ucb = patched_select

    if hasattr(engine, '_select_from_candidates'):
        if not hasattr(engine, '_orig_select_from_candidates'):
            engine._orig_select_from_candidates = engine._select_from_candidates

        def patched_select_from_candidates(candidates, concept, edge_stats, parent_visits):
            return select_from_candidates_with_tie_break(candidates, concept, edge_stats, parent_visits)

        engine._select_from_candidates = patched_select_from_candidates


def install_binary_G(engine):
    if not hasattr(engine, '_orig_get_achieving'):
        engine._orig_get_achieving = engine._get_achieving_level

    def _binary(goal):
        concept = engine.memory.take_by_key(goal.term, remove=False)
        if concept is None:
            return 0.0
        belief = concept.match_belief(goal.sentence)
        return 1.0 if belief is not None else 0.0

    engine._get_achieving_level = _binary


# ============================================================
# Reasoner 缓存（每个 config 只创建一次）
# ============================================================
_reasoner_cache = {}


def get_reasoner(config):
    if config in _reasoner_cache:
        return _reasoner_cache[config]

    r = Reasoner(100, 100)
    r.use_new_engine = True
    r.max_infer_steps = 10
    r.goal_driven_engine._tie_break_count = 0
    r.goal_driven_engine.last_path_info = None

    if config == 'G1':
        install_tie_break(r.goal_driven_engine, 'random')
        install_binary_G(r.goal_driven_engine)
    elif config == 'G2':
        install_tie_break(r.goal_driven_engine, 'random')
    elif config == 'G3':
        install_tie_break(r.goal_driven_engine, 'centrality_truth')

    _reasoner_cache[config] = r
    return r


def reset_for_run(r):
    r.reset()
    gde = r.goal_driven_engine
    gde.contexts.clear()
    gde.goal_achieving.clear()
    gde.goal_parent.clear()
    gde.last_goal_term = None
    gde.last_path_info = None
    gde.step_count = 0
    gde._tie_break_count = 0
    try:
        for c in r.memory.concepts:
            c.is_named = False
            c.is_virgin = False
    except Exception:
        pass


# ============================================================
# 输入 / 跑
# ============================================================
def inject_facts(r, fact_lines):
    for line in fact_lines:
        try:
            task = parser.parse(line)
            new_base = Base((Global.get_input_id(),))
            new_stamp = Stamp(Global.time, task.stamp.t_occurrence, None, new_base)
            task.sentence.stamp = new_stamp
            r.goal_driven_engine.memory.accept(task)
        except Exception:
            pass


def inject_goal(r, goal_line):
    task = parser.parse(goal_line)
    new_base = Base((Global.get_input_id(),))
    new_stamp = Stamp(Global.time, task.stamp.t_occurrence, None, new_base)
    task.sentence.stamp = new_stamp
    r.goal_driven_engine.memory.accept(task)
    r.global_goals.append(task)
    return str(task.term)


def run_until_target(r, goal_task, max_cycles=1):
    goal_str = str(goal_task.term)
    reached = False
    first_solution_step = None
    for i in range(max_cycles):
        try:
            r.cycle()
        except Exception as e:
            log(f'  [cycle err] {e}')
            break
        gae = r.goal_driven_engine.goal_achieving
        if goal_str in {str(k) for k in gae}:
            if first_solution_step is None:
                first_solution_step = i + 1
            reached = True
    final_e = r.goal_driven_engine._get_achieving_level(goal_task)
    path_info = dict(r.goal_driven_engine.last_path_info) if r.goal_driven_engine.last_path_info else {}
    path_info['first_solution_step'] = first_solution_step
    return reached, final_e, path_info


def reset_for_new_goal(r):
    r.global_goals.clear()
    r.goal_driven_engine.goal_achieving.clear()
    r.goal_driven_engine.last_goal_term = None
    r.goal_driven_engine.contexts.clear()
    for c in r.memory.concepts:
        c.is_named = False
        c.is_virgin = False


def _count_total_task_links(r):
    total = 0
    for c in r.memory.concepts:
        try:
            total += len(c.task_links)
        except Exception:
            pass
    return total


def write_jsonl(path, rec):
    with open(path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(rec, ensure_ascii=False, default=str) + '\n')


def summarize_std(records, group_col):
    by_group = defaultdict(list)
    for r in records:
        by_group[(r['case'], r[group_col])].append(r)
    out = {}
    for (case, grp), rs in by_group.items():
        reach_list = [x for x in rs if x['reached']]
        finals = [x['final_achieving_level'] for x in rs if x.get('final_achieving_level') is not None]
        ties = [x['tie_break_triggered'] for x in rs if x.get('tie_break_triggered') is not None]
        pl = [x['path_length'] for x in rs if x.get('path_length') is not None]
        pt = [x['path_avg_truth'] for x in rs if x.get('path_avg_truth') is not None]
        pmt = [x['path_min_truth'] for x in rs if x.get('path_min_truth') is not None]
        mch = [x['main_chain_hit_rate'] for x in rs if x.get('main_chain_hit_rate') is not None]
        nint = [x['n_interference_visited'] for x in rs if x.get('n_interference_visited') is not None]
        sc = [x['success_count'] for x in rs if x.get('success_count') is not None]
        fss = [x['first_solution_step'] for x in rs if x.get('first_solution_step') is not None]
        key = f'{case}__{grp}'
        out[key] = {
            'n_runs': len(rs),
            'n_reached': len(reach_list),
            'reach_rate': round(len(reach_list) / len(rs), 3),
            'final_achieving_level_mean': round(mean(finals), 4) if finals else None,
            'tie_break_triggered_mean': round(mean(ties), 2) if ties else 0,
            'path_length_mean': round(mean(pl), 2) if pl else None,
            'path_avg_truth_mean': round(mean(pt), 4) if pt else None,
            'path_min_truth_mean': round(mean(pmt), 4) if pmt else None,
            'main_chain_hit_rate_mean': round(mean(mch), 4) if mch else None,
            'n_interference_visited_mean': round(mean(nint), 2) if nint else None,
            'success_count_mean': round(mean(sc), 2) if sc else None,
            'first_solution_step_mean': round(mean(fss), 2) if fss else None,
        }
    return out


# ============================================================
# G1/G2/G3
# ============================================================
def run_gX(cases, config, runs, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    jsonl_path = os.path.join(out_dir, f'{config}_{ts}.jsonl')
    records = []
    t0 = time.time()
    total = len(cases) * runs
    done = 0

    _t = time.time()
    r = get_reasoner(config)
    log(f'[{config}] Reasoner 首次创建 {time.time()-_t:.1f}s')

    for case in cases:
        case_name = case['name']
        facts, goals = case['facts'], case['goals']
        if not goals:
            continue
        main_goal = goals[0]
        main_chain_terms, interference_atoms = build_main_chain_sets(facts)

        for run_idx in range(runs):
            done += 1
            r.goal_driven_engine._main_chain_terms = main_chain_terms
            r.goal_driven_engine._interference_atoms = interference_atoms
            reset_for_run(r)

            inject_facts(r, facts)
            inject_goal(r, main_goal)
            goal_task = r.global_goals[-1]

            reached, final_e, info = run_until_target(r, goal_task, 1)

            elapsed = time.time() - t0
            eta = (elapsed / done) * (total - done) if done > 1 else 0
            log(f'[{config}] {done}/{total} {case_name} r{run_idx} '
                f'reached={reached} min_t={info.get("path_min_truth")} '
                f'main_hit={info.get("main_chain_hit_rate")} ETA={eta/60:.1f}min')

            rec = {
                'case': case_name, 'config': config, 'run_idx': run_idx,
                'reached': reached,
                'final_achieving_level': final_e,
                'tie_break_triggered': getattr(r.goal_driven_engine, '_tie_break_count', 0),
                'path_length': info.get('path_length'),
                'path_avg_truth': info.get('path_avg_truth'),
                'path_min_truth': info.get('path_min_truth'),
                'main_chain_hit_rate': info.get('main_chain_hit_rate'),
                'n_interference_visited': info.get('n_interference_visited'),
                'success_count': info.get('success_count'),
                'first_solution_step': info.get('first_solution_step'),
            }
            records.append(rec)
            write_jsonl(jsonl_path, rec)
            maybe_collect(done, every=5)

    summary = summarize_std(records, 'config')
    with open(os.path.join(out_dir, f'{config}_{ts}_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)
    log(f'[{config}] 完成 {len(records)} runs {time.time()-t0:.0f}s')
    return records, summary


# ============================================================
# G4（F → G，warm/cold 对照）
# ============================================================
def run_g4(cases, runs, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    jsonl_path = os.path.join(out_dir, f'G4_{ts}.jsonl')
    records = []
    t0 = time.time()
    total = len(cases) * runs
    done = 0

    for case in cases:
        case_name = case['name']
        facts, goals = case['facts'], case['goals']
        if not goals:
            continue
        main_goal = goals[0]
        main_chain_terms, interference_atoms = build_main_chain_sets(facts)

        for run_idx in range(runs):
            done += 1

            # ===== WARM：跑 F → 不清零 → 跑 G =====
            r = get_reasoner('G3')
            r.goal_driven_engine._main_chain_terms = main_chain_terms
            r.goal_driven_engine._interference_atoms = interference_atoms
            reset_for_run(r)

            inject_facts(r, facts)
            inject_facts(r, ['<F --> G>.'])
            inject_goal(r, main_goal)

            baseline_links = _count_total_task_links(r)

            f_task = r.global_goals[-1]
            f_reached, f_e, f_info = run_until_target(r, f_task, 1)

            after_links = _count_total_task_links(r)
            stage1_new_task_links = after_links - baseline_links
            phase1_edges = set(f_info.get('path_edge_ids', set())) if f_info else set()

            reset_for_new_goal(r)
            r.goal_driven_engine.last_path_info = None
            r.goal_driven_engine._tie_break_count = 0

            inject_goal(r, '<A --> G>!')
            g_task = r.global_goals[-1]
            g_reached, g_e, g_info = run_until_target(r, g_task, 1)

            g_edges = set(g_info.get('path_edge_ids', set())) if g_info else set()
            reuse_rate = len(g_edges & phase1_edges) / len(g_edges) if g_edges else None

            rec_warm = {
                'case': case_name, 'config': 'G4_warm', 'run_idx': run_idx,
                'stage1_new_task_links': stage1_new_task_links,
                'f_reached': f_reached,
                'f_final_achieving_level': f_e,
                'g_reached': g_reached,
                'g_final_achieving_level': g_e,
                'g_path_length': g_info.get('path_length') if g_info else None,
                'g_path_avg_truth': g_info.get('path_avg_truth') if g_info else None,
                'g_path_min_truth': g_info.get('path_min_truth') if g_info else None,
                'g_topology_reuse_rate': reuse_rate,
            }
            records.append(rec_warm)
            write_jsonl(jsonl_path, rec_warm)

            # ===== COLD：拓扑清零，直接跑 G =====
            reset_for_run(r)
            inject_facts(r, facts)
            inject_facts(r, ['<F --> G>.'])
            inject_goal(r, '<A --> G>!')

            gc_task = r.global_goals[-1]
            gc_reached, gc_e, gc_info = run_until_target(r, gc_task, 1)

            rec_cold = {
                'case': case_name, 'config': 'G4_cold', 'run_idx': run_idx,
                'g_reached': gc_reached,
                'g_final_achieving_level': gc_e,
                'g_path_length': gc_info.get('path_length') if gc_info else None,
                'g_path_avg_truth': gc_info.get('path_avg_truth') if gc_info else None,
                'g_path_min_truth': gc_info.get('path_min_truth') if gc_info else None,
            }
            records.append(rec_cold)
            write_jsonl(jsonl_path, rec_cold)

            elapsed = time.time() - t0
            eta = (elapsed / done) * (total - done) if done > 1 else 0
            log(f'[G4] {done}/{total} {case_name} r{run_idx} '
                f'warm_g={g_reached} cold_g={gc_reached} reuse={reuse_rate} ETA={eta/60:.1f}min')

            maybe_collect(done, every=5)

    # 按 (case, config) 聚合
    by_group = defaultdict(list)
    for rec in records:
        by_group[(rec['case'], rec['config'])].append(rec)
    summary = {}
    for (case, cfg), rs in by_group.items():
        g_reached_list = [x for x in rs if x['g_reached']]
        g_finals = [x['g_final_achieving_level'] for x in rs if x.get('g_final_achieving_level') is not None]
        g_pl = [x['g_path_length'] for x in rs if x.get('g_path_length') is not None]
        g_pat = [x['g_path_avg_truth'] for x in rs if x.get('g_path_avg_truth') is not None]
        g_pmt = [x['g_path_min_truth'] for x in rs if x.get('g_path_min_truth') is not None]
        reuse_list = [x['g_topology_reuse_rate'] for x in rs if x.get('g_topology_reuse_rate') is not None]
        entry = {
            'n_runs': len(rs),
            'g_reached_count': len(g_reached_list),
            'g_reached_rate': round(len(g_reached_list) / len(rs), 3) if rs else None,
            'g_final_achieving_level_mean': round(mean(g_finals), 4) if g_finals else None,
            'g_path_length_mean': round(mean(g_pl), 2) if g_pl else None,
            'g_path_avg_truth_mean': round(mean(g_pat), 4) if g_pat else None,
            'g_path_min_truth_mean': round(mean(g_pmt), 4) if g_pmt else None,
            'g_topology_reuse_rate_mean': round(mean(reuse_list), 4) if reuse_list else None,
        }
        if cfg == 'G4_warm':
            sl = [x['stage1_new_task_links'] for x in rs if x.get('stage1_new_task_links') is not None]
            fr = [x for x in rs if x['f_reached']]
            fe = [x['f_final_achieving_level'] for x in rs if x.get('f_final_achieving_level') is not None]
            entry['stage1_new_task_links_mean'] = round(mean(sl), 2) if sl else 0
            entry['f_reached_count'] = len(fr)
            entry['f_final_achieving_level_mean'] = round(mean(fe), 4) if fe else None
        summary[f'{case}__{cfg}'] = entry

    # speedup_ratio
    for case in sorted(set(rec['case'] for rec in records)):
        warm_pl = [x['g_path_length'] for x in records
                   if x['case'] == case and x['config'] == 'G4_warm'
                   and x.get('g_path_length') is not None]
        cold_pl = [x['g_path_length'] for x in records
                   if x['case'] == case and x['config'] == 'G4_cold'
                   and x.get('g_path_length') is not None]
        if warm_pl and cold_pl:
            w_m = mean(warm_pl)
            c_m = mean(cold_pl)
            summary[f'{case}__speedup'] = {
                'warm_path_length_mean': round(w_m, 2),
                'cold_path_length_mean': round(c_m, 2),
                'speedup_ratio': round(w_m / c_m, 4) if c_m > 0 else None,
            }

    with open(os.path.join(out_dir, f'G4_{ts}_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)
    log(f'[G4] 完成 {len(records)} records {time.time()-t0:.0f}s')
    return records, summary


# ============================================================
# 主流程
# ============================================================
def main():
    setup_quiet()
    try:
        cases = load_cases('Experiments3input.txt')
        log(f'找到 {len(cases)} 个用例')
        if not cases:
            log('[警告] 没找到用例')
            return

        base_out = 'results'
        os.makedirs(base_out, exist_ok=True)
        RUNS = 10

        log('\n' + '=' * 60)
        log('实验1：G1（二值Q + 随机破平）')
        log('=' * 60)
        run_gX(cases, 'G1', RUNS, os.path.join(base_out, 'exp1_G1'))

        log('\n' + '=' * 60)
        log('实验2：G2（连续Q + 随机破平）')
        log('=' * 60)
        run_gX(cases, 'G2', RUNS, os.path.join(base_out, 'exp2_G2'))

        log('\n' + '=' * 60)
        log('实验3：G3（连续Q + 中心性×真值破平）')
        log('=' * 60)
        run_gX(cases, 'G3', RUNS, os.path.join(base_out, 'exp3_G3'))

        log('\n' + '=' * 60)
        log('实验4：G4（F→G，warm vs cold）')
        log('=' * 60)
        run_g4(cases, RUNS, os.path.join(base_out, 'exp4_G4'))

        log('\n' + '=' * 60)
        log('全部完成。')
        log('=' * 60)
    finally:
        restore_stdout()


if __name__ == '__main__':
    main()