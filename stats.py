# -*- coding: utf-8 -*-
"""论文统计分析（支持 results/G1.jsonl ~ G4.jsonl 扁平结构）"""
import os, sys, json, glob, csv
from collections import defaultdict
from statistics import mean, median, stdev

try:
    import numpy as np
    from scipy.stats import wilcoxon, norm
except ImportError:
    print("=" * 70)
    print("缺少依赖。请先运行：pip install scipy numpy")
    print("=" * 70)
    sys.exit(1)


# ============================================================
# 配置
# ============================================================
BASE_DIR = r'C:\Users\Administrator\Desktop\OpenNARS4UCB三原则目标导向版'
RESULTS_DIR = os.path.join(BASE_DIR, 'results')

CONFIG_DIRS = {
    'G1': os.path.join(RESULTS_DIR, 'G1.jsonl'),
    'G2': os.path.join(RESULTS_DIR, 'G2.jsonl'),
    'G3': os.path.join(RESULTS_DIR, 'G3.jsonl'),
    'G4': os.path.join(RESULTS_DIR, 'G4.jsonl'),
}

HIGH_DENSITY = ['case01', 'case02', 'case05', 'case06', 'case09', 'case10']
LOW_DENSITY = ['case03', 'case04', 'case07', 'case08', 'case11', 'case12']
ALL_CASES = HIGH_DENSITY + LOW_DENSITY

METRICS_G123 = [
    'main_chain_hit_rate',
    'path_min_truth',
    'path_avg_truth',
    'path_length',
    'tie_break_triggered',
    'n_interference_visited',
]

METRICS_G4 = [
    'g_path_length',
    'g_path_avg_truth',
    'g_path_min_truth',
    'g_final_achieving_level',
    'g_topology_reuse_rate',
    'stage1_new_task_links',
    'f_final_achieving_level',
]

COMPARISONS_G123 = [('G1', 'G3'), ('G2', 'G3'), ('G1', 'G2')]


# ============================================================
# 工具
# ============================================================
_console_lines = []


def out(line=""):
    print(line)
    _console_lines.append(line)


def load_jsonl(config):
    path = CONFIG_DIRS.get(config)
    if not path or not os.path.exists(path):
        return {}

    if os.path.isfile(path):
        files = [path]
    else:
        files = sorted(glob.glob(os.path.join(path, '*.jsonl')))

    data = {}
    for fp in files:
        with open(fp, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                case = rec.get('case')
                run_idx = rec.get('run_idx')
                cfg_in_rec = rec.get('config', config)
                if case is None or run_idx is None:
                    continue
                data[(case, run_idx, cfg_in_rec)] = rec
    return data


def mean_std_median(vals):
    if not vals:
        return None, None, None, 0
    m = mean(vals)
    s = stdev(vals) if len(vals) > 1 else 0.0
    med = median(vals)
    return m, s, med, len(vals)


def safe_wilcoxon(x, y):
    n = min(len(x), len(y))
    if n < 5:
        return None, None, None
    x = np.array(x[:n], dtype=float)
    y = np.array(y[:n], dtype=float)
    diffs = y - x
    non_zero = diffs[diffs != 0]
    n_eff = len(non_zero)
    if n_eff == 0:
        return None, 1.0, 0.0
    try:
        stat, p = wilcoxon(x, y, zero_method='wilcox')
    except ValueError:
        return None, 1.0, 0.0
    z = norm.ppf(1 - p / 2) if p > 0 else float('inf')
    r = abs(z) / np.sqrt(n_eff) if n_eff > 0 else 0.0
    return stat, p, r


def holm_bonferroni(pvals):
    if not pvals:
        return {}
    sorted_p = sorted(pvals, key=lambda x: (x[1] if x[1] is not None else 1.0))
    m = len(sorted_p)
    out_dict = {}
    prev_adj = 0.0
    for i, (name, p) in enumerate(sorted_p):
        if p is None:
            out_dict[name] = None
            continue
        p_adj = min(1.0, p * (m - i))
        p_adj = max(p_adj, prev_adj)
        out_dict[name] = p_adj
        prev_adj = p_adj
    return out_dict


def fmt_p(p):
    if p is None:
        return "N/A"
    if p < 0.001:
        return "<.001"
    return f"{p:.4f}"


def fmt_r(r):
    if r is None:
        return "N/A"
    return f"{r:.2f}"


def fmt_mean_std(m, s, med, n):
    if m is None:
        return "N/A"
    return f"{m:.4f}±{s:.4f} (med {med:.4f}, N={n})"


def sig_mark(p_adj):
    if p_adj is None:
        return ""
    if p_adj < 0.001:
        return "***"
    if p_adj < 0.01:
        return "**"
    if p_adj < 0.05:
        return "*"
    return "ns"


def get_vals(data, config, config_in_rec, case, metric):
    items = []
    for (c, r, cfg), rec in data.items():
        if c != case:
            continue
        if cfg != config_in_rec:
            continue
        v = rec.get(metric)
        if v is None:
            continue
        items.append((r, v))
    items.sort(key=lambda x: x[0])
    return [v for _, v in items]


# ============================================================
# G1/G2/G3 分析
# ============================================================
def analyze_g123():
    out("\n" + "#" * 100)
    out("# 实验 1/2/3：G1 vs G2 vs G3")
    out("#" * 100)

    data = {}
    for cfg in ['G1', 'G2', 'G3']:
        d = load_jsonl(cfg)
        data[cfg] = d
        out(f"[{cfg}] 加载 {len(d)} 条 run 记录（来自 {CONFIG_DIRS[cfg]}）")

    for metric in METRICS_G123:
        out("\n" + "=" * 100)
        out(f"指标: {metric}")
        out("=" * 100)

        all_pvals = defaultdict(list)
        for case in ALL_CASES:
            density = 'H' if case in HIGH_DENSITY else 'L'
            row = {'case': case, 'density': density}
            for cfg in ['G1', 'G2', 'G3']:
                vals = get_vals(data[cfg], cfg, cfg, case, metric)
                m, s, med, n = mean_std_median(vals)
                row[cfg] = (m, s, med, n, vals)

            line = f"  {case} [{density}] | "
            for cfg in ['G1', 'G2', 'G3']:
                m, s, med, n, _ = row[cfg]
                line += f"{cfg}={m:.4f}±{s:.4f} " if m is not None else f"{cfg}=N/A "
            line += "| "
            for a, b in COMPARISONS_G123:
                va, vb = row[a][4], row[b][4]
                _, p, r = safe_wilcoxon(va, vb)
                if p is not None:
                    all_pvals[f'{a}_vs_{b}'].append((case, p))
                    line += f"{a}v{b}: p={fmt_p(p)} r={fmt_r(r)} | "
                else:
                    line += f"{a}v{b}: N/A | "
            out(line)

        for grp_name, cases in [('高密度组', HIGH_DENSITY), ('低密度组', LOW_DENSITY)]:
            out(f"\n  ── {grp_name}汇总 ──")
            for cfg in ['G1', 'G2', 'G3']:
                all_vals = []
                for case in cases:
                    all_vals.extend(get_vals(data[cfg], cfg, cfg, case, metric))
                m, s, med, n = mean_std_median(all_vals)
                out(f"    {cfg}: {fmt_mean_std(m, s, med, n)}")

            for a, b in COMPARISONS_G123:
                cx, cy = [], []
                for case in cases:
                    vx = get_vals(data[a], a, a, case, metric)
                    vy = get_vals(data[b], b, b, case, metric)
                    n = min(len(vx), len(vy))
                    for i in range(n):
                        cx.append(vx[i])
                        cy.append(vy[i])
                _, p, r = safe_wilcoxon(cx, cy)
                out(f"    {a} vs {b} (pooled): p={fmt_p(p)} r={fmt_r(r)} (N={len(cx)})")

        out(f"\n  ── Holm-Bonferroni 校正 ──")
        for comp_name, pval_list in all_pvals.items():
            if not pval_list:
                continue
            adj = holm_bonferroni(pval_list)
            out(f"    {comp_name}:")
            for case, p in sorted(pval_list, key=lambda x: x[0]):
                p_adj = adj.get(case, p)
                out(f"      {case}: p_raw={fmt_p(p)}  p_holm={fmt_p(p_adj)}  {sig_mark(p_adj)}")


# ============================================================
# G4 分析
# ============================================================
def analyze_g4():
    out("\n" + "#" * 100)
    out("# 实验 4：G4（warm vs cold）")
    out("#" * 100)

    data = load_jsonl('G4')
    out(f"[G4] 加载 {len(data)} 条 run 记录（来自 {CONFIG_DIRS['G4']}）")

    n_warm = sum(1 for (_, _, cfg) in data if cfg == 'G4_warm')
    n_cold = sum(1 for (_, _, cfg) in data if cfg == 'G4_cold')
    out(f"  warm: {n_warm} 条, cold: {n_cold} 条")

    if n_warm == 0 and n_cold == 0:
        out("  [警告] G4 数据里没有 'G4_warm'/'G4_cold'，请检查 config 字段的实际值")
        cfgs = set(cfg for (_, _, cfg) in data.keys())
        out(f"  实际出现的 config 值: {cfgs}")
        return

    for metric in METRICS_G4:
        out("\n" + "=" * 100)
        out(f"指标: {metric}")
        out("=" * 100)

        all_pvals = []
        for case in ALL_CASES:
            w_vals = get_vals(data, 'G4', 'G4_warm', case, metric)
            c_vals = get_vals(data, 'G4', 'G4_cold', case, metric)
            w_m, w_s, w_med, w_n = mean_std_median(w_vals)
            c_m, c_s, c_med, c_n = mean_std_median(c_vals)
            _, p, r = safe_wilcoxon(c_vals, w_vals)

            line = f"  {case} | warm={fmt_mean_std(w_m, w_s, w_med, w_n)} | cold={fmt_mean_std(c_m, c_s, c_med, c_n)} | p={fmt_p(p)} r={fmt_r(r)}"
            out(line)
            if p is not None:
                all_pvals.append((case, p))

        if all_pvals:
            adj = holm_bonferroni(all_pvals)
            out(f"\n  ── Holm-Bonferroni 校正 ──")
            for case, p in sorted(all_pvals, key=lambda x: x[0]):
                p_adj = adj.get(case, p)
                out(f"    {case}: p_raw={fmt_p(p)}  p_holm={fmt_p(p_adj)}  {sig_mark(p_adj)}")

        for grp_name, cases in [('高密度组', HIGH_DENSITY), ('低密度组', LOW_DENSITY)]:
            out(f"\n  ── {grp_name}汇总 ──")
            for cfg_label, cfg_in_rec in [('warm', 'G4_warm'), ('cold', 'G4_cold')]:
                all_vals = []
                for case in cases:
                    all_vals.extend(get_vals(data, 'G4', cfg_in_rec, case, metric))
                m, s, med, n = mean_std_median(all_vals)
                out(f"    {cfg_label}: {fmt_mean_std(m, s, med, n)}")

            cw, cc = [], []
            for case in cases:
                vw = get_vals(data, 'G4', 'G4_warm', case, metric)
                vc = get_vals(data, 'G4', 'G4_cold', case, metric)
                n = min(len(vw), len(vc))
                for i in range(n):
                    cw.append(vw[i])
                    cc.append(vc[i])
            _, p, r = safe_wilcoxon(cc, cw)
            out(f"    warm vs cold (pooled): p={fmt_p(p)} r={fmt_r(r)} (N={len(cw)})")

    # speedup_ratio
    out("\n" + "=" * 100)
    out("speedup_ratio（warm/cold 路径长度比，<1 = warm 更快）")
    out("=" * 100)
    for case in ALL_CASES:
        w_vals = get_vals(data, 'G4', 'G4_warm', case, 'g_path_length')
        c_vals = get_vals(data, 'G4', 'G4_cold', case, 'g_path_length')
        w_m, w_s, _, _ = mean_std_median(w_vals)
        c_m, c_s, _, _ = mean_std_median(c_vals)
        if w_m is None or c_m is None or c_m == 0:
            out(f"  {case}: N/A")
            continue
        ratio = w_m / c_m
        verdict = "加速" if ratio < 1.0 else ("持平" if abs(ratio - 1.0) < 0.05 else "变慢")
        out(f"  {case}: warm={w_m:.2f}±{w_s:.2f}  cold={c_m:.2f}±{c_s:.2f}  ratio={ratio:.3f}  [{verdict}]")


# ============================================================
# CSV 输出
# ============================================================
def save_csv():
    csv_path = os.path.join(RESULTS_DIR, 'stats_tables.csv')
    rows = []

    for cfg in ['G1', 'G2', 'G3']:
        data = load_jsonl(cfg)
        for metric in METRICS_G123:
            for case in ALL_CASES:
                vals = get_vals(data, cfg, cfg, case, metric)
                m, s, med, n = mean_std_median(vals)
                if m is None:
                    continue
                rows.append({
                    'experiment': 'G1G2G3', 'config': cfg, 'metric': metric,
                    'case': case, 'density': 'H' if case in HIGH_DENSITY else 'L',
                    'mean': round(m, 6), 'std': round(s, 6),
                    'median': round(med, 6), 'n': n,
                })

    data_g4 = load_jsonl('G4')
    for metric in METRICS_G4:
        for case in ALL_CASES:
            for cfg_in_rec in ['G4_warm', 'G4_cold']:
                vals = get_vals(data_g4, 'G4', cfg_in_rec, case, metric)
                m, s, med, n = mean_std_median(vals)
                if m is None:
                    continue
                rows.append({
                    'experiment': 'G4', 'config': cfg_in_rec, 'metric': metric,
                    'case': case, 'density': 'H' if case in HIGH_DENSITY else 'L',
                    'mean': round(m, 6), 'std': round(s, 6),
                    'median': round(med, 6), 'n': n,
                })

    if not rows:
        out("[警告] 无数据可写 CSV")
        return

    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    out(f"\n[CSV] 已保存：{csv_path}")


# ============================================================
def main():
    out("=" * 100)
    out("论文统计分析报告")
    out(f"Results 目录: {RESULTS_DIR}")
    out("=" * 100)

    if not os.path.isdir(RESULTS_DIR):
        out(f"[错误] 目录不存在：{RESULTS_DIR}")
        return

    for cfg, path in CONFIG_DIRS.items():
        if os.path.isfile(path):
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    n_lines = sum(1 for l in f if l.strip())
            except Exception:
                n_lines = 0
            out(f"  [{cfg}] {path}  文件存在=True  行数={n_lines}")
        elif os.path.isdir(path):
            n_files = len(glob.glob(os.path.join(path, '*.jsonl')))
            out(f"  [{cfg}] {path}  目录存在=True  jsonl文件数={n_files}")
        else:
            out(f"  [{cfg}] {path}  不存在")

    analyze_g123()
    analyze_g4()
    save_csv()

    report_path = os.path.join(RESULTS_DIR, 'stats_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(_console_lines))
    out(f"\n[报告] 已保存：{report_path}")
    out("\n" + "=" * 100)
    out("完成。")
    out("=" * 100)


if __name__ == '__main__':
    main()