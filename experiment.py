import random
import math
import os
from collections import defaultdict, Counter

import matplotlib.pyplot as plt
import numpy as np

# ======================
# 字体配置
# ======================
plt.rcParams['font.sans-serif'] = ['Maple Mono NF CN', 'Consolas', 'SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# ======================
# 路径配置
# ======================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, '..', 'data')
RESULTS_DIR = os.path.join(BASE_DIR, '..', 'results', 'Main')

# ======================
# 颜色配置
# ======================
COLOR_ORIG = '#66fFA8'    # 原文本
COLOR_DBG = '#FF646D'     # De Bruijn
COLOR_NGRAM = '#6488FF'   # n-gram

# ======================
# 数据预处理
# ======================
def preprocess(text):
    """预处理：转小写，去除标点，保留空格用于分段"""
    # 去除标点符号，保留中文、英文、数字和空格
    result = []
    for c in text.lower():
        if c.isalnum() or c.isspace():
            result.append(c)
    return ''.join(result)


def load_corpus(filepath):
    """加载并预处理语料"""
    with open(filepath, 'r', encoding='utf-8') as f:
        text = f.read()
    return preprocess(text)


# ======================
# De Bruijn Graph
# ======================
class DeBruijnGraph:
    """字符级 De Bruijn 图"""

    def __init__(self, k):
        self.k = k
        self.graph = defaultdict(list)  # 节点 -> 后继节点列表
        self.nodes = set()  # 所有节点
        self.edges_count = 0

    def build(self, text):
        """从文本构建 De Bruijn 图"""
        self.graph.clear()
        self.nodes.clear()
        self.edges_count = 0

        for i in range(len(text) - self.k + 1):
            kmer = text[i:i + self.k]
            prefix = kmer[:-1]  # k-1 mer
            suffix = kmer[1:]    # k-1 mer
            self.graph[prefix].append(suffix)
            self.nodes.add(prefix)
            self.nodes.add(suffix)
            self.edges_count += 1

    def generate(self, max_length=1000, max_attempts=10):
        """从 De Bruijn 图生成文本"""
        if not self.graph:
            return ""

        for _ in range(max_attempts):
            # 随机选择一个起始节点（入度为0或随机选择）
            start = random.choice(list(self.nodes))
            result = start

            current = start
            consecutive_failures = 0
            max_failures = 50  # 允许一定次数的死路回退

            while len(result) < max_length:
                if current not in self.graph or not self.graph[current]:
                    # 尝试随机跳转到另一个节点继续
                    if len(result) > 10 and self.nodes:
                        current = random.choice(list(self.nodes))
                        consecutive_failures += 1
                        if consecutive_failures > max_failures:
                            break
                        continue
                    break

                next_node = random.choice(self.graph[current])
                result += next_node[-1]  # 添加新字符
                current = next_node
                consecutive_failures = 0

            if len(result) >= max_length * 0.5:  # 至少达到目标长度的一半
                return result[:max_length]

        return result

    def get_statistics(self):
        """获取图的统计信息"""
        in_degree = Counter()
        out_degree = Counter()

        for node, successors in self.graph.items():
            out_degree[node] = len(successors)
            for succ in successors:
                in_degree[succ] += 1

        return {
            'nodes': len(self.nodes),
            'edges': self.edges_count,
            'avg_out_degree': np.mean(list(out_degree.values())) if out_degree else 0,
            'avg_in_degree': np.mean(list(in_degree.values())) if in_degree else 0,
            'max_out_degree': max(out_degree.values()) if out_degree else 0,
            'max_in_degree': max(in_degree.values()) if in_degree else 0,
        }


# ======================
# n-gram 模型
# ======================
class NGramModel:
    """字符级 n-gram 模型"""

    def __init__(self, n):
        self.n = n
        self.model = defaultdict(list)  # n-1 context -> next char list
        self.contexts = []

    def build(self, text):
        """从文本构建 n-gram 模型"""
        self.model.clear()
        self.contexts = []

        for i in range(len(text) - self.n):
            context = text[i:i + self.n - 1]
            next_char = text[i + self.n - 1]
            self.model[context].append(next_char)
            if context not in self.contexts:
                self.contexts.append(context)

    def generate(self, max_length=1000):
        """用 n-gram 模型生成文本"""
        if not self.model:
            return ""

        start = random.choice(self.contexts)
        result = list(start)

        current = start
        for _ in range(max_length - self.n + 1):
            if current not in self.model or not self.model[current]:
                # 随机重新开始
                if self.contexts:
                    current = random.choice(self.contexts)
                    result = list(current)
                    continue
                break

            next_char = random.choice(self.model[current])
            result.append(next_char)
            current = ''.join(result[-self.n + 1:])

        return ''.join(result[:max_length])


# ======================
# 分析函数
# ======================
def entropy(text):
    """计算字符级香农熵"""
    if not text:
        return 0
    counter = Counter(text)
    total = len(text)
    return -sum((c / total) * math.log2(c / total) for c in counter.values())


def unique_kmers(text, k):
    """计算 unique k-mer 数量"""
    if len(text) < k:
        return 0
    return len(set(text[i:i + k] for i in range(len(text) - k + 1)))


def longest_repeat(text):
    """找到最长重复子串（贪心近似算法）"""
    n = len(text)
    if n < 2:
        return 0, ""

    # 使用后缀数组思想：找最长重复子串
    suffixes = [(text[i:], i) for i in range(n)]
    suffixes.sort()

    longest_len = 0
    longest_substr = ""

    for i in range(n - 1):
        s1 = suffixes[i][0]
        s2 = suffixes[i + 1][0]
        # 计算公共前缀长度
        min_len = min(len(s1), len(s2), 100)  # 限制最大搜索长度
        lcp = 0
        for j in range(min_len):
            if s1[j] == s2[j]:
                lcp += 1
            else:
                break

        if lcp > longest_len:
            longest_len = lcp
            longest_substr = s1[:lcp]

    return longest_len, longest_substr


def substring_diversity(text, k):
    """子串多样性：unique / total"""
    total = len(text) - k + 1
    if total <= 0:
        return 0
    unique = unique_kmers(text, k)
    return unique / total


def repetition_rate(text, k):
    """重复率：重复出现的 k-mer 比例"""
    if len(text) < k:
        return 0
    total = len(text) - k + 1
    counter = Counter(text[i:i + k] for i in range(total))
    repeated = sum(1 for c in counter.values() if c > 1)
    return repeated / len(counter) if counter else 0


def ngram_diversity(text, n):
    """n-gram 多样性"""
    return substring_diversity(text, n)


# ======================
# 主实验
# ======================
def run_experiment(corpus_path, ks=[3, 4, 5, 6, 7, 8, 9, 10, 11, 12], num_samples=50, gen_length=1000):
    """运行完整实验"""

    # 加载数据
    text = load_corpus(corpus_path)
    print(f"原始文本长度: {len(text)}")
    print(f"预处理后长度: {len(text)}")
    print(f"预处理后 entropy: {entropy(text):.4f}")
    print()

    results = {
        'original': {
            'text': text,
            'entropy': entropy(text),
            'unique_kmers': {k: unique_kmers(text, k) for k in ks},
            'longest_repeat_len': longest_repeat(text)[0],
            'diversity': {k: substring_diversity(text, k) for k in ks},
            'repetition_rate': {k: repetition_rate(text, k) for k in ks},
        },
        'debruijn': {},
        'ngram': {},
    }

    # 对每个 k 值进行实验
    for k in ks:
        print(f"\n{'='*60}")
        print(f"k = {k}")
        print(f"{'='*60}")

        # De Bruijn Graph
        dbg = DeBruijnGraph(k)
        dbg.build(text)
        dbg_stats = dbg.get_statistics()
        print(f"De Bruijn 图: {dbg_stats['nodes']} 节点, {dbg_stats['edges']} 边")

        dbg_generated = []
        for i in range(num_samples):
            gen = dbg.generate(gen_length)
            dbg_generated.append(gen)

        # n-gram
        ng = NGramModel(k)
        ng.build(text)
        ng_generated = []
        for i in range(num_samples):
            gen = ng.generate(gen_length)
            ng_generated.append(gen)

        # 分析生成的文本
        def analyze_generated(texts, name):
            lengths = [len(t) for t in texts]
            avg_len = np.mean(lengths)
            min_len = min(lengths)
            max_len = max(lengths)

            entropies = [entropy(t) for t in texts]
            avg_entropy = np.mean(entropies)

            unique_counts = [unique_kmers(t, k) for t in texts]
            avg_unique = np.mean(unique_counts)

            longest_repeats = [longest_repeat(t)[0] for t in texts]
            avg_longest_repeat = np.mean(longest_repeats)

            diversities = [substring_diversity(t, k) for t in texts]
            avg_diversity = np.mean(diversities)

            repetition_rates = [repetition_rate(t, k) for t in texts]
            avg_repetition = np.mean(repetition_rates)

            return {
                'lengths': lengths,
                'avg_length': avg_len,
                'min_length': min_len,
                'max_length': max_len,
                'entropies': entropies,
                'avg_entropy': avg_entropy,
                'unique_kmers': unique_counts,
                'avg_unique_kmers': avg_unique,
                'longest_repeats': longest_repeats,
                'avg_longest_repeat': avg_longest_repeat,
                'diversities': diversities,
                'avg_diversity': avg_diversity,
                'repetition_rates': repetition_rates,
                'avg_repetition_rate': avg_repetition,
                'samples': texts,
            }

        results['debruijn'][k] = analyze_generated(dbg_generated, "De Bruijn")
        results['ngram'][k] = analyze_generated(ng_generated, "n-gram")

    # 打印汇总表格
    print("\n" + "=" * 100)
    print("实验结果汇总")
    print("=" * 100)
    header = f"{'k':>3} | {'方法':>12} | {'长度':>12} | {'Entropy':>10} | {'Unique k-mer':>12} | {'最长重复':>10} | {'多样性':>8} | {'重复率':>8}"
    print("-" * 100)
    print(header)
    print("-" * 100)

    for k in ks:
        for method, method_name in [('debruijn', 'De Bruijn'), ('ngram', 'n-gram')]:
            vals = results[method][k]
            print(f"{k:>3} | {method_name:>12} | {vals['avg_length']:>10.1f}-{vals['max_length']:<2} | {vals['avg_entropy']:>10.4f} | {vals['avg_unique_kmers']:>12.1f} | {vals['avg_longest_repeat']:>10.1f} | {vals['avg_diversity']:>8.4f} | {vals['avg_repetition_rate']:>8.4f}")
        print("-" * 100)

    return results, text


# ======================
# CSV 导出
# ======================
def export_to_csv(results, original_text, output_dir, filename="experiment_results.csv"):
    """导出实验结果到 CSV 文件"""
    import csv

    ks = list(results['debruijn'].keys())

    csv_file = os.path.join(output_dir, filename)
    with open(csv_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)

        writer.writerow([
            'k', 'method', 'avg_length', 'min_length', 'max_length',
            'avg_entropy', 'avg_unique_kmers', 'avg_longest_repeat',
            'avg_diversity', 'avg_repetition_rate'
        ])

        for k in ks:
            for method, method_name in [('debruijn', 'De Bruijn'), ('ngram', 'n-gram')]:
                vals = results[method][k]
                writer.writerow([
                    k, method_name,
                    f'{vals["avg_length"]:.2f}',
                    f'{vals["min_length"]}',
                    f'{vals["max_length"]}',
                    f'{vals["avg_entropy"]:.4f}',
                    f'{vals["avg_unique_kmers"]:.2f}',
                    f'{vals["avg_longest_repeat"]:.2f}',
                    f'{vals["avg_diversity"]:.4f}',
                    f'{vals["avg_repetition_rate"]:.4f}'
                ])

    print(f"已保存: {csv_file}")


# ======================
# 可视化
# ======================
def plot_results(results, original_text, prefix=""):
    """绘制丰富的可视化图表"""

    os.makedirs(RESULTS_DIR, exist_ok=True)
    ks = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    num_map = ['01', '02', '03', '04', '05', '06', '07', '08', '09', '10']
    idx = 0

    def fname(name):
        nonlocal idx
        if idx >= len(num_map):
            idx = 0
        num = num_map[idx]
        idx += 1
        if prefix:
            return f"{prefix}_{name}.png"
        return f"{num}_{name}.png"

    # ==================== 图1: 综合对比柱状图 ====================
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('De Bruijn Graph vs n-gram 综合对比', fontsize=16, fontweight='bold')

    # 1.1 Entropy 对比
    ax1 = axes[0, 0]
    x = np.arange(len(ks))
    width = 0.35

    dbg_entropy = [results['debruijn'][k]['avg_entropy'] for k in ks]
    ngram_entropy = [results['ngram'][k]['avg_entropy'] for k in ks]
    orig_entropy = results['original']['entropy']

    bars1 = ax1.bar(x - width/2, dbg_entropy, width, label='De Bruijn', color=COLOR_DBG, alpha=0.8)
    bars2 = ax1.bar(x + width/2, ngram_entropy, width, label='n-gram', color=COLOR_NGRAM, alpha=0.8)
    ax1.axhline(y=orig_entropy, color=COLOR_ORIG, linestyle='--', linewidth=2, label=f'原文本 ({orig_entropy:.3f})')

    ax1.set_xlabel('k 值')
    ax1.set_ylabel('Entropy')
    ax1.set_title('字符级香农熵对比')
    ax1.set_xticks(x)
    ax1.set_xticklabels([k for k in ks])
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)

    # 1.2 Unique k-mer 数量
    ax2 = axes[0, 1]

    dbg_unique = [results['debruijn'][k]['avg_unique_kmers'] for k in ks]
    ngram_unique = [results['ngram'][k]['avg_unique_kmers'] for k in ks]
    orig_unique = [results['original']['unique_kmers'][k] for k in ks]

    ax2.bar(x - width/2, dbg_unique, width, label='De Bruijn', color=COLOR_DBG, alpha=0.8)
    ax2.bar(x + width/2, ngram_unique, width, label='n-gram', color=COLOR_NGRAM, alpha=0.8)
    ax2.plot(x, orig_unique, 'o-', color=COLOR_ORIG, linewidth=2, markersize=8, label='原文本')

    ax2.set_xlabel('k 值')
    ax2.set_ylabel('Unique k-mer 数量')
    ax2.set_title('k-mer 多样性对比')
    ax2.set_xticks(x)
    ax2.set_xticklabels([k for k in ks])
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)

    # 1.3 最长重复子串长度
    ax3 = axes[1, 0]

    dbg_longest = [results['debruijn'][k]['avg_longest_repeat'] for k in ks]
    ngram_longest = [results['ngram'][k]['avg_longest_repeat'] for k in ks]
    orig_longest = results['original']['longest_repeat_len']

    ax3.bar(x - width/2, dbg_longest, width, label='De Bruijn', color=COLOR_DBG, alpha=0.8)
    ax3.bar(x + width/2, ngram_longest, width, label='n-gram', color=COLOR_NGRAM, alpha=0.8)
    ax3.axhline(y=orig_longest, color=COLOR_ORIG, linestyle='--', linewidth=2, label=f'原文本 ({orig_longest})')

    ax3.set_xlabel('k 值')
    ax3.set_ylabel('最长重复子串长度')
    ax3.set_title('重复结构对比')
    ax3.set_xticks(x)
    ax3.set_xticklabels([k for k in ks])
    ax3.legend()
    ax3.grid(axis='y', alpha=0.3)

    # 1.4 生成文本平均长度
    ax4 = axes[1, 1]

    dbg_lengths = [results['debruijn'][k]['avg_length'] for k in ks]
    ngram_lengths = [results['ngram'][k]['avg_length'] for k in ks]

    ax4.bar(x - width/2, dbg_lengths, width, label='De Bruijn', color=COLOR_DBG, alpha=0.8)
    ax4.bar(x + width/2, ngram_lengths, width, label='n-gram', color=COLOR_NGRAM, alpha=0.8)
    ax4.axhline(y=1000, color='gray', linestyle=':', linewidth=2, label='目标长度 (1000)')

    ax4.set_xlabel('k 值')
    ax4.set_ylabel('平均生成长度')
    ax4.set_title('生成能力对比')
    ax4.set_xticks(x)
    ax4.set_xticklabels([k for k in ks])
    ax4.legend()
    ax4.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, fname('comparison_bar')), dpi=150, bbox_inches='tight')
    print(f"已保存: {fname('comparison_bar')}")
    plt.close()

    # ==================== 图2: 箱线图对比 ====================
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('生成文本质量分布 (箱线图)', fontsize=16, fontweight='bold')

    # 2.1 Entropy 分布
    ax1 = axes[0, 0]
    dbg_entropy_data = [results['debruijn'][k]['entropies'] for k in ks]
    ngram_entropy_data = [results['ngram'][k]['entropies'] for k in ks]

    bp1 = ax1.boxplot(dbg_entropy_data, positions=np.arange(len(ks)) - 0.2, widths=0.35,
                      patch_artist=True, boxprops=dict(facecolor=COLOR_DBG, alpha=0.6))
    bp2 = ax1.boxplot(ngram_entropy_data, positions=np.arange(len(ks)) + 0.2, widths=0.35,
                      patch_artist=True, boxprops=dict(facecolor=COLOR_NGRAM, alpha=0.6))
    ax1.axhline(y=results['original']['entropy'], color=COLOR_ORIG, linestyle='--', linewidth=2)

    ax1.set_xlabel('k 值')
    ax1.set_ylabel('Entropy')
    ax1.set_title('Entropy 分布')
    ax1.set_xticks(range(len(ks)))
    ax1.set_xticklabels([k for k in ks])
    ax1.legend([bp1["boxes"][0], bp2["boxes"][0]], ['De Bruijn', 'n-gram'], loc='upper right')
    ax1.grid(axis='y', alpha=0.3)

    # 2.2 Unique k-mer 分布
    ax2 = axes[0, 1]
    dbg_unique_data = [results['debruijn'][k]['unique_kmers'] for k in ks]
    ngram_unique_data = [results['ngram'][k]['unique_kmers'] for k in ks]

    bp3 = ax2.boxplot(dbg_unique_data, positions=np.arange(len(ks)) - 0.2, widths=0.35,
                patch_artist=True, boxprops=dict(facecolor=COLOR_DBG, alpha=0.6))
    bp4 = ax2.boxplot(ngram_unique_data, positions=np.arange(len(ks)) + 0.2, widths=0.35,
                patch_artist=True, boxprops=dict(facecolor=COLOR_NGRAM, alpha=0.6))

    ax2.set_xlabel('k 值')
    ax2.set_ylabel('Unique k-mer 数量')
    ax2.set_title('k-mer 多样性分布')
    ax2.set_xticks(range(len(ks)))
    ax2.set_xticklabels([k for k in ks])
    ax2.legend([bp3["boxes"][0], bp4["boxes"][0]], ['De Bruijn', 'n-gram'], loc='upper right')
    ax2.grid(axis='y', alpha=0.3)

    # 2.3 最长重复子串分布
    ax3 = axes[1, 0]
    dbg_longest_data = [results['debruijn'][k]['longest_repeats'] for k in ks]
    ngram_longest_data = [results['ngram'][k]['longest_repeats'] for k in ks]

    bp5 = ax3.boxplot(dbg_longest_data, positions=np.arange(len(ks)) - 0.2, widths=0.35,
                patch_artist=True, boxprops=dict(facecolor=COLOR_DBG, alpha=0.6))
    bp6 = ax3.boxplot(ngram_longest_data, positions=np.arange(len(ks)) + 0.2, widths=0.35,
                patch_artist=True, boxprops=dict(facecolor=COLOR_NGRAM, alpha=0.6))

    ax3.set_xlabel('k 值')
    ax3.set_ylabel('最长重复子串长度')
    ax3.set_title('重复结构分布')
    ax3.set_xticks(range(len(ks)))
    ax3.set_xticklabels([k for k in ks])
    ax3.legend([bp5["boxes"][0], bp6["boxes"][0]], ['De Bruijn', 'n-gram'], loc='upper right')
    ax3.grid(axis='y', alpha=0.3)

    # 2.4 生成长度分布
    ax4 = axes[1, 1]
    dbg_length_data = [results['debruijn'][k]['lengths'] for k in ks]
    ngram_length_data = [results['ngram'][k]['lengths'] for k in ks]

    bp7 = ax4.boxplot(dbg_length_data, positions=np.arange(len(ks)) - 0.2, widths=0.35,
                patch_artist=True, boxprops=dict(facecolor=COLOR_DBG, alpha=0.6))
    bp8 = ax4.boxplot(ngram_length_data, positions=np.arange(len(ks)) + 0.2, widths=0.35,
                patch_artist=True, boxprops=dict(facecolor=COLOR_NGRAM, alpha=0.6))
    ax4.axhline(y=1000, color='gray', linestyle=':', linewidth=2)

    ax4.set_xlabel('k 值')
    ax4.set_ylabel('生成文本长度')
    ax4.set_title('生成长度分布')
    ax4.set_xticks(range(len(ks)))
    ax4.set_xticklabels([k for k in ks])
    ax4.legend([bp7["boxes"][0], bp8["boxes"][0]], ['De Bruijn', 'n-gram'], loc='lower right')
    ax4.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, fname('boxplot_comparison')), dpi=150, bbox_inches='tight')
    print(f"已保存: {fname('boxplot_comparison')}")
    plt.close()

    # ==================== 图3: 折线图趋势 ====================
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('指标随 k 值变化趋势', fontsize=16, fontweight='bold')

    # 3.1 Entropy 趋势
    ax1 = axes[0, 0]
    ax1.plot(ks, dbg_entropy, 'o-', color=COLOR_DBG, linewidth=2, markersize=10, label='De Bruijn')
    ax1.plot(ks, ngram_entropy, 's-', color=COLOR_NGRAM, linewidth=2, markersize=10, label='n-gram')
    ax1.axhline(y=orig_entropy, color=COLOR_ORIG, linestyle='--', linewidth=2, label='原文本')
    ax1.fill_between(ks, dbg_entropy, alpha=0.2, color=COLOR_DBG)
    ax1.fill_between(ks, ngram_entropy, alpha=0.2, color=COLOR_NGRAM)

    ax1.set_xlabel('k 值')
    ax1.set_ylabel('Entropy')
    ax1.set_title('Entropy vs k')
    ax1.legend()
    ax1.grid(alpha=0.3)

    # 3.2 Unique k-mer 趋势
    ax2 = axes[0, 1]
    ax2.plot(ks, dbg_unique, 'o-', color=COLOR_DBG, linewidth=2, markersize=10, label='De Bruijn')
    ax2.plot(ks, ngram_unique, 's-', color=COLOR_NGRAM, linewidth=2, markersize=10, label='n-gram')
    ax2.plot(ks, orig_unique, '^-', color=COLOR_ORIG, linewidth=2, markersize=10, label='原文本')

    ax2.set_xlabel('k 值')
    ax2.set_ylabel('Unique k-mer 数量')
    ax2.set_title('k-mer 多样性 vs k')
    ax2.legend()
    ax2.grid(alpha=0.3)

    # 3.3 最长重复子串趋势
    ax3 = axes[1, 0]
    ax3.plot(ks, dbg_longest, 'o-', color=COLOR_DBG, linewidth=2, markersize=10, label='De Bruijn')
    ax3.plot(ks, ngram_longest, 's-', color=COLOR_NGRAM, linewidth=2, markersize=10, label='n-gram')
    ax3.axhline(y=orig_longest, color=COLOR_ORIG, linestyle='--', linewidth=2, label=f'原文本 ({orig_longest})')

    ax3.set_xlabel('k 值')
    ax3.set_ylabel('最长重复子串长度')
    ax3.set_title('重复结构 vs k')
    ax3.legend()
    ax3.grid(alpha=0.3)

    # 3.4 生成长度趋势
    ax4 = axes[1, 1]
    ax4.plot(ks, dbg_lengths, 'o-', color=COLOR_DBG, linewidth=2, markersize=10, label='De Bruijn')
    ax4.plot(ks, ngram_lengths, 's-', color=COLOR_NGRAM, linewidth=2, markersize=10, label='n-gram')
    ax4.axhline(y=1000, color='gray', linestyle=':', linewidth=2, label='目标长度')

    ax4.set_xlabel('k 值')
    ax4.set_ylabel('平均生成长度')
    ax4.set_title('生成能力 vs k')
    ax4.legend()
    ax4.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, fname('line_trend')), dpi=150, bbox_inches='tight')
    print(f"已保存: {fname('line_trend')}")
    plt.close()

    # ==================== 图4: De Bruijn 图结构 ====================
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('De Bruijn 图结构分析', fontsize=16, fontweight='bold')

    # 收集各 k 的图统计
    dbg_stats = []
    for k in ks:
        dbg = DeBruijnGraph(k)
        dbg.build(original_text)
        dbg_stats.append(dbg.get_statistics())

    # 4.1 节点数 vs k
    ax1 = axes[0, 0]
    nodes = [s['nodes'] for s in dbg_stats]
    edges = [s['edges'] for s in dbg_stats]

    ax1.plot(ks, nodes, 'o-', color=COLOR_DBG, linewidth=2, markersize=10, label='节点数')
    ax1.plot(ks, edges, 's-', color=COLOR_NGRAM, linewidth=2, markersize=10, label='边数')
    ax1.set_xlabel('k 值')
    ax1.set_ylabel('数量')
    ax1.set_title('De Bruijn 图大小 vs k')
    ax1.legend()
    ax1.grid(alpha=0.3)

    # 4.2 平均出度/入度 vs k
    ax2 = axes[0, 1]
    avg_out = [s['avg_out_degree'] for s in dbg_stats]
    avg_in = [s['avg_in_degree'] for s in dbg_stats]

    ax2.plot(ks, avg_out, 'o-', color=COLOR_DBG, linewidth=2, markersize=10, label='平均出度')
    ax2.plot(ks, avg_in, 's-', color=COLOR_NGRAM, linewidth=2, markersize=10, label='平均入度')
    ax2.set_xlabel('k 值')
    ax2.set_ylabel('度')
    ax2.set_title('De Bruijn 图平均度 vs k')
    ax2.legend()
    ax2.grid(alpha=0.3)

    # 4.3 最大出度/入度 vs k
    ax3 = axes[1, 0]
    max_out = [s['max_out_degree'] for s in dbg_stats]
    max_in = [s['max_in_degree'] for s in dbg_stats]

    ax3.plot(ks, max_out, 'o-', color=COLOR_DBG, linewidth=2, markersize=10, label='最大出度')
    ax3.plot(ks, max_in, 's-', color=COLOR_NGRAM, linewidth=2, markersize=10, label='最大入度')
    ax3.set_xlabel('k 值')
    ax3.set_ylabel('度')
    ax3.set_title('De Bruijn 图最大度 vs k')
    ax3.legend()
    ax3.grid(alpha=0.3)

    # 4.4 图密度 (边/节点比)
    ax4 = axes[1, 1]
    density = [e / n if n > 0 else 0 for n, e in zip(nodes, edges)]

    ax4.plot(ks, density, 'o-', color='#6A4C93', linewidth=2, markersize=10, label='边/节点比')
    ax4.fill_between(ks, density, alpha=0.3, color='#6A4C93')
    ax4.set_xlabel('k 值')
    ax4.set_ylabel('密度 (边/节点)')
    ax4.set_title('De Bruijn 图密度 vs k')
    ax4.legend()
    ax4.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, fname('debruijn_structure')), dpi=150, bbox_inches='tight')
    print(f"已保存: {fname('debruijn_structure')}")
    plt.close()

    # ==================== 图6: 多样性与重复率对比 ====================
    fig, axes = plt.subplots(2, 1, figsize=(12, 10))
    fig.suptitle('k-mer 多样性与重复率对比', fontsize=16, fontweight='bold')

    x = np.arange(len(ks))
    width = 0.35

    # 6.1 多样性对比
    ax1 = axes[0]
    dbg_div = [results['debruijn'][k]['avg_diversity'] for k in ks]
    ngram_div = [results['ngram'][k]['avg_diversity'] for k in ks]

    ax1.bar(x - width/2, dbg_div, width, label='De Bruijn', color=COLOR_DBG, alpha=0.8)
    ax1.bar(x + width/2, ngram_div, width, label='n-gram', color=COLOR_NGRAM, alpha=0.8)

    ax1.set_xlabel('k 值')
    ax1.set_ylabel('多样性 (unique/total)')
    ax1.set_title('k-mer 多样性对比')
    ax1.set_xticks(x)
    ax1.set_xticklabels([k for k in ks])
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)
    ax1.set_ylim(0.8, 1.02)

    # 6.2 重复率对比
    ax2 = axes[1]
    dbg_rep = [results['debruijn'][k]['avg_repetition_rate'] for k in ks]
    ngram_rep = [results['ngram'][k]['avg_repetition_rate'] for k in ks]

    ax2.bar(x - width/2, dbg_rep, width, label='De Bruijn', color=COLOR_DBG, alpha=0.8)
    ax2.bar(x + width/2, ngram_rep, width, label='n-gram', color=COLOR_NGRAM, alpha=0.8)

    ax2.set_xlabel('k 值')
    ax2.set_ylabel('重复率 (repeated/total)')
    ax2.set_title('k-mer 重复率对比')
    ax2.set_xticks(x)
    ax2.set_xticklabels([k for k in ks])
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, fname('diversity_comparison')), dpi=150, bbox_inches='tight')
    print(f"已保存: {fname('diversity_comparison')}")
    plt.close()

    # ==================== 图6: 雷达图对比 ====================
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    fig.suptitle('方法对比雷达图', fontsize=16, fontweight='bold')

    # 为每个 k 值创建雷达图
    for idx, k in enumerate([3, 5, 7, 9]):  # 选择 4 个有代表性的 k 值
        ax = axes[idx // 2, idx % 2]

        # 归一化各项指标到 0-1 范围
        categories = ['Entropy', 'Unique k-mer', 'Longest Repeat', 'Diversity', 'Length Ratio']

        # 计算各项指标的归一化值
        orig_entropy = results['original']['entropy']
        orig_unique = results['original']['unique_kmers'][k]
        orig_longest = results['original']['longest_repeat_len']

        dbg_vals = results['debruijn'][k]
        ngram_vals = results['ngram'][k]

        # Entropy: 越接近原文本越好
        dbg_entropy_norm = min(dbg_vals['avg_entropy'] / orig_entropy, 2) if orig_entropy > 0 else 0
        ngram_entropy_norm = min(ngram_vals['avg_entropy'] / orig_entropy, 2) if orig_entropy > 0 else 0

        # Unique k-mer: 越接近原文本越好
        dbg_unique_norm = min(dbg_vals['avg_unique_kmers'] / orig_unique, 2) if orig_unique > 0 else 0
        ngram_unique_norm = min(ngram_vals['avg_unique_kmers'] / orig_unique, 2) if orig_unique > 0 else 0

        # Longest repeat: 越接近原文本越好
        dbg_longest_norm = min(dbg_vals['avg_longest_repeat'] / orig_longest, 2) if orig_longest > 0 else 0
        ngram_longest_norm = min(ngram_vals['avg_longest_repeat'] / orig_longest, 2) if orig_longest > 0 else 0

        # Diversity: 越接近1越好
        dbg_diversity_norm = dbg_vals['avg_diversity']
        ngram_diversity_norm = ngram_vals['avg_diversity']

        # Length ratio: 越接近1越好
        dbg_length_norm = min(dbg_vals['avg_length'] / 1000, 1)
        ngram_length_norm = min(ngram_vals['avg_length'] / 1000, 1)

        dbg_radar = [dbg_entropy_norm, dbg_unique_norm, dbg_longest_norm, dbg_diversity_norm, dbg_length_norm]
        ngram_radar = [ngram_entropy_norm, ngram_unique_norm, ngram_longest_norm, ngram_diversity_norm, ngram_length_norm]

        # 雷达图
        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
        angles += angles[:1]  # 闭合

        dbg_radar += dbg_radar[:1]
        ngram_radar += ngram_radar[:1]

        ax = axes[idx // 2, idx % 2]
        ax.remove()
        ax = fig.add_subplot(2, 2, idx + 1, projection='polar')
        ax.plot(angles, dbg_radar, 'o-', linewidth=2, label='De Bruijn', color=COLOR_DBG)
        ax.fill(angles, dbg_radar, alpha=0.25, color=COLOR_DBG)
        ax.plot(angles, ngram_radar, 's-', linewidth=2, label='n-gram', color=COLOR_NGRAM)
        ax.fill(angles, ngram_radar, alpha=0.25, color=COLOR_NGRAM)

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories)
        ax.set_title(k)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, fname('radar_comparison')), dpi=150, bbox_inches='tight')
    print(f"已保存: {fname('radar_comparison')}")
    plt.close()

    # ==================== 图7: 生成长度分布 ====================
    fig, ax = plt.subplots(figsize=(14, 8))
    fig.suptitle('各 k 值生成文本长度分布对比', fontsize=16, fontweight='bold')

    # 准备数据
    dbg_all_lengths = []
    ngram_all_lengths = []
    positions_dbg = []
    positions_ngram = []
    labels = []

    for i, k in enumerate(ks):
        dbg_all_lengths.append(results['debruijn'][k]['lengths'])
        ngram_all_lengths.append(results['ngram'][k]['lengths'])
        positions_dbg.append(i * 3 - 0.2)
        positions_ngram.append(i * 3 + 0.2)
        labels.append(k)

    # 绘制箱线图
    bp1 = ax.boxplot(dbg_all_lengths, positions=positions_dbg, widths=0.35,
                     patch_artist=True, boxprops=dict(facecolor=COLOR_DBG, alpha=0.6))
    bp2 = ax.boxplot(ngram_all_lengths, positions=positions_ngram, widths=0.35,
                     patch_artist=True, boxprops=dict(facecolor=COLOR_NGRAM, alpha=0.6))

    ax.axhline(y=1000, color='gray', linestyle=':', linewidth=2, label='目标长度')

    ax.set_xlabel('k 值')
    ax.set_ylabel('生成文本长度')
    ax.set_title('De Bruijn vs n-gram 生成长度分布')
    ax.set_xticks([i * 3 for i in range(len(ks))])
    ax.set_xticklabels(labels)
    ax.legend([bp1["boxes"][0], bp2["boxes"][0], plt.Line2D([0], [0], color='gray', linestyle=':', linewidth=2)],
              ['De Bruijn', 'n-gram', '目标长度'], loc='upper right')
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, fname('length_distribution')), dpi=150, bbox_inches='tight')
    print(f"已保存: {fname('length_distribution')}")
    plt.close()

    # ==================== 图8: 覆盖率分析 ====================
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('生成文本对原始 k-mer 的覆盖率分析', fontsize=16, fontweight='bold')

    original_kmers = {}
    for k in ks:
        original_kmers[k] = set(original_text[i:i+k] for i in range(len(original_text) - k + 1))

    coverage_data = {'debruijn': [], 'ngram': []}
    unseen_data = {'debruijn': [], 'ngram': []}

    for k in ks:
        for method in ['debruijn', 'ngram']:
            coverages = []
            un_seens = []
            for sample in results[method][k]['samples']:
                sample_kmers = set(sample[i:i+k] for i in range(len(sample) - k + 1)) if len(sample) >= k else set()
                coverage = len(sample_kmers & original_kmers[k]) / len(original_kmers[k]) if original_kmers[k] else 0
                unseen = len(sample_kmers - original_kmers[k]) / len(sample_kmers) if sample_kmers else 0
                coverages.append(coverage)
                un_seens.append(unseen)

            coverage_data[method].append(np.mean(coverages))
            unseen_data[method].append(np.mean(un_seens))

    # 9.1 覆盖率
    ax1 = axes[0, 0]
    x = np.arange(len(ks))
    width = 0.35

    ax1.bar(x - width/2, coverage_data['debruijn'], width, label='De Bruijn', color=COLOR_DBG, alpha=0.8)
    ax1.bar(x + width/2, coverage_data['ngram'], width, label='n-gram', color=COLOR_NGRAM, alpha=0.8)

    ax1.set_xlabel('k 值')
    ax1.set_ylabel('覆盖率')
    ax1.set_title('生成文本对原文本 k-mer 的覆盖率')
    ax1.set_xticks(x)
    ax1.set_xticklabels([k for k in ks])
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)

    # 9.2 未登录词比例
    ax2 = axes[0, 1]

    ax2.bar(x - width/2, unseen_data['debruijn'], width, label='De Bruijn', color=COLOR_DBG, alpha=0.8)
    ax2.bar(x + width/2, unseen_data['ngram'], width, label='n-gram', color=COLOR_NGRAM, alpha=0.8)

    ax2.set_xlabel('k 值')
    ax2.set_ylabel('未登录比例')
    ax2.set_title('生成文本中未在原文本出现的 k-mer 比例')
    ax2.set_xticks(x)
    ax2.set_xticklabels([k for k in ks])
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)

    # 9.3 覆盖率趋势
    ax3 = axes[1, 0]
    ax3.plot(ks, coverage_data['debruijn'], 'o-', color=COLOR_DBG, linewidth=2, markersize=10, label='De Bruijn')
    ax3.plot(ks, coverage_data['ngram'], 's-', color=COLOR_NGRAM, linewidth=2, markersize=10, label='n-gram')
    ax3.fill_between(ks, coverage_data['debruijn'], alpha=0.2, color=COLOR_DBG)
    ax3.fill_between(ks, coverage_data['ngram'], alpha=0.2, color=COLOR_NGRAM)

    ax3.set_xlabel('k 值')
    ax3.set_ylabel('覆盖率')
    ax3.set_title('覆盖率 vs k')
    ax3.legend()
    ax3.grid(alpha=0.3)

    # 9.4 未登录词趋势
    ax4 = axes[1, 1]
    ax4.plot(ks, unseen_data['debruijn'], 'o-', color=COLOR_DBG, linewidth=2, markersize=10, label='De Bruijn')
    ax4.plot(ks, unseen_data['ngram'], 's-', color=COLOR_NGRAM, linewidth=2, markersize=10, label='n-gram')
    ax4.fill_between(ks, unseen_data['debruijn'], alpha=0.2, color=COLOR_DBG)
    ax4.fill_between(ks, unseen_data['ngram'], alpha=0.2, color=COLOR_NGRAM)

    ax4.set_xlabel('k 值')
    ax4.set_ylabel('未登录比例')
    ax4.set_title('未登录词比例 vs k')
    ax4.legend()
    ax4.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, fname('coverage_analysis')), dpi=150, bbox_inches='tight')
    print(f"已保存: {fname('coverage_analysis')}")
    plt.close()

    # ==================== 图9: 汇总表格 ====================
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.axis('off')
    fig.suptitle('实验结果总结', fontsize=16, fontweight='bold')

    # 创建表格数据
    table_data = []
    headers = ['k值', '方法', 'Avg Length', 'Entropy', 'Unique k-mer', 'Longest Repeat', 'Diversity']

    for k in ks:
        for method, label in [('debruijn', 'De Bruijn'), ('ngram', 'n-gram')]:
            vals = results[method][k]
            row = [
                k,
                label,
                f'{vals["avg_length"]:.1f}',
                f'{vals["avg_entropy"]:.4f}',
                f'{vals["avg_unique_kmers"]:.1f}',
                f'{vals["avg_longest_repeat"]:.1f}',
                f'{vals["avg_diversity"]:.4f}',
            ]
            table_data.append(row)

    # 添加原文本行
    table_data.append([
        '原文本', '-',
        f'{len(original_text)}',
        f'{results["original"]["entropy"]:.4f}',
        '-', '-', '-'
    ])

    table = ax.table(
        cellText=table_data,
        colLabels=headers,
        cellLoc='center',
        loc='center',
        colColours=['#f0f0f0'] * len(headers)
    )

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.8)

    # 设置行颜色
    for i in range(0, len(table_data), 2):
        for j in range(len(headers)):
            table[(i+1, j)].set_facecolor('#e6f2ff')
    for i in range(1, len(table_data), 2):
        for j in range(len(headers)):
            table[(i+1, j)].set_facecolor('#fff2e6')

    # 原文本行特殊颜色
    last_row = len(table_data)
    for j in range(len(headers)):
        table[(last_row, j)].set_facecolor('#e6ffe6')

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, fname('summary_table')), dpi=150, bbox_inches='tight')
    print(f"已保存: {fname('summary_table')}")
    plt.close()

    print(f"\n所有图表已保存到: {RESULTS_DIR}")


# ======================
# 主程序
# ======================
if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)

    corpus_path = os.path.join(DATA_DIR, 'corpus.txt')

    print("="*60)
    print("De Bruijn Graph vs n-gram 文本生成实验")
    print("="*60)
    print()

    text = load_corpus(corpus_path)
    full_length = len(text)
    part_length = full_length // 4

    print(f"全文长度: {full_length}")
    print(f"部分长度 (1/4): {part_length}")
    print()

    # ===== 实验1: 部分生成 =====
    print("="*60)
    print("实验 1: 部分生成 (25% 原文长度)")
    print("="*60)

    results_part, _ = run_experiment(
        corpus_path,
        ks=[3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
        num_samples=50,
        gen_length=part_length
    )

    # ===== 实验2: 全量生成 =====
    print("\n" + "="*60)
    print("实验 2: 全量生成 (100% 原文长度)")
    print("="*60)

    results_full, _ = run_experiment(
        corpus_path,
        ks=[3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
        num_samples=50,
        gen_length=full_length
    )

    # 生成可视化
    print("\n开始生成可视化图表...")
    print("-"*40)
    plot_results(results_part, text, "01_part")
    plot_results(results_full, text, "02_full")

    # 导出 CSV
    print("\n开始导出数据到 CSV...")
    print("-"*40)
    export_to_csv(results_part, text, RESULTS_DIR, "01_part_results.csv")
    export_to_csv(results_full, text, RESULTS_DIR, "02_full_results.csv")

    print("\n" + "="*60)
    print("实验完成!")
    print("="*60)