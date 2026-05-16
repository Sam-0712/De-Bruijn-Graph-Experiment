import random
import math
import os
from collections import defaultdict, Counter

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.sans-serif'] = ['Maple Mono NF CN', 'Consolas', 'SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, '..', 'data')
RESULTS_DIR = os.path.join(BASE_DIR, '..', 'results')

A1_DIR = os.path.join(RESULTS_DIR, 'A1_eulerian')
A2_DIR = os.path.join(RESULTS_DIR, 'A2_analysis')

COLOR_ORIG = '#66fFA8'
COLOR_DBG = '#FF646D'
COLOR_NGRAM = '#6488FF'
COLOR_EULER = '#FFD700'


def preprocess(text):
    result = []
    for c in text.lower():
        if c.isalnum() or c.isspace():
            result.append(c)
    return ''.join(result)


def load_corpus(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        text = f.read()
    return preprocess(text)


def entropy(text):
    if not text:
        return 0
    counter = Counter(text)
    total = len(text)
    return -sum((c / total) * math.log2(c / total) for c in counter.values())


def unique_kmers(text, k):
    if len(text) < k:
        return 0
    return len(set(text[i:i + k] for i in range(len(text) - k + 1)))


def substring_diversity(text, k):
    if len(text) < k:
        return 0
    kmers = [text[i:i + k] for i in range(len(text) - k + 1)]
    return len(set(kmers)) / len(kmers) if kmers else 0


def repetition_rate(text, k):
    if len(text) < k:
        return 0
    kmers = [text[i:i + k] for i in range(len(text) - k + 1)]
    counter = Counter(kmers)
    repeated = sum(1 for c in counter.values() if c > 1)
    return repeated / len(counter) if counter else 0


def kmer_coverage(generated_text, original_kmers, k):
    """计算 k-mer 覆盖率"""
    if len(generated_text) < k:
        return 0
    gen_kmers = set(generated_text[i:i+k] for i in range(len(generated_text) - k + 1))
    return len(gen_kmers & original_kmers) / len(original_kmers) if original_kmers else 0


def novel_ratio(generated_text, original_kmers, k):
    """计算 novel k-mer 比例（生成文本中有多少是原文没有的）"""
    if len(generated_text) < k:
        return 0
    gen_kmers = set(generated_text[i:i+k] for i in range(len(generated_text) - k + 1))
    novel = len(gen_kmers - original_kmers)
    return novel / len(gen_kmers) if gen_kmers else 0


class DeBruijnGraph:
    def __init__(self, k):
        self.k = k
        self.graph = defaultdict(list)
        self.nodes = set()
        self.edges_count = 0

    def build(self, text):
        self.graph.clear()
        self.nodes.clear()
        self.edges_count = 0
        for i in range(len(text) - self.k + 1):
            kmer = text[i:i + self.k]
            prefix = kmer[:-1]
            suffix = kmer[1:]
            self.graph[prefix].append(suffix)
            self.nodes.add(prefix)
            self.nodes.add(suffix)
            self.edges_count += 1

    def generate(self, max_length=4334, max_attempts=10):
        if not self.graph:
            return ""
        for _ in range(max_attempts):
            start = random.choice(list(self.nodes))
            result = start
            current = start
            failures = 0
            max_failures = 50
            while len(result) < max_length:
                if current not in self.graph or not self.graph[current]:
                    if len(result) > 10 and self.nodes:
                        current = random.choice(list(self.nodes))
                        failures += 1
                        if failures > max_failures:
                            break
                        continue
                    else:
                        break
                next_node = random.choice(self.graph[current])
                result += next_node[-1]
                current = next_node
            if len(result) >= max_length * 0.8:
                return result[:max_length]
        return result[:max_length]

    def get_statistics(self):
        in_degree = defaultdict(int)
        out_degree = defaultdict(int)
        for node in self.graph:
            out_degree[node] = len(self.graph[node])
            for successor in self.graph[node]:
                in_degree[successor] += 1
        for node in self.nodes:
            if node not in out_degree:
                out_degree[node] = 0
            if node not in in_degree:
                in_degree[node] = 0
        balanced = sum(1 for n in self.nodes if in_degree[n] == out_degree[n])
        return {
            'nodes': len(self.nodes),
            'edges': self.edges_count,
            'balanced_nodes': balanced,
            'avg_out_degree': np.mean(list(out_degree.values())) if out_degree else 0,
        }


class EulerianDeBruijnGraph:
    def __init__(self, k):
        self.k = k
        self.graph = defaultdict(list)
        self.nodes = set()
        self.in_degree = defaultdict(int)
        self.out_degree = defaultdict(int)
        self.all_edges = []

    def build(self, text):
        self.graph.clear()
        self.nodes.clear()
        self.in_degree.clear()
        self.out_degree.clear()
        self.all_edges = []
        for i in range(len(text) - self.k + 1):
            kmer = text[i:i + self.k]
            prefix = kmer[:-1]
            suffix = kmer[1:]
            self.graph[prefix].append(suffix)
            self.nodes.add(prefix)
            self.nodes.add(suffix)
            self.out_degree[prefix] += 1
            self.in_degree[suffix] += 1
            self.all_edges.append((prefix, suffix))

    def find_eulerian_path(self):
        if not self.nodes:
            return []
        in_deg = dict(self.in_degree)
        out_deg = dict(self.out_degree)
        graph_copy = defaultdict(list, {k: list(v) for k, v in self.graph.items()})
        start_nodes = [n for n in self.nodes if out_deg.get(n, 0) > in_deg.get(n, 0)]
        if not start_nodes:
            start = list(self.nodes)[0]
        else:
            start = start_nodes[0]
        stack = [start]
        path = []
        while stack:
            node = stack[-1]
            if graph_copy[node]:
                next_node = graph_copy[node].pop()
                stack.append(next_node)
            else:
                path.append(stack.pop())
        path.reverse()
        if len(path) - 1 != len(self.all_edges):
            return []
        return path

    def generate(self, max_length=4334):
        path = self.find_eulerian_path()
        if not path:
            return ""
        result = path[0]
        for node in path[1:]:
            result += node[-1]
        if len(result) >= max_length:
            return result[:max_length]
        remaining = max_length - len(result)
        result += path[-1][-1] * remaining
        return result[:max_length]

    def get_eulerian_metrics(self):
        in_deg = dict(self.in_degree)
        out_deg = dict(self.out_degree)
        eulerian_nodes = sum(1 for n in self.nodes if in_deg.get(n, 0) == out_deg.get(n, 0))
        start_nodes = sum(1 for n in self.nodes if out_deg.get(n, 0) > in_deg.get(n, 0))
        end_nodes = sum(1 for n in self.nodes if in_deg.get(n, 0) > out_deg.get(n, 0))
        return {
            'eulerian_ratio': eulerian_nodes / len(self.nodes) if self.nodes else 0,
            'start_nodes': start_nodes,
            'end_nodes': end_nodes,
        }


def run_eulerian_experiment(text, ks, num_samples, gen_length):
    print("\n" + "=" * 60)
    print("A1: 欧拉路径验证实验")
    print("=" * 60)

    os.makedirs(A1_DIR, exist_ok=True)

    original_kmers = {}
    for k in ks:
        original_kmers[k] = set(text[i:i+k] for i in range(len(text) - k + 1))

    results = {'eulerian': {}, 'random_walk': {}, 'original_kmers': original_kmers}

    for k in ks:
        print(f"\nk = {k}")

        euler_dbg = EulerianDeBruijnGraph(k)
        euler_dbg.build(text)

        euler_path = euler_dbg.find_eulerian_path()
        euler_valid = len(euler_path) > 0
        euler_metrics = euler_dbg.get_eulerian_metrics()

        print(f"  图: {len(euler_dbg.nodes)} 节点, {len(euler_dbg.all_edges)} 边")
        print(f"  欧拉比例: {euler_metrics['eulerian_ratio']:.2%}, 起始点: {euler_metrics['start_nodes']}, 终点: {euler_metrics['end_nodes']}")

        euler_samples = []
        for _ in range(num_samples):
            sample = euler_dbg.generate(gen_length)
            euler_samples.append(sample)

        rw_samples = []
        for _ in range(num_samples):
            dbg = DeBruijnGraph(k)
            dbg.build(text)
            sample = dbg.generate(gen_length)
            rw_samples.append(sample)

        def calc_metrics(samples, k):
            coverages = []
            novels = []
            for s in samples:
                coverages.append(kmer_coverage(s, original_kmers[k], k))
                novels.append(novel_ratio(s, original_kmers[k], k))
            return {
                'samples': samples,
                'valid': euler_valid,
                'path_length': len(euler_path) if euler_valid else 0,
                'lengths': [len(s) for s in samples],
                'avg_length': np.mean([len(s) for s in samples]),
                'entropies': [entropy(s) for s in samples],
                'avg_entropy': np.mean([entropy(s) for s in samples]),
                'unique_kmers': [unique_kmers(s, k) for s in samples],
                'avg_unique_kmers': np.mean([unique_kmers(s, k) for s in samples]),
                'diversity': [substring_diversity(s, k) for s in samples],
                'avg_diversity': np.mean([substring_diversity(s, k) for s in samples]),
                'repetition_rate': [repetition_rate(s, k) for s in samples],
                'avg_repetition_rate': np.mean([repetition_rate(s, k) for s in samples]),
                'coverages': coverages,
                'avg_coverage': np.mean(coverages),
                'novel_ratios': novels,
                'avg_novel_ratio': np.mean(novels),
            }

        results['eulerian'][k] = calc_metrics(euler_samples, k)
        results['random_walk'][k] = calc_metrics(rw_samples, k)

        print(f"  欧拉: coverage={results['eulerian'][k]['avg_coverage']:.2%}, novel={results['eulerian'][k]['avg_novel_ratio']:.2%}")
        print(f"  随机: coverage={results['random_walk'][k]['avg_coverage']:.2%}, novel={results['random_walk'][k]['avg_novel_ratio']:.2%}")

    return results


def run_graph_analysis(text, ks):
    print("\n" + "=" * 60)
    print("A2: 图论分析")
    print("=" * 60)

    os.makedirs(A2_DIR, exist_ok=True)

    results = {}

    for k in ks:
        print(f"\nk = {k}")

        dbg = DeBruijnGraph(k)
        dbg.build(text)
        stats = dbg.get_statistics()

        euler_dgb = EulerianDeBruijnGraph(k)
        euler_dgb.build(text)
        euler_metrics = euler_dgb.get_eulerian_metrics()

        original_kmers = set(text[i:i+k] for i in range(len(text) - k + 1))

        results[k] = {
            'nodes': stats['nodes'],
            'edges': stats['edges'],
            'balanced_nodes': stats['balanced_nodes'],
            'avg_out_degree': stats['avg_out_degree'],
            'eulerian_ratio': euler_metrics['eulerian_ratio'],
            'start_nodes': euler_metrics['start_nodes'],
            'end_nodes': euler_metrics['end_nodes'],
            'original_kmer_count': len(original_kmers),
            'connectivity': stats['edges'] / stats['nodes'] if stats['nodes'] else 0,
        }

        print(f"  节点: {stats['nodes']}, 边: {stats['edges']}, 连通度: {results[k]['connectivity']:.2f}")
        print(f"  欧拉比例: {euler_metrics['eulerian_ratio']:.2%}, 原始k-mer数: {len(original_kmers)}")

    return results


def plot_eulerian_results(results, original_text):
    ks = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    x = np.arange(len(ks))
    width = 0.35

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('01_欧拉路径 vs 随机游走 对比', fontsize=16, fontweight='bold')

    ax1 = axes[0, 0]
    euler_cov = [results['eulerian'][k]['avg_coverage'] * 100 for k in ks]
    rw_cov = [results['random_walk'][k]['avg_coverage'] * 100 for k in ks]
    ax1.bar(x - width/2, euler_cov, width, label='欧拉路径', color=COLOR_EULER, alpha=0.8)
    ax1.bar(x + width/2, rw_cov, width, label='随机游走', color=COLOR_DBG, alpha=0.8)
    ax1.set_xlabel('k 值')
    ax1.set_ylabel('覆盖率 (%)')
    ax1.set_title('k-mer 覆盖率')
    ax1.set_xticks(x)
    ax1.set_xticklabels([f'k={k}' for k in ks])
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)

    ax2 = axes[0, 1]
    euler_nov = [results['eulerian'][k]['avg_novel_ratio'] * 100 for k in ks]
    rw_nov = [results['random_walk'][k]['avg_novel_ratio'] * 100 for k in ks]
    ax2.bar(x - width/2, euler_nov, width, label='欧拉路径', color=COLOR_EULER, alpha=0.8)
    ax2.bar(x + width/2, rw_nov, width, label='随机游走', color=COLOR_DBG, alpha=0.8)
    ax2.set_xlabel('k 值')
    ax2.set_ylabel('Novel Ratio (%)')
    ax2.set_title('Novel k-mer 比例')
    ax2.set_xticks(x)
    ax2.set_xticklabels([f'k={k}' for k in ks])
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)

    ax3 = axes[1, 0]
    euler_ent = [results['eulerian'][k]['avg_entropy'] for k in ks]
    rw_ent = [results['random_walk'][k]['avg_entropy'] for k in ks]
    orig_ent = entropy(original_text)
    ax3.bar(x - width/2, euler_ent, width, label='欧拉路径', color=COLOR_EULER, alpha=0.8)
    ax3.bar(x + width/2, rw_ent, width, label='随机游走', color=COLOR_DBG, alpha=0.8)
    ax3.axhline(y=orig_ent, color=COLOR_ORIG, linestyle='--', linewidth=2, label='原文')
    ax3.set_xlabel('k 值')
    ax3.set_ylabel('Entropy')
    ax3.set_title('字符熵')
    ax3.set_xticks(x)
    ax3.set_xticklabels([f'k={k}' for k in ks])
    ax3.legend()
    ax3.grid(axis='y', alpha=0.3)

    ax4 = axes[1, 1]
    euler_div = [results['eulerian'][k]['avg_diversity'] for k in ks]
    rw_div = [results['random_walk'][k]['avg_diversity'] for k in ks]
    ax4.bar(x - width/2, euler_div, width, label='欧拉路径', color=COLOR_EULER, alpha=0.8)
    ax4.bar(x + width/2, rw_div, width, label='随机游走', color=COLOR_DBG, alpha=0.8)
    ax4.set_xlabel('k 值')
    ax4.set_ylabel('多样性')
    ax4.set_title('k-mer 多样性')
    ax4.set_xticks(x)
    ax4.set_xticklabels([f'k={k}' for k in ks])
    ax4.legend()
    ax4.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(A1_DIR, '01_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"已保存: 01_comparison.png")


def plot_coverage_vs_k(results, original_text):
    ks = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('02_Coverage vs k & Novel Ratio vs k', fontsize=16, fontweight='bold')

    ax1 = axes[0]
    euler_cov = [results['eulerian'][k]['avg_coverage'] * 100 for k in ks]
    rw_cov = [results['random_walk'][k]['avg_coverage'] * 100 for k in ks]
    ax1.plot(ks, euler_cov, 'o-', color=COLOR_EULER, linewidth=2, markersize=10, label='欧拉路径')
    ax1.plot(ks, rw_cov, 's-', color=COLOR_DBG, linewidth=2, markersize=10, label='随机游走')
    ax1.fill_between(ks, euler_cov, alpha=0.2, color=COLOR_EULER)
    ax1.fill_between(ks, rw_cov, alpha=0.2, color=COLOR_DBG)
    ax1.set_xlabel('k 值')
    ax1.set_ylabel('Coverage (%)')
    ax1.set_title('k-mer Coverage vs k')
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2 = axes[1]
    euler_nov = [results['eulerian'][k]['avg_novel_ratio'] * 100 for k in ks]
    rw_nov = [results['random_walk'][k]['avg_novel_ratio'] * 100 for k in ks]
    ax2.plot(ks, euler_nov, 'o-', color=COLOR_EULER, linewidth=2, markersize=10, label='欧拉路径')
    ax2.plot(ks, rw_nov, 's-', color=COLOR_DBG, linewidth=2, markersize=10, label='随机游走')
    ax2.fill_between(ks, euler_nov, alpha=0.2, color=COLOR_EULER)
    ax2.fill_between(ks, rw_nov, alpha=0.2, color=COLOR_DBG)
    ax2.set_xlabel('k 值')
    ax2.set_ylabel('Novel Ratio (%)')
    ax2.set_title('Novel k-mer Ratio vs k')
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(A1_DIR, '02_coverage_trend.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"已保存: 02_coverage_trend.png")


def plot_graph_analysis(results, text):
    ks = list(results.keys())

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('03_图论分析', fontsize=16, fontweight='bold')

    x = np.arange(len(ks))
    width = 0.35

    ax1 = axes[0, 0]
    nodes = [results[k]['nodes'] for k in ks]
    edges = [results[k]['edges'] for k in ks]
    ax1.bar(x - width/2, nodes, width, label='节点数', color='steelblue', alpha=0.8)
    ax1.bar(x + width/2, edges, width, label='边数', color='coral', alpha=0.8)
    ax1.set_xlabel('k 值')
    ax1.set_ylabel('数量')
    ax1.set_title('节点与边数量')
    ax1.set_xticks(x)
    ax1.set_xticklabels([f'k={k}' for k in ks])
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)

    ax2 = axes[0, 1]
    euler_ratios = [results[k]['eulerian_ratio'] * 100 for k in ks]
    ax2.bar(x, euler_ratios, color=COLOR_EULER, alpha=0.8)
    ax2.set_xlabel('k 值')
    ax2.set_ylabel('欧拉节点比例 (%)')
    ax2.set_title('欧拉节点比例 vs k')
    ax2.set_xticks(x)
    ax2.set_xticklabels([f'k={k}' for k in ks])
    ax2.grid(axis='y', alpha=0.3)

    ax3 = axes[1, 0]
    connectivity = [results[k]['connectivity'] for k in ks]
    ax3.bar(x, connectivity, color='purple', alpha=0.8)
    ax3.set_xlabel('k 值')
    ax3.set_ylabel('连通度 (边/节点)')
    ax3.set_title('图连通度 vs k')
    ax3.set_xticks(x)
    ax3.set_xticklabels([f'k={k}' for k in ks])
    ax3.grid(axis='y', alpha=0.3)

    ax4 = axes[1, 1]
    kmer_counts = [results[k]['original_kmer_count'] for k in ks]
    ax4.bar(x, kmer_counts, color='teal', alpha=0.8)
    ax4.set_xlabel('k 值')
    ax4.set_ylabel('k-mer 数量')
    ax4.set_title('原文 k-mer 数量 vs k')
    ax4.set_xticks(x)
    ax4.set_xticklabels([f'k={k}' for k in ks])
    ax4.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(A2_DIR, '03_graph_analysis.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"已保存: 03_graph_analysis.png")


def export_eulerian_csv(results, output_dir):
    import csv
    ks = list(results['eulerian'].keys())

    csv_file = os.path.join(output_dir, '01_eulerian_results.csv')
    with open(csv_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['k', 'method', 'valid', 'path_length', 'avg_length', 'avg_entropy',
                        'avg_unique_kmers', 'avg_diversity', 'avg_coverage', 'avg_novel_ratio'])

        for k in ks:
            for method, method_name in [('eulerian', 'Eulerian'), ('random_walk', 'RandomWalk')]:
                vals = results[method][k]
                writer.writerow([
                    k, method_name,
                    vals.get('valid', True),
                    vals.get('path_length', 0),
                    f'{vals["avg_length"]:.2f}',
                    f'{vals["avg_entropy"]:.4f}',
                    f'{vals["avg_unique_kmers"]:.2f}',
                    f'{vals["avg_diversity"]:.4f}',
                    f'{vals["avg_coverage"]:.4f}',
                    f'{vals["avg_novel_ratio"]:.4f}'
                ])
    print(f"已保存: 01_eulerian_results.csv")


def export_graph_csv(results, output_dir):
    import csv
    ks = list(results.keys())

    csv_file = os.path.join(output_dir, '02_graph_analysis.csv')
    with open(csv_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['k', 'nodes', 'edges', 'balanced_nodes', 'avg_out_degree',
                        'eulerian_ratio', 'start_nodes', 'end_nodes', 'original_kmer_count', 'connectivity'])

        for k in ks:
            vals = results[k]
            writer.writerow([
                k,
                vals['nodes'],
                vals['edges'],
                vals['balanced_nodes'],
                f'{vals["avg_out_degree"]:.4f}',
                f'{vals["eulerian_ratio"]:.4f}',
                vals['start_nodes'],
                vals['end_nodes'],
                vals['original_kmer_count'],
                f'{vals["connectivity"]:.4f}'
            ])
    print(f"已保存: 02_graph_analysis.csv")


if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)

    corpus_path = os.path.join(DATA_DIR, 'corpus.txt')

    print("=" * 60)
    print("De Bruijn 扩展实验")
    print("A1: 欧拉路径验证 | A2: 图论分析")
    print("=" * 60)

    text = load_corpus(corpus_path)
    print(f"\n原始文本长度: {len(text)}")
    print(f"原始文本 entropy: {entropy(text):.4f}")

    ks = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    num_samples = 50
    gen_length = 4334

    eulerian_results = run_eulerian_experiment(text, ks, num_samples, gen_length)

    print("\n生成 A1 可视化...")
    plot_eulerian_results(eulerian_results, text)
    plot_coverage_vs_k(eulerian_results, text)
    export_eulerian_csv(eulerian_results, A1_DIR)

    graph_results = run_graph_analysis(text, ks)

    print("\n生成 A2 可视化...")
    plot_graph_analysis(graph_results, text)
    export_graph_csv(graph_results, A2_DIR)

    print("\n" + "=" * 60)
    print("扩展实验完成!")
    print(f"A1 输出: {A1_DIR}")
    print(f"A2 输出: {A2_DIR}")
    print("=" * 60)
