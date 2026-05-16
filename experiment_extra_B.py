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

B1_DIR = os.path.join(RESULTS_DIR, 'B1_pwm')

COLOR_ORIG = '#66fFA8'
COLOR_DBG = '#FF646D'
COLOR_NGRAM = '#6488FF'
COLOR_PWM = '#FF9F1C'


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
    total = len(text) - k + 1
    if total <= 0:
        return 0
    unique = unique_kmers(text, k)
    return unique / total


class PWM:
    def __init__(self, length):
        self.length = length
        self.counts = [defaultdict(int) for _ in range(length)]
        self.total_counts = [0] * length

    def add_sequence(self, seq):
        if len(seq) != self.length:
            return
        for i, char in enumerate(seq):
            self.counts[i][char] += 1
            self.total_counts[i] += 1

    def get_probability(self):
        prob = []
        for i in range(self.length):
            row = {}
            total = self.total_counts[i]
            if total > 0:
                for char, count in self.counts[i].items():
                    row[char] = count / total
            prob.append(row)
        return prob

    def score_sequence(self, seq, pseudo_count=1e-10):
        if len(seq) != self.length:
            return -float('inf')
        score = 0
        for i, char in enumerate(seq):
            prob = self.counts[i].get(char, 0) + pseudo_count
            total = self.total_counts[i] + pseudo_count * len(self.counts[i])
            score += math.log2(prob / total)
        return score

    def score_sequence_multinomial(self, seq, pseudo_count=1e-10):
        if len(seq) != self.length:
            return -float('inf')
        score = 0
        for i, char in enumerate(seq):
            prob = self.counts[i].get(char, 0) + pseudo_count
            total = self.total_counts[i] + pseudo_count * len(self.counts[i])
            score += math.log2(prob / total)
        return score

    def generate(self, max_length):
        result = []
        unique_chars = set()
        for row in self.counts:
            unique_chars.update(row.keys())
        unique_chars = sorted(unique_chars)

        if not unique_chars:
            return ""

        for _ in range(max_length):
            pos = len(result) % self.length
            chars = []
            probs = []
            for char in unique_chars:
                chars.append(char)
                probs.append(self.counts[pos].get(char, 0) + 0.01)
            total = sum(probs)
            probs = [p / total for p in probs]

            char = random.choices(chars, weights=probs, k=1)[0]
            result.append(char)

        return ''.join(result)

    def generate_most_likely(self, max_length):
        unique_chars = set()
        for row in self.counts:
            unique_chars.update(row.keys())
        unique_chars = sorted(unique_chars)

        if not unique_chars:
            return ""

        result = []
        for _ in range(max_length):
            pos = len(result) % self.length
            best_char = unique_chars[0]
            best_count = 0
            for char in unique_chars:
                if self.counts[pos][char] > best_count:
                    best_count = self.counts[pos][char]
                    best_char = char
            result.append(best_char)

        return ''.join(result)


def build_pwm(text, window_length, step=1):
    pwm = PWM(window_length)
    for i in range(0, len(text) - window_length + 1, step):
        pwm.add_sequence(text[i:i + window_length])
    return pwm


def find_high_score_segments(text, pwm, top_n=10):
    scores = []
    for i in range(len(text) - pwm.length + 1):
        seq = text[i:i + pwm.length]
        score = pwm.score_sequence(seq)
        scores.append((i, seq, score))

    scores.sort(key=lambda x: x[2], reverse=True)
    return scores[:top_n]


def run_pwm_experiment(text, window_lengths, num_samples=50, gen_length=1000):
    results = {}

    for L in window_lengths:
        print(f"\n窗口长度 L = {L}")
        pwm = build_pwm(text, L, step=1)

        unique_chars = len(set(text))
        print(f"  字符种类: {unique_chars}")
        print(f"  样本窗口数: {len(text) - L + 1}")

        high_score_segs = find_high_score_segments(text, pwm, top_n=5)
        print(f"  最高分片段:")
        for idx, seg, score in high_score_segs:
            print(f"    [{idx:4d}] {seg[:30]:<30} score={score:.2f}")

        pwm_generated = []
        for _ in range(num_samples):
            gen = pwm.generate(gen_length)
            pwm_generated.append(gen)

        pwm_ml_generated = []
        for _ in range(num_samples):
            gen = pwm.generate_most_likely(gen_length)
            pwm_ml_generated.append(gen)

        pwm_entropies = [entropy(g) for g in pwm_generated]
        pwm_ml_entropies = [entropy(g) for g in pwm_ml_generated]

        pwm_diversities = [substring_diversity(g, L) for g in pwm_generated]
        pwm_ml_diversities = [substring_diversity(g, L) for g in pwm_ml_generated]

        pwm_unique = [unique_kmers(g, L) for g in pwm_generated]
        pwm_ml_unique = [unique_kmers(g, L) for g in pwm_ml_generated]

        results[L] = {
            'pwm': pwm,
            'high_score_segments': high_score_segs,
            'generated': pwm_generated,
            'generated_ml': pwm_ml_generated,
            'entropies': pwm_entropies,
            'entropies_ml': pwm_ml_entropies,
            'diversities': pwm_diversities,
            'diversities_ml': pwm_ml_diversities,
            'unique_kmers': pwm_unique,
            'unique_kmers_ml': pwm_ml_unique,
        }

    return results


def plot_pwm_comparison(results, original_text, window_lengths):
    os.makedirs(B1_DIR, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('PWM 文本生成 vs 原文本 vs n-gram', fontsize=16, fontweight='bold')

    x = np.arange(len(window_lengths))
    width = 0.25

    orig_entropies = [entropy(original_text)] * len(window_lengths)
    pwm_entropy = [np.mean(results[L]['entropies']) for L in window_lengths]
    pwm_entropy_ml = [np.mean(results[L]['entropies_ml']) for L in window_lengths]

    ax1 = axes[0, 0]
    ax1.bar(x - width, orig_entropies, width, label='原文本', color=COLOR_ORIG, alpha=0.8)
    ax1.bar(x, pwm_entropy, width, label='PWM (采样)', color=COLOR_PWM, alpha=0.8)
    ax1.bar(x + width, pwm_entropy_ml, width, label='PWM (最可能)', color='#FF5E00', alpha=0.8)
    ax1.set_xlabel('窗口长度 L')
    ax1.set_ylabel('Entropy')
    ax1.set_title('香农熵对比')
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(L) for L in window_lengths])
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)

    pwm_diversity = [np.mean(results[L]['diversities']) for L in window_lengths]
    pwm_diversity_ml = [np.mean(results[L]['diversities_ml']) for L in window_lengths]
    orig_diversity = [substring_diversity(original_text, L) for L in window_lengths]

    ax2 = axes[0, 1]
    ax2.bar(x - width, orig_diversity, width, label='原文本', color=COLOR_ORIG, alpha=0.8)
    ax2.bar(x, pwm_diversity, width, label='PWM (采样)', color=COLOR_PWM, alpha=0.8)
    ax2.bar(x + width, pwm_diversity_ml, width, label='PWM (最可能)', color='#FF5E00', alpha=0.8)
    ax2.set_xlabel('窗口长度 L')
    ax2.set_ylabel('多样性')
    ax2.set_title('子串多样性对比')
    ax2.set_xticks(x)
    ax2.set_xticklabels([str(L) for L in window_lengths])
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)

    pwm_unique = [np.mean(results[L]['unique_kmers']) for L in window_lengths]
    pwm_unique_ml = [np.mean(results[L]['unique_kmers_ml']) for L in window_lengths]
    orig_unique = [unique_kmers(original_text, L) for L in window_lengths]

    ax3 = axes[1, 0]
    ax3.bar(x - width, orig_unique, width, label='原文本', color=COLOR_ORIG, alpha=0.8)
    ax3.bar(x, pwm_unique, width, label='PWM (采样)', color=COLOR_PWM, alpha=0.8)
    ax3.bar(x + width, pwm_unique_ml, width, label='PWM (最可能)', color='#FF5E00', alpha=0.8)
    ax3.set_xlabel('窗口长度 L')
    ax3.set_ylabel('Unique k-mer 数量')
    ax3.set_title('k-mer 多样性对比')
    ax3.set_xticks(x)
    ax3.set_xticklabels([str(L) for L in window_lengths])
    ax3.legend()
    ax3.grid(axis='y', alpha=0.3)

    avg_scores = []
    for L in window_lengths:
        segs = results[L]['high_score_segments']
        avg_score = np.mean([s[2] for s in segs])
        avg_scores.append(avg_score)

    ax4 = axes[1, 1]
    ax4.plot(window_lengths, avg_scores, 'o-', color=COLOR_PWM, linewidth=2, markersize=10)
    ax4.set_xlabel('窗口长度 L')
    ax4.set_ylabel('平均最高分')
    ax4.set_title('PWM 匹配分数 vs 窗口长度')
    ax4.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(B1_DIR, '01_pwm_comparison.png'), dpi=150, bbox_inches='tight')
    print(f"已保存: 01_pwm_comparison.png")
    plt.close()


def plot_pwm_by_window(results, original_text, window_lengths):
    os.makedirs(B1_DIR, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('PWM 生成质量随窗口长度变化', fontsize=16, fontweight='bold')

    Ls = window_lengths
    x = np.arange(len(Ls))

    entropies_sampled = [np.mean(results[L]['entropies']) for L in Ls]
    entropies_ml = [np.mean(results[L]['entropies_ml']) for L in Ls]
    entropies_std_sampled = [np.std(results[L]['entropies']) for L in Ls]
    entropies_std_ml = [np.std(results[L]['entropies_ml']) for L in Ls]

    ax1 = axes[0, 0]
    ax1.errorbar(x, entropies_sampled, yerr=entropies_std_sampled, fmt='o-',
                 color=COLOR_PWM, linewidth=2, markersize=8, label='PWM (采样)')
    ax1.errorbar(x, entropies_ml, yerr=entropies_std_ml, fmt='s-',
                 color='#FF5E00', linewidth=2, markersize=8, label='PWM (最可能)')
    ax1.axhline(y=entropy(original_text), color=COLOR_ORIG, linestyle='--',
                linewidth=2, label=f'原文本 ({entropy(original_text):.2f})')
    ax1.set_xlabel('窗口长度 L')
    ax1.set_ylabel('Entropy')
    ax1.set_title('Entropy 趋势')
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(L) for L in Ls])
    ax1.legend()
    ax1.grid(alpha=0.3)

    diversities_sampled = [np.mean(results[L]['diversities']) for L in Ls]
    diversities_ml = [np.mean(results[L]['diversities_ml']) for L in Ls]

    ax2 = axes[0, 1]
    ax2.plot(x, diversities_sampled, 'o-', color=COLOR_PWM, linewidth=2, markersize=8, label='PWM (采样)')
    ax2.plot(x, diversities_ml, 's-', color='#FF5E00', linewidth=2, markersize=8, label='PWM (最可能)')
    ax2.set_xlabel('窗口长度 L')
    ax2.set_ylabel('多样性')
    ax2.set_title('多样性趋势')
    ax2.set_xticks(x)
    ax2.set_xticklabels([str(L) for L in Ls])
    ax2.legend()
    ax2.grid(alpha=0.3)

    unique_sampled = [np.mean(results[L]['unique_kmers']) for L in Ls]
    unique_ml = [np.mean(results[L]['unique_kmers_ml']) for L in Ls]

    ax3 = axes[1, 0]
    ax3.plot(x, unique_sampled, 'o-', color=COLOR_PWM, linewidth=2, markersize=8, label='PWM (采样)')
    ax3.plot(x, unique_ml, 's-', color='#FF5E00', linewidth=2, markersize=8, label='PWM (最可能)')
    ax3.set_xlabel('窗口长度 L')
    ax3.set_ylabel('Unique k-mer 数量')
    ax3.set_title('k-mer 数量趋势')
    ax3.set_xticks(x)
    ax3.set_xticklabels([str(L) for L in Ls])
    ax3.legend()
    ax3.grid(alpha=0.3)

    avg_scores = []
    for L in Ls:
        segs = results[L]['high_score_segments']
        avg_score = np.mean([s[2] for s in segs])
        avg_scores.append(avg_score)

    ax4 = axes[1, 1]
    ax4.plot(x, avg_scores, 'o-', color=COLOR_PWM, linewidth=2, markersize=8)
    ax4.fill_between(x, avg_scores, alpha=0.2, color=COLOR_PWM)
    ax4.set_xlabel('窗口长度 L')
    ax4.set_ylabel('平均匹配分数')
    ax4.set_title('PWM 匹配分数趋势')
    ax4.set_xticks(x)
    ax4.set_xticklabels([str(L) for L in Ls])
    ax4.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(B1_DIR, '02_pwm_trend.png'), dpi=150, bbox_inches='tight')
    print(f"已保存: 02_pwm_trend.png")
    plt.close()


def plot_pwm_heatmap(results, window_lengths):
    os.makedirs(B1_DIR, exist_ok=True)

    L = window_lengths[0]
    pwm = results[L]['pwm']
    prob = pwm.get_probability()

    char_set = set()
    for row in prob:
        char_set.update(row.keys())
    chars = sorted(char_set)

    matrix = []
    for i in range(L):
        row = []
        for c in chars:
            row.append(prob[i].get(c, 0))
        matrix.append(row)

    matrix = np.array(matrix).T

    fig, ax = plt.subplots(figsize=(12, 6))
    im = ax.imshow(matrix, aspect='auto', cmap='YlOrRd')

    ax.set_yticks(range(len(chars)))
    ax.set_yticklabels(chars)
    ax.set_xlabel(f'位置 (L={L})')
    ax.set_ylabel('字符')
    ax.set_title(f'PWM 概率热图 (L={L})')

    plt.colorbar(im, ax=ax, label='概率')
    plt.tight_layout()
    plt.savefig(os.path.join(B1_DIR, '03_pwm_heatmap.png'), dpi=150, bbox_inches='tight')
    print(f"已保存: 03_pwm_heatmap.png")
    plt.close()


def export_pwm_csv(results, window_lengths):
    import csv

    csv_file = os.path.join(B1_DIR, '01_pwm_results.csv')
    with open(csv_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([
            'L', 'method', 'avg_entropy', 'std_entropy',
            'avg_diversity', 'avg_unique_kmers', 'avg_score'
        ])

        for L in window_lengths:
            for method, entropies, diversities, unique_kmers in [
                ('PWM_sampled', results[L]['entropies'], results[L]['diversities'], results[L]['unique_kmers']),
                ('PWM_most_likely', results[L]['entropies_ml'], results[L]['diversities_ml'], results[L]['unique_kmers_ml'])
            ]:
                avg_score = np.mean([s[2] for s in results[L]['high_score_segments']])
                writer.writerow([
                    L, method,
                    f'{np.mean(entropies):.4f}',
                    f'{np.std(entropies):.4f}',
                    f'{np.mean(diversities):.4f}',
                    f'{np.mean(unique_kmers):.1f}',
                    f'{avg_score:.2f}'
                ])

    print(f"已保存: {csv_file}")


def main():
    print("=" * 60)
    print("PWM (Position Weight Matrix) 实验")
    print("B1: 位置权重矩阵 - 软重复结构分析")
    print("=" * 60)

    corpus_path = os.path.join(DATA_DIR, 'corpus.txt')
    text = load_corpus(corpus_path)

    print(f"\n原始文本长度: {len(text)}")
    print(f"原始文本 entropy: {entropy(text):.4f}")
    print(f"字符种类: {len(set(text))}")

    window_lengths = [3, 5, 7, 9, 11]
    num_samples = 50
    gen_length = 1000

    results = run_pwm_experiment(text, window_lengths, num_samples, gen_length)

    print("\n生成可视化...")
    plot_pwm_comparison(results, text, window_lengths)
    plot_pwm_by_window(results, text, window_lengths)
    plot_pwm_heatmap(results, window_lengths)

    print("\n导出 CSV...")
    export_pwm_csv(results, window_lengths)

    print("\n" + "=" * 60)
    print("PWM 实验完成!")
    print(f"输出目录: {B1_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
