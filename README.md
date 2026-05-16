# Experiment Design

## Mathematical Model

To facilitate a formal description, we first define several basic symbols. Let the alphabet $\Sigma$ be the set of all possible characters. Clearly $\Sigma$ is a finite set. A text sequence of length $L$ is denoted as $s = s_1 s_2 \dots s_L$, where each $s_i \in \Sigma$. For any $i \le j$, let the substring $s_i^j = s_i s_{i+1} \dots s_j$. In particular, a substring of length $k$ is called a `k-mer`. For a given text $s$, the set of all possible `k-mers` is $\mathcal{K}_k(s) = \{ s_i^{i+k-1} \mid 1 \le i \le L-k+1 \}$. In this paper, all modeling is performed at the character level, meaning that the model predicts the next character rather than the next word.

The goal of language modeling is to learn the probability distribution of sequences so as to generate new sequences that are similar in distribution to the training corpus. In the classic `N-gram` model, we use a fixed-order Markov assumption: the probability of a character depends only on the preceding $n-1$ characters. This assumption decomposes the joint probability of a sequence into a product of conditional probabilities:

$$
P(s) = \prod_{i=n}^{L} P(s_i \mid s_{i-n+1}^{i-1})
$$

where the first $n-1$ characters require special handling (usually using special start markers). During training, these conditional probabilities are estimated by counting the frequencies of all `N-grams` of length $n$ in the training corpus.

`De Bruijn Graph` encodes the language sequence as a directed graph. For a given parameter $k$ (usually consistent with the order of the `N-gram`), we define the graph $G_k = (V_k, E_k)$, where the node set $V_k$ contains all substrings of length $k-1$ (i.e., `(k-1)-mer`), and the edge set $E_k$ contains all substrings of length $k$, with each edge uniquely determined by its prefix node and suffix node. More precisely, for each `k-mer` $m = s_i^{i+k-1}$, let $u = m[1:k-1]$ be the prefix and $v = m[2:k]$ be the suffix; then there is a directed edge $u \to v$ in $G_k$. If the same `k-mer` appears multiple times in the text, the corresponding edge will also appear multiple times (we retain multiple edges to preserve frequency information). Thus, the original text $s$ corresponds to a path $u_1, u_2, \dots, u_{L-k+2}$ in $G_k$, where $u_j = s_j^{j+k-2}$, and adjacent nodes are connected by the edge corresponding to the `k-mer` $s_j^{j+k-1}$.

This construction transforms the local continuity of the sequence into adjacency relations in the graph, thereby converting the text generation problem into a problem of walking on the graph. The following sections detail two walking strategies: random walk and Eulerian path.

## N-gram Formalization

Given an order $n$, we build a dictionary where the keys are contexts of length $n-1$ and the values are all possible next characters following that context along with their frequencies. Specifically, for the training text $s$, we iterate over all positions $i$ from $n$ to $L$, let the context $c = s_{i-n+1}^{i-1}$, the next character $ch = s_i$, and increment the count of $(c, ch)$ by one. After training, for any context $c$, we obtain the conditional probability distribution of the next character:

$$
P(ch \mid c) = \frac{\text{count}(c, ch)}{\sum_{ch'} \text{count}(c, ch')}
$$

When generating text, we first randomly select an initial context $c$ (uniformly from all contexts that have appeared), then sequentially sample the next character: randomly draw a character $ch$ according to the conditional probability distribution of the current context $c$, append $ch$ to the end of the generated sequence, and update the context to the last $n-2$ characters of $c$ plus $ch$ (i.e., a sliding window). Repeat this process until either the preset maximum length is reached, or the current context never appears in the training data (in which case the model cannot continue; common handling includes randomly selecting a new context or terminating early). In our implementation, if the current context is not in the model, we randomly select a new context to continue, aiming to reach the target length as much as possible.

It should be noted that character-level `N-gram` models suffer from severe data sparsity, especially when $n$ is large. However, for the moderately sized corpora used in this paper, the occurrence counts of most contexts are still sufficient to provide meaningful estimates.

## Graph Generation

### Graph Construction

For a given parameter $k$, we construct the `De Bruijn Graph` $G_k$ as described above. The specific steps are: iterate over all starting positions $i$ from 1 to $L-k+1$ in the text $s$, extract the `k-mer` $m = s_i^{i+k-1}$, compute its prefix $u = m[1:k-1]$ and suffix $v = m[2:k]$. Add a directed edge from $u$ to $v$ in the graph, and record the nodes $u$ and $v$. Since the same `k-mer` may appear multiple times, we retain multiple edges without deduplication. This means the graph may contain parallel edges, which is necessary for the existence of an Eulerian path later—because each edge corresponds to a specific occurrence in the original text.

After construction, we obtain the node set $V_k$ (all substrings of length $k-1$) and the edge set $E_k$ (all `k-mers`). The size of the graph (number of nodes and edges) reflects the complexity of the text. When $k$ is small, the number of nodes is larger (because short substrings are more diverse); as $k$ increases, the number of nodes gradually approaches an upper bound roughly equal to the text length minus $k$ plus $1$.

### Random Walk Generation

Random walk is the most intuitive generation method. We start by randomly selecting a node from the node set as the starting node $u_1$, and then repeat the following steps until the generated sequence reaches the target length or cannot continue:

1. If the current node $u$ has no outgoing edges in the graph (i.e., $\text{out-degree}(u)=0$), the walk fails. In this case, we allow re-selecting a random node as the new current node and continue (similar to a "reset"). This strategy avoids premature termination due to local dead ends.
2. Otherwise, uniformly and randomly select one edge from the outgoing edges of $u$, and let it point to node $v$. Append the last character of $v$ (i.e., the $(k-1)$-th character of $v$) to the end of the generated text. Then update the current node to $v$.

The initial node $u_1$ itself is a string of length $k-1$, which serves as the prefix of the generated text. After each edge traversal, one character is added. Therefore, if the walk traverses $t$ edges, the generated text length is $(k-1) + t$. The advantage of random walk is its simplicity and ability to produce diverse text; the disadvantage is that it may not cover all edges, and the generated sequence may deviate from the statistical properties of the original text. To enhance robustness, we set a maximum number of retries; if the number of consecutive failures exceeds the threshold, we terminate early and return the generated portion.

### Eulerian Path Generation

An Eulerian path is a path in the graph that traverses each edge exactly once. If the graph satisfies the conditions for the existence of an Eulerian path (at most two nodes have a difference of $1$ between out-degree and in-degree, and all other nodes have equal out-degree and in-degree), we can find an Eulerian path in linear time. In the extended experiments of this paper, we implemented an Eulerian path finder based on the `Hierholzer` algorithm.

The specific algorithm is as follows:

1. First, check the out-degree and in-degree distribution of the graph to determine a suitable starting node. If there exists a node $u$ such that $\text{out-degree}(u) = \text{in-degree}(u) + 1$, then $u$ must be the start of the path; otherwise, if all nodes have equal out-degree and in-degree, we can start from any node (in which case the path is an Eulerian circuit, but we can truncate the generated text).
2. Use a stack structure for depth-first traversal: starting from the start node, each time select an unvisited edge, push the node it points to onto the stack, and delete the edge. When the current node has no unvisited outgoing edges, pop the node and record it in the path.
3. The resulting node sequence is the reverse of the Eulerian path; after reversing it, we obtain the correct node order $u_1, u_2, \dots, u_{|E|+1}$.
4. Convert the node sequence to text: take $u_1$ as the text prefix, then sequentially append the last character of $u_2, u_3, \dots$. The generated text will contain every `k-mer` from the original text exactly once (if some `k-mers` appear multiple times in the original text, the graph contains multiple edges, and the Eulerian path will traverse each edge separately, thus preserving these repetitions in the generated text).

It should be noted that the existence of an Eulerian path requires the graph to be weakly connected (except for isolated nodes) and to satisfy the degree conditions. For real language texts, we observe that as $k$ increases, the degree distribution of the graph becomes more balanced, and eventually almost perfectly satisfies the Eulerian condition (see experimental analysis later). Therefore, for sufficiently large $k$, Eulerian path generation is feasible and produces a sequence of length $L$ (or slightly shorter) whose multiset of `k-mers` is identical to that of the original text. This generation method provides a structurally faithful "perfect reconstruction".
