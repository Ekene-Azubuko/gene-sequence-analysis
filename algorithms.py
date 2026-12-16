"""Recovered original algorithms; indentation repaired. Subset cache is NOT globally optimal."""
import numpy as np
import random,time,statistics
from collections import deque
from itertools import combinations
set_strings = [('a', 'TGGGTCCGAAAGACCTGCTTTCCGGAGCGTATAGTGTTTATGGTATCCCCGGATACGCCTGGCTACTGACACCTGAAGTATAGCAGTGAGTAATTTAATTAAACAGCGGGGTCGTTGAGCGCAATTAGTCACCATACTCGAATCTAACCAAATTAACTGGGTTTAGAGACATAAGGTGGCAAAGGATGAAACATTTGTACGAGTCCAAGCTCTAGTTAATGACGTCGTTGTAACAAATGATCCCAACCGTCATCTTGAACTCCAGGCATTGAAGCAAAGGAGGTGTTCCTCGGGCCACTTTACGACACTGCCCTTCGAGACGAGCGGAACACCGTCGCCTTTCGAGGTGAATTATAACTGCTCGGACGCCGCGAGCGTTTGACCAAACGGCAGCTAGTAACCAGTCTGTAGCACAGAGCTGGTGTTTACGAGAATTAGTCCGGCGAATTAAAACGTAATGCCTGACCAGATGACAAGCGTGCCAAGAGTTTCAAAACGCAGACATCTCCCCCCATTCAGTGTCTCTGGTCTTGTCCGACCCCAGGGGCGGCA'), ('b', 'TGGTGCGAAACATACTCTTTTCGCGTGGCGTTATAGTTTATAGGGTATCCCCAGGAACGCTGGCTACCTACAATCTCCGAAGTATCAGAGTGAGTGAGATTTAATTAACAGGGGACTCGAGTGACGCGATTAGCACCCAACTGAATCTAACATGAATTAAACGTGGGTTTAGTGACTATAGGGCAAAAGGAATGCATACATTTCCGAGCAGCTCAATAAGAGCGTGCAATGATGAAATCCATCACGTCTCTTGACTCCGTAGTATTGAGCAACAGGTTGTTTCCTCAGGTCACACCTAGCATGCTTGAGCAGAAACGCGCCTATTCGGGGATTATAACCGTCGACTGCCATCACTGGGCAACAACGGACGCTAAGTACCTGAGCTGTAGGCACGAAGCTGCGTTGTTCGACAGATTTGTGCCGGGGATAACAGGGTAATATGCCTAGCCTGGCAGGTGACACGGCGATGCCAAAGAGTTCAAAGACCACCTCCCCTCCGCTTTCTTTCTGGAGTAGCTTTCCGCCACGGGGCGA'), ('c', 'TGGTGCGAAAGCATCTCTTTTCCGTGGCGTATAGTTTTATGGTATCCCCGGAACGCTGGCTACTACAATCTCCGAAGTATAGAGTGAGTAGATTTAATTAACAGAGGGCGTCGTTGACGCATTAGCACCAACTGAATCAACCGATAACTTAACGTGGGTTTCAGTGACTATAGGGCAAAGGATGAACATTTTCGAGCAGCTCTAATAATGAGCGTGACAATATGAATCCACACCGTCATCTTGAACTCCTAGATTGAGCAAGAGGTTGTTCCTCGGCCACTTAGACATGCTTGAGCACGAACACGCGCCTTTCGGGTGATTATAACGTCGACGCCACTCCTGGAACAACGGCAGCTAAGTACTGAGCGTGTAGCACGAGCTGGTGTTCGAAGATTTGTGCCGGGGATAAAGGGTAAATGCCTGCCCGCAGTGACACGGCGTGCCAAGAGTTCAAAGCACTCTCCCCCCATCGTTTCTGGGTGCTTTCCGCCCAGGGGCGA'), ('d', 'TGGTGCGAAACATACTCTTTTCGCGTGGAGTTATAGTTATAGGTATCGCCCAGGAACGTGGGCTAACCTACAATCTCCGAAGTATAAGAGTTGAGTGAGCATTTAATGTAAAGGGGATCTCGAGTGACGCGATTAGCACCCAACAGAACCTAACATGAATTAGACTGGGTTTAGTGTACTTATAGGGCCAAAAAGAATGATTACCATTTCCGAGCATGCCCAAGTAAGAGCGTGCAATGGTAGAAATCCATCACGTCTCTTGACTCCGGGAGTGATTGAGCAACGGTTGTTTCGCTCAGTGTCATCACCTAGGCATCTATGAGCAGCAAATGCGCCTATCGGGGGATGTATAACCGTCGACTGCCATCAGCTTGGGCAACAAACCGGACAGCTTAAGTACCTGAGCTGTAGAGCCGAAGCTGCGTTGTTTGACAAATTTGTGCCGGGGAGTACAGCAGTATATGGCCTCAGCTCTGGCCAGGTGACACCGGCGATGCCAAAGACGTTTCAAAGAACCACCTCCCTCCGCTTTTCATTTCGGAGGTACCTTTCCACGGTGGCG'), ('e', 'TGGTGCGAAAGCCTCTTTCCATGGGTATAGCTGGTTTATCGTATCCCGTGATACGCCTGGCTACCTACAATCCCGAAGTATGCCAGTGAGAGATTTAATTTAACTAGGACGGGGTCGTTGACGCAATTAGATACACGCATACTGAATCAACGAATAACTTAACTGGGTTTACAGTGACATAGAATGCAAAGGGATGAAGCATTTGGTCGGAGTCAGCTCTCATAATGGAGTCGTATGACAACATCGATCGCAACCGTCACTTGACTTCAGATTGAAAGCATAGGAGAGTTGCTCCTCGGGCCACTTAGAACACTGCTGAGACGACGACACGCGCCTTTCCGAGGTGATTTTAACGCTCGACGCCGACGTTGAGACCAACGGCAGCGTAGAACCAGGTCGATTTACACGGCTGTGTTAGAGAGATTATCGTCCGGCGAATACAAGGTAAAATGACCTAGACCCCAGATGACAACGCGTGCCAAGAGTTCAAACGCAGCATCTCCCCTCCATGCGTTCTCTGGGTGCTTTCCGACCCAGGGGACGCA'), ('f', 'TGGTGCGAAACATAATCTTTTCGCGGCGTTTAGTAGTTTATAGGGTATCCCCAGGAACGCTGGCTACCACTAACTCTCCGAAGTATCAAGAGTGAGTAGATTTAATTAACAGGGGATCGAGTGACCGCGATTAGCACCCAACCTGAATCTAACATGAATTAAAACGTTGGGTTTAGTAGACTTGATAGGGCAAAAGGACAGCTTACATTCCCGTGCAGCTCAATGAAGACGTGCAATGGTGAAATCCATCACGTCTCTTGACTCGCGAGATATTGAGCAACAGGTTGTTTACCCAGGTCACACCTAGCAGCTTGATGAGAAACGCGCACTATTCGCGGGATTTATTACCGTCGACTGCCATCAACTGGCAACAACCGGACGCTTACACCTGCAGACTGTAGGCACGAAGCTGGTTGTTACGACAGATTTGTGCCCGGGATAACAGCGTGTAATATGCCTAGCCTGGCAGGTGCGACGGCGATGCCAAGAGTTCAAAGACGCATCCTCCCCTCGCTTTCCTTATTCTGGAGAGTCTTTCCAGCCTATCGGGGCCGA'), ('g', 'TGGTGCGAAAGCCTCTTTCCGTGGCGTATAGTGTTTATGGTATCCCCGGATACGCCTGGCTACCTACATCTCCGAAGTATAGCAGTGAGTAGATTTAATTAACAGACGGGCGTCGTTGAGCGCAATTAGTCACCATACTGAATCAACGAATAACTTAACTGGGTTTCAGTGACATAAGGGCAAAGGATGAACATTTGTCGAGTCAGCTCTATAATGAGTCGTTGACAAATGATCCAACCGTCATCTTGAACTCCAGATTGAAGCAAGGAGGTTGTTCCTCGGGCCACTTAGACACTGCTTGAGACGACGAACACGCGCCTTTCGAGGTGATTATAACGCTCGGACGCCGACGTTTGGACCAACGGCAGCTAGTAACCAGTCGTGTAGCACGAGCTGGTGTTACGAGAGATTATGTCCGGCGGAATAAAAGGTAAATGCCTGACCCAGATGACAACGCGTGCCAAGAGTTCAAACGCAGCATCTCCCCCCATCGTTCTCTGGGTGCTTTCCGACCCAGGGGCGCA')]

def lcs_tables(x, y):
    """
    Build the dynamic‑programming tables for the Longest Common Subsequence (LCS) problem.

    Parameters
    ----------
    x : str
        First input string.
    y : str
        Second input string.

    Returns
    -------
    c : List[List[int]]
        A table where c[i][j] is the length of the LCS
        of x[:i] and y[:j].
    b : List[List[List[str]]]
        A back‑pointer table of the same size, where each cell is a list of
        directions indicating how to reconstruct all LCSs:
        - "NW" (diagonal) when characters match,
        - "N"  when we inherit from above,
        - "W"  when we inherit from the left.
    """
    (m, n) = (len(x), len(y))
    c = [[0] * (n + 1) for _ in range(m + 1)]
    b = [[[] for _ in range(n + 1)] for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if x[i - 1] == y[j - 1]:
                c[i][j] = c[i - 1][j - 1] + 1
                b[i][j] = ['NW']
            else:
                up = c[i - 1][j]
                left = c[i][j - 1]
                if up > left:
                    c[i][j] = up
                    b[i][j] = ['N']
                elif up < left:
                    c[i][j] = left
                    b[i][j] = ['W']
                else:
                    c[i][j] = up
                    b[i][j] = ['N', 'W']
    return (c, b)

def reconstruct_lcs(b, x, i, j):
    """
    Recursively reconstruct **all** LCS strings from the back‑pointer table.

    Parameters
    ----------
    b : List[List[List[str]]]
        The back‑pointer table returned by lcs_tables.
    x : str
        The first input string used to build the table.
    i : int
        Current row index in the table (initially len(x)).
    j : int
        Current column index in the table (initially len(y)).

    Returns
    -------
    Set[str]
        A set of all distinct LCS strings for x[:i] and y[:j].
    """
    if i == 0 or j == 0:
        return {''}
    results = set()
    for direction in b[i][j]:
        if direction == 'NW':
            for seq in reconstruct_lcs(b, x, i - 1, j - 1):
                results.add(seq + x[i - 1])
        elif direction == 'N':
            results |= reconstruct_lcs(b, x, i - 1, j)
        else:
            results |= reconstruct_lcs(b, x, i, j - 1)
    return results

def longest_common_subsequences(x, y, lengths_only=False):
    """
    Compute all longest common subsequences (LCS) of x and y.

    Parameters
    ----------
    x : str
        First input string.
    y : str
        Second input string.
    lengths_only : bool, optional
        If True, return only the length of the LCS (default False).

    Returns
    -------
    int
        If lengths_only is True, the length of the LCS.
    (list[str] | None, int)
        If lengths_only is False:
          - A list of all LCS strings in descending lex order, or None if length is 0.
          - The length of the LCS.
    """
    (c, b) = lcs_tables(x, y)
    (m, n) = (len(x), len(y))
    length = c[m][n]
    if lengths_only:
        return length
    if length == 0:
        return (None, 0)
    all_lcs = reconstruct_lcs(b, x, m, n)
    return (sorted(all_lcs, reverse=True), length)

def generate_len_lcs_matrix(set_strings):
    """
    Compute the pairwise LCS‑lengths for a collection of labeled strings.

    Parameters
    ----------
    set_strings : List[Tuple[str, str]]
        A list of (label, sequence) pairs. Only the sequence (index 1) is used.

    Returns
    -------
    np.ndarray
        An N×N integer matrix `M` where
            M[i, j] = length of the LCS between set_strings[i][1]
                      and set_strings[j][1].
  """
    N = len(set_strings)
    len_lcs_matrix = np.zeros((N, N), dtype=int)
    for i in range(N):
        for j in range(N):
            len_lcs_matrix[i, j] = longest_common_subsequences(set_strings[i][1], set_strings[j][1], lengths_only=True)
    return len_lcs_matrix

class TreeNode:
    """
    A node in a binary genealogy tree.

    Attributes
    ----------
    label : str
        Identifier for the sequence (e.g., 'a', 'b', ...).
    sequence : str
        The gene sequence associated with this node.
    left : TreeNode or None
        Left child.
    right : TreeNode or None
        Right child.
    """

    def __init__(self, label: str, sequence: str):
        self.label = label
        self.sequence = sequence
        self.left = None
        self.right = None

    def print_tree(self, prefix: str='', is_last: bool=True):
        """
        Print the tree in a human‑readable, hierarchical format.
        """
        connector = '└── ' if is_last else '├── '
        if prefix:
            print(prefix + connector + self.label)
        else:
            print(self.label)
        new_prefix = prefix + ('    ' if is_last else '│   ')
        children = [c for c in (self.left, self.right) if c]
        for (idx, child) in enumerate(children):
            child.print_tree(prefix=new_prefix, is_last=idx == len(children) - 1)

def build_tree_greedy(set_strings, len_lcs_matrix):
    """
    Build a balanced, greedy tree by attaching each unassigned string
    to the already-placed node with which it has the highest LCS.

    Parameters
    ----------
    set_strings:
        List of (label, sequence) pairs.
    lcs_matrix : np.ndarray
        Square matrix where lcs_matrix[i, j] is the LCS length between
        sequence i and sequence j, in the same order as set_strings.

    Returns
    -------
    TreeNode
        The root of the constructed greedy tree.
    """
    labels = [lbl for (lbl, _) in set_strings]
    seqs = {lbl: seq for (lbl, seq) in set_strings}
    label_idx_map = {lbl: idx for (idx, lbl) in enumerate(labels)}
    root_label = max(set_strings, key=lambda pair: len(pair[1]))[0]
    root = TreeNode(root_label, seqs[root_label])
    queue = deque([root])
    unassigned = [lbl for lbl in labels if lbl != root.label]
    while unassigned and queue:
        parent = queue.popleft()
        for _ in range(2):
            if not unassigned:
                break
            best_lbl = max(unassigned, key=lambda lbl: len_lcs_matrix[label_idx_map[parent.label], label_idx_map[lbl]])
            child = TreeNode(best_lbl, seqs[best_lbl])
            if parent.left == None:
                parent.left = child
            elif parent.right == None:
                parent.right = child
            queue.append(child)
            unassigned.remove(best_lbl)
    return root

def dp_optimal(subset, memo, seqs, label_idx_map, len_lcs_matrix):
    """
    Recursively compute the best balanced binary tree for a subset of labels.

    Uses memoization to avoid redundant work on overlapping subproblems.

    Parameters
    ----------
    subset : tuple[str, ...]
        Sorted labels representing the current subset of nodes.
    memo : dict
        Cache mapping subset tuples to (best_score, best_tree_root).
    seqs : dict[str, str]
        Map from label to its gene sequence.
    label_idx_map : dict[str, int]
        Map from label to its index in len_lcs_matrix.
    len_lcs_matrix : numpy.ndarray
        2D array of pairwise LCS lengths, indexed by label indices.

    Returns
    -------
    (int, TreeNode)
        - best_score: total LCS score of the optimal tree on this subset
        - best_node:  root TreeNode of that optimal subtree
  """
    if subset in memo:
        return memo[subset]
    if len(subset) == 1:
        lbl = subset[0]
        node = TreeNode(lbl, seqs[lbl])
        return (0, node)
    best_score = float('-inf')
    best_node = None
    for root in subset:
        rest = tuple((lbl for lbl in subset if lbl != root))
        rest_size = len(rest)
        left_sizes = {rest_size // 2}
        if rest_size % 2:
            left_sizes.add(rest_size // 2 + 1)
        for left_count in left_sizes:
            for left in combinations(rest, left_count):
                left = tuple(sorted(left))
                right = tuple(sorted(set(rest) - set(left)))
                (left_score, left_node) = (0, None) if not left else dp_optimal(left, memo, seqs, label_idx_map, len_lcs_matrix)
                (right_score, right_node) = (0, None) if not right else dp_optimal(right, memo, seqs, label_idx_map, len_lcs_matrix)
                total_score = left_score + right_score
                if left_node is not None:
                    left_lbl = left_node.label
                    left_idx = label_idx_map[left_lbl]
                    root_idx = label_idx_map[root]
                    total_score += len_lcs_matrix[root_idx, left_idx]
                if right_node is not None:
                    right_lbl = right_node.label
                    right_idx = label_idx_map[right_lbl]
                    root_idx = label_idx_map[root]
                    total_score += len_lcs_matrix[root_idx, right_idx]
                node = TreeNode(root, seqs[root])
                node.left = left_node
                node.right = right_node
                if total_score > best_score:
                    best_score = total_score
                    best_node = node
    memo[subset] = (best_score, best_node)
    return memo[subset]

def build_tree_global(set_strings, len_lcs_matrix):
    """
    Build a globally optimal, balanced binary genealogy tree.

    Parameters
    ----------
    set_strings : list[tuple[str, str]]
        List of (label, sequence) pairs.
    len_lcs_matrix : numpy.ndarray
        Matrix of pairwise LCS lengths aligned with set_strings order.

    Returns
    -------
    TreeNode
        Root of the best-scoring balanced binary tree.
  """
    labels = [lbl for (lbl, _) in set_strings]
    seqs = {lbl: s for (lbl, s) in set_strings}
    label_idx_map = {lbl: idx for (idx, lbl) in enumerate(labels)}
    memo = {}
    full_subset = tuple(sorted(labels))
    (_, root_node) = dp_optimal(full_subset, memo, seqs, label_idx_map, len_lcs_matrix)
    return root_node

def random_gene(length: int) -> str:
    """
    Generate a random gene sequence of the specified length.

    Each character in the returned string is independently chosen
    from the four DNA nucleotides: 'A', 'C', 'G', and 'T'.

    Parameters
    ----------
    length : int
        The desired length of the gene sequence. Must be non‐negative.

    Returns
    -------
    str
        A random string of nucleotides of length.
    """
    nucleotides = ['A', 'C', 'G', 'T']
    sequence = ''.join((random.choice(nucleotides) for _ in range(length)))
    return sequence

def test_lcs_scaling(fixed_m=100, max_n=1000, step=50, trials=5):
    """
    Measure LCS DP runtime for varying n with fixed m, then fit and display R^2.
    """
    (ns, means) = ([], [])
    for n in range(step, max_n + 1, step):
        a = random_gene(fixed_m)
        runtimes = []
        for _ in range(trials):
            b = random_gene(n)
            start = time.time()
            _ = longest_common_subsequences(a, b, lengths_only=True)
            runtimes.append(time.time() - start)
        ns.append(n)
        means.append(np.mean(runtimes))
    plt.figure(figsize=(6, 4))
    plt.plot(ns, means, 'o-', label='Measured')
    plt.xlabel('n (length of second string)')
    plt.ylabel('Runtime (s)')
    plt.title(f'LCS Runtime vs n (m={fixed_m})')
    plt.grid(True)
    plt.legend()
    plt.show()
    mn = np.array(ns) * fixed_m
    y = np.array(means)
    coeff = np.polyfit(mn, y, 1)
    fit_line = coeff[0] * mn + coeff[1]
    ss_res = np.sum((y - fit_line) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    R2 = 1 - ss_res / ss_tot
    plt.figure(figsize=(6, 4))
    plt.plot(mn, y, 'o')
    plt.plot(mn, fit_line, '-', label=f'$R^2$={R2:.3f}')
    plt.xlabel('m × n')
    plt.ylabel('Runtime (s)')
    plt.title('LCS Runtime vs m·n with Linear Fit')
    plt.grid(True)
    plt.legend()
    plt.show()

def run_experiment_for_global_strat(num_trials=5):
    """
    Measure and visualize how the greedy tree-building strategy’s runtime
    scales with the number of sequences N.

    For each N from 1 to 50:
      1. Generate N random gene sequences of fixed length.
      2. Repeat `num_trials` times:
         a. Build the pairwise LCS-length matrix.
         b. Time the `build_tree_greedy` function on that matrix.
      3. Compute the average runtime over all trials.

    Parameters
    ----------
    num_trials : int, optional
        Number of repetitions per value of N for averaging timings (default is 5).

    Returns
    -------
    None
  """
    M_fixed = 10
    N_range = 50
    global_means = []
    for N in range(1, 15):
        runtimes = []
        gene_sequences = [('seq' + str(i), random_gene(M_fixed)) for i in range(N)]
        for _ in range(num_trials):
            lcs_matrix = generate_len_lcs_matrix(gene_sequences)
            start_global = time.time()
            global_root = build_tree_global(gene_sequences, lcs_matrix)
            end_global = time.time()
            runtimes.append(end_global - start_global)
        global_means.append(statistics.mean(runtimes))
    X = np.arange(1, 15)
    X2 = X ** 2
    y = np.array(global_means)
    plt.figure(figsize=(6, 4))
    plt.plot(X, y, 'o-', label='Measured')
    plt.xlabel('N')
    plt.ylabel('Runtime (s)')
    plt.title(f'Global Tree Build Runtime vs $N$')
    plt.grid(True)
    plt.legend()
    plt.show()
    (a, b) = np.polyfit(X2, y, 1)
    y_pred = a * X2 + b
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    R2 = 1 - ss_res / ss_tot
    plt.figure(figsize=(8, 5))
    plt.scatter(X2, y, color='blue', label='Measured runtime')
    plt.plot(X2, y_pred, color='red', label=f'$R^2$={R2:.3f}')
    plt.xlabel('$N^2$')
    plt.ylabel('Runtime (seconds)')
    plt.title('Global Tree Build Runtime vs $N^2$')
    plt.grid(True)
    plt.legend()
    plt.show()

def test_matrix_scaling(max_N=200, step=10, gene_length=50, trials=3):
    (Ns, means) = ([], [])
    for N in range(step, max_N + 1, step):
        seqs = [('seq' + str(i), random_gene(gene_length)) for i in range(N)]
        runtimes = []
        for _ in range(trials):
            start = time.time()
            _ = generate_len_lcs_matrix(seqs)
            runtimes.append(time.time() - start)
        Ns.append(N)
        means.append(np.mean(runtimes))
    plt.figure(figsize=(6, 4))
    plt.plot(Ns, means, 'o-', label='measured')
    plt.xlabel('N (number of sequences)')
    plt.ylabel('Matrix build runtime (s)')
    plt.title(f'LCS-matrix Build Runtime vs N, M={gene_length}')
    plt.grid(True)
    plt.show()
    N2 = np.array(Ns) ** 2
    y = np.array(means)
    (a, b) = np.polyfit(N2, y, 1)
    y_pred = a * N2 + b
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    R2 = 1 - ss_res / ss_tot
    plt.figure(figsize=(6, 4))
    plt.plot(N2, y, 'o', label='measured')
    plt.plot(N2, y_pred, '-', label=f'$R^2$={R2:.3f}')
    plt.xlabel('$N^2$')
    plt.ylabel('Matrix build runtime (s)')
    plt.title('Matrix Build Runtime vs $N^2$')
    plt.legend()
    plt.grid(True)
    plt.show()

def test_matrix_scaling_by_M(fixed_N: int=100, max_M: int=500, step_M: int=50, trials: int=3):
    """
    Measure LCS-matrix build time as sequence length M varies, with N fixed.

    Parameters
    ----------
    fixed_N : int
        Number of sequences to generate (matrix will be N x N).
    max_M : int
        Maximum sequence length to test.
    step_M : int
        Step size for M.
    trials : int
        Number of repeats per M for averaging.
    """
    (Ms, means) = ([], [])
    for M in range(step_M, max_M + 1, step_M):
        seqs = [('seq' + str(i), random_gene(M)) for i in range(fixed_N)]
        runtimes = []
        for _ in range(trials):
            start = time.time()
            _ = generate_len_lcs_matrix(seqs)
            runtimes.append(time.time() - start)
        Ms.append(M)
        means.append(np.mean(runtimes))
    plt.figure(figsize=(6, 4))
    plt.plot(Ms, means, 'o-', label='measured')
    plt.xlabel('M (sequence length)')
    plt.ylabel('Matrix build runtime (s)')
    plt.title(f'LCS-matrix Build Runtime vs M, N={fixed_N}')
    plt.grid(True)
    plt.show()
    M2 = np.array(Ms) ** 2
    y = np.array(means)
    (a, b) = np.polyfit(M2, y, 1)
    y_pred = a * M2 + b
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    R2 = 1 - ss_res / ss_tot
    plt.figure(figsize=(6, 4))
    plt.plot(M2, y, 'o', label='measured')
    plt.plot(M2, y_pred, '-', label=f'$R^2$={R2:.3f}')
    plt.xlabel('$M^2$')
    plt.ylabel('Matrix build runtime (s)')
    plt.title(f'Matrix Build Runtime vs $M^2$, N={fixed_N}')
    plt.legend()
    plt.grid(True)
    plt.show()

def align_and_count(p: str, c: str):
    """
    Perform a global minimum-edit alignment between two sequences and
    count matches, substitutions, deletions, and insertions.

    Parameters
    ----------
    p : str
        Parent sequence to align (length m).
    c : str
        Child sequence to align (length n).

    Returns
    -------
    Dict[str, int]
        A dictionary with keys:
          - 'match': Number of aligned positions where characters are equal.
          - 'sub'  : Number of substitutions (aligned but unequal characters).
          - 'del'  : Number of deletions (character in parent aligned to gap).
          - 'ins'  : Number of insertions (gap aligned to character in child).
    """
    (m, n) = (len(p), len(c))
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        dp[i][0] = i
    for j in range(1, n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost_sub = dp[i - 1][j - 1] + (0 if p[i - 1] == c[j - 1] else 1)
            cost_del = dp[i - 1][j] + 1
            cost_ins = dp[i][j - 1] + 1
            dp[i][j] = min(cost_sub, cost_del, cost_ins)
    (i, j) = (m, n)
    counts = {'match': 0, 'sub': 0, 'del': 0, 'ins': 0}
    while i > 0 or j > 0:
        if i > 0 and j > 0 and (dp[i][j] == dp[i - 1][j - 1] + (0 if p[i - 1] == c[j - 1] else 1)):
            if p[i - 1] == c[j - 1]:
                counts['match'] += 1
            else:
                counts['sub'] += 1
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            counts['del'] += 1
            i -= 1
        else:
            counts['ins'] += 1
            j -= 1
    return counts

def estimate_probs(tree_adj, seq_map):
    """
    Traverse a rooted tree of sequences and estimate the probabilities of
    insertions, deletions, and substitutions along the edges.

    Parameters
    ----------
    tree_adj:
        Adjacency list mapping each parent label to its list of child labels.
    seq_map:
        Mapping from each label to its corresponding gene sequence.

    Returns
    -------
    Dict[str, float]
        Estimated probabilities computed as the total count
        of each event divided by the grand total of all events.
    """
    total = {'match': 0, 'sub': 0, 'del': 0, 'ins': 0}
    for (parent, children) in tree_adj.items():
        seq_p = seq_map[parent]
        for child in children:
            seq_c = seq_map[child]
            counts = align_and_count(seq_p, seq_c)
            for event in total:
                total[event] += counts[event]
    grand_total = sum(total.values())
    return {'insertion': total['ins'] / grand_total, 'deletion': total['del'] / grand_total, 'mutation': total['sub'] / grand_total}

def tree_to_adj_list(root):
    """
    Convert a binary TreeNode structure into a parent→children adjacency list.

    Parameters
    ----------
    root : TreeNode
        The root of the binary tree.

    Returns
    -------
    Dict[str, List[str]]
        A dict mapping each node label to the list of its child labels.
    """
    adj = {}

    def dfs(node: TreeNode):
        if node is None:
            return
        children = []
        if node.left:
            children.append(node.left.label)
        if node.right:
            children.append(node.right.label)
        adj[node.label] = children
        dfs(node.left)
        dfs(node.right)
    dfs(root)
    return adj