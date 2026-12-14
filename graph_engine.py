"""
graph_engine.py
===============
Движок симуляции и профилирования алгоритмов Link Prediction.

Содержит:
  • Генераторы социальных графов (Barabási–Albert, Watts–Strogatz, CSV-загрузка).
  • Классические меры сходства: Common Neighbors, Adamic–Adar, Jaccard, Preferential
    Attachment.
  • Утилиту разбиения графа на train/test (edge masking).
  • Метрики качества: ROC-AUC, Average Precision (PR-AUC), Precision@K.
  • Профилирование: time.perf_counter + tracemalloc для каждого алгоритма.
  • Масштабируемость: зависимость времени от числа вершин.
  • Выделение сообществ через nx.community.greedy_modularity_communities.
  • Подготовку элементов dash-cytoscape (nodes / edges) со стилизацией.

Автор: студент группы SI-235. Курс: Анализ и построение алгоритмов.
"""
from __future__ import annotations

import io
import time
import tracemalloc
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Tuple

import networkx as nx
import numpy as np
import pandas as pd
from networkx.algorithms.community import greedy_modularity_communities


# ============================================================
# 1.  ГЕНЕРАТОРЫ ГРАФОВ
# ============================================================
def generate_barabasi_albert(n: int, m: int = 3, seed: int = 42) -> nx.Graph:
    """Модель предпочтительного присоединения (BA).

    Каждый новый узел присоединяется к m существующим с вероятностью,
    пропорциональной их степени. Даёт степенное распределение
    P(k) ~ k^{-3} и небольшое число хабов.
    """
    if m < 1 or m >= n:
        m = max(1, min(m, n - 1))
    return nx.barabasi_albert_graph(n, m, seed=seed)


def generate_watts_strogatz(n: int, k: int = 6, p: float = 0.15,
                            seed: int = 42) -> nx.Graph:
    """Модель «малого мира» (WS).

    Регулярная решётка с k соседями, в которой каждая рёберная связь
    с вероятностью p перепутывается случайным образом. Высокая
    кластеризация при малом диаметре.
    """
    if k < 2 or k >= n:
        k = max(2, min(k, n - 1))
    if k % 2 != 0:
        k -= 1
    return nx.watts_strogatz_graph(n, k, p, seed=seed)


def load_graph_from_csv(bytes_io: io.BytesIO) -> nx.Graph:
    """Загрузка CSV-файла с двумя колонками source,target."""
    bytes_io.seek(0)
    df = pd.read_csv(bytes_io, header=None)
    if df.shape[1] != 2:
        raise ValueError("CSV должен содержать ровно две колонки: source,target")
    if df.shape[0] > 0:
        first = [str(value).strip().lower() for value in df.iloc[0].tolist()]
        if first == ["source", "target"]:
            df = df.iloc[1:]
    df.columns = ["source", "target"]
    G = nx.Graph()
    for _, row in df.iterrows():
        u, v = int(row["source"]), int(row["target"])
        if u != v:
            G.add_edge(u, v)
    if not nx.is_connected(G) and G.number_of_nodes() > 0:
        largest = max(nx.connected_components(G), key=len)
        G = G.subgraph(largest).copy()
    mapping = {old: i for i, old in enumerate(G.nodes())}
    return nx.relabel_nodes(G, mapping)


def density_to_m(n: int, density: float) -> int:
    """Перевод плотности (0..1) в параметр m для BA-модели."""
    # m ≈ density * n / 2 — средняя степень ≈ density * (n-1)
    max_m = 100 if n <= 10000 else 10
    return max(1, min(max_m, int(round(density * n / 2))))


def density_to_k_ws(n: int, density: float) -> int:
    """Параметр k (степень) для WS-модели по плотности."""
    max_k = 100 if n <= 10000 else 20
    k = max(2, min(max_k, int(round(density * n))))
    if k % 2 != 0:
        k += 1
    return min(k, n - 1)


# ============================================================
# 2.  МЕРЫ СХОДСТВА ДЛЯ LINK PREDICTION
# ============================================================
def common_neighbors(G: nx.Graph, u: int, v: int) -> int:
    """s_CN(u, v) = | Γ(u) ∩ Γ(v) |."""
    return len(set(G[u]) & set(G[v]))


def adamic_adar(G: nx.Graph, u: int, v: int) -> float:
    """s_AA(u, v) = Σ_{w ∈ общ.} 1 / log deg(w)."""
    s = 0.0
    for w in set(G[u]) & set(G[v]):
        d = G.degree(w)
        if d > 1:
            s += 1.0 / np.log(d)
    return float(s)


def jaccard_coef(G: nx.Graph, u: int, v: int) -> float:
    """s_JC(u, v) = | Γ(u) ∩ Γ(v) | / | Γ(u) ∪ Γ(v) |."""
    inter = set(G[u]) & set(G[v])
    union = set(G[u]) | set(G[v])
    return len(inter) / len(union) if union else 0.0


def preferential_attachment(G: nx.Graph, u: int, v: int) -> int:
    """s_PA(u, v) = deg(u) · deg(v)."""
    return G.degree(u) * G.degree(v)


# Реестр алгоритмов (используется в callbacks и профайлере)
ALGORITHMS: Dict[str, Callable[[nx.Graph, int, int], float]] = {
    "CN": common_neighbors,
    "AA": adamic_adar,
    "JC": jaccard_coef,
    "PA": preferential_attachment,
}


# ============================================================
# 3.  РАЗБИЕНИЕ ГРАФА НА TRAIN / TEST
# ============================================================
def split_edges(G: nx.Graph, test_frac: float, seed: int = 42
                ) -> Tuple[nx.Graph, List[Tuple[int, int]]]:
    """Случайно удаляет test_frac рёбер в тестовое множество.

    Возвращает:
        G_train  — граф с оставшимися рёбрами (вершины сохраняются);
        test_edges — список удалённых рёбер (истинные позитивы).
    """
    rng = np.random.default_rng(seed)
    edges = list(G.edges())
    if not edges:
        return G.copy(), []
    n_test = int(len(edges) * test_frac)
    if n_test < 5:
        n_test = min(5, len(edges) - 1)
    idx = rng.choice(len(edges), size=n_test, replace=False)
    test_edges = [edges[i] for i in idx]
    if G.number_of_nodes() > 10000:
        test_set = set(test_edges)
        train_edges = [edge for edge in edges if edge not in test_set]
        G_train = G.edge_subgraph(train_edges)
    else:
        G_train = G.copy()
        G_train.remove_edges_from(test_edges)
    return G_train, test_edges


def sample_negative_pairs(G: nx.Graph, n: int, seed: int = 42
                          ) -> List[Tuple[int, int]]:
    """Случайные не-рёбра (истинные негативы)."""
    rng = np.random.default_rng(seed)
    nodes = list(G.nodes())
    if len(nodes) < 2 or n <= 0:
        return []
    negs: List[Tuple[int, int]] = []
    seen = set()
    while len(negs) < n:
        batch_size = min(100000, max(1000, (n - len(negs)) * 2))
        pairs = rng.choice(nodes, size=(batch_size, 2), replace=True)
        for u, v in pairs:
            u, v = int(u), int(v)
            if u == v:
                continue
            key = (min(u, v), max(u, v))
            if not G.has_edge(u, v) and key not in seen:
                seen.add(key)
                negs.append((u, v))
                if len(negs) == n:
                    break
    return negs


# ============================================================
# 4.  ОЦЕНКА КАЧЕСТВА
# ============================================================
def roc_auc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """ROC-AUC через Mann–Whitney U."""
    if len(pos_scores) == 0 or len(neg_scores) == 0:
        return 0.5
    n_pos, n_neg = len(pos_scores), len(neg_scores)
    neg_sorted = np.sort(neg_scores)
    less = np.searchsorted(neg_sorted, pos_scores, side="left")
    less_or_equal = np.searchsorted(neg_sorted, pos_scores, side="right")
    wins = np.sum(less)
    ties = np.sum(less_or_equal - less)
    return float((wins + 0.5 * ties) / (n_pos * n_neg))


def pr_auc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Average Precision (PR-AUC)."""
    if len(pos_scores) == 0 or len(neg_scores) == 0:
        return 0.0
    y_true = np.concatenate([np.ones_like(pos_scores),
                             np.zeros_like(neg_scores)])
    y_scores = np.concatenate([pos_scores, neg_scores])
    order = np.argsort(-y_scores)
    y_sorted = y_true[order]
    tp_cum = np.cumsum(y_sorted)
    fp_cum = np.cumsum(1 - y_sorted)
    precision = tp_cum / (tp_cum + fp_cum + 1e-12)
    recall = tp_cum / (max(tp_cum[-1], 1))
    # Average Precision = Σ (R_n - R_{n-1}) * P_n
    recall_prev = np.concatenate([[0.0], recall[:-1]])
    ap = np.sum((recall - recall_prev) * precision)
    return float(ap)


def precision_at_k(pos_scores: np.ndarray, neg_scores: np.ndarray,
                   k: int = 10) -> float:
    """Precision@K: доля истинных позитивов в топ-K по score."""
    y_true = np.concatenate([np.ones_like(pos_scores),
                             np.zeros_like(neg_scores)])
    y_scores = np.concatenate([pos_scores, neg_scores])
    order = np.argsort(-y_scores)[:k]
    return float(np.sum(y_true[order]) / k)


def roc_curve_points(pos_scores: np.ndarray, neg_scores: np.ndarray,
                     n_thr: int = 200) -> Tuple[np.ndarray, np.ndarray]:
    """Точки ROC-кривой (FPR, TPR) для отрисовки."""
    if len(pos_scores) == 0 or len(neg_scores) == 0:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0])
    thresholds = np.linspace(min(pos_scores.min(), neg_scores.min()) - 1e-9,
                             max(pos_scores.max(), neg_scores.max()) + 1e-9,
                             n_thr)
    tpr_list, fpr_list = [], []
    n_pos = len(pos_scores)
    n_neg = len(neg_scores)
    for thr in thresholds:
        tp = np.sum(pos_scores >= thr)
        fp = np.sum(neg_scores >= thr)
        tpr_list.append(tp / n_pos if n_pos else 0)
        fpr_list.append(fp / n_neg if n_neg else 0)
    # добавляем (1,1) и сортируем
    fpr = np.concatenate([[0.0], fpr_list, [1.0]])
    tpr = np.concatenate([[0.0], tpr_list, [1.0]])
    order = np.argsort(fpr)
    return fpr[order], tpr[order]


# ============================================================
# 5.  ПРОФИЛИРОВАНИЕ (ВРЕМЯ + ПИКОВАЯ ПАМЯТЬ)
# ============================================================
@dataclass
class AlgoProfile:
    name: str
    time_ms: float = 0.0
    peak_memory_kb: float = 0.0
    auc: float = 0.0
    pr_auc: float = 0.0
    precision_at_10: float = 0.0
    pos_scores: np.ndarray = None  # type: ignore
    neg_scores: np.ndarray = None  # type: ignore
    predictions: Dict[Tuple[int, int], float] = field(default_factory=dict)


def profile_algorithm(name: str, fn: Callable, G_train: nx.Graph,
                      test_edges: List[Tuple[int, int]],
                      neg_edges: List[Tuple[int, int]],
                      max_pairs: int = 5000) -> AlgoProfile:
    """Замеряет время и пиковую память алгоритма, считает метрики."""
    tracemalloc.start()
    t0 = time.perf_counter()
    pos_scores = np.array([
        fn(G_train, u, v) for u, v in test_edges[:max_pairs]
    ])
    neg_scores = np.array([
        fn(G_train, u, v) for u, v in neg_edges[:max_pairs]
    ])
    elapsed = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    profile = AlgoProfile(
        name=name,
        time_ms=elapsed * 1000.0,
        peak_memory_kb=peak / 1024.0,
        auc=roc_auc(pos_scores, neg_scores),
        pr_auc=pr_auc(pos_scores, neg_scores),
        precision_at_10=precision_at_k(pos_scores, neg_scores, k=10),
        pos_scores=pos_scores,
        neg_scores=neg_scores,
    )
    return profile


def run_scalability_benchmark(algo_names: List[str],
                              graph_type: str,
                              sizes: List[int],
                              density: float,
                              test_frac: float) -> pd.DataFrame:
    """Запускает алгоритмы на графах разного размера и возвращает DataFrame
    со временем (мс) и памятью (КБ)."""
    rows = []
    for n in sizes:
        if graph_type == "ba":
            G = generate_barabasi_albert(n, m=density_to_m(n, density))
        elif graph_type == "ws":
            G = generate_watts_strogatz(n, k=density_to_k_ws(n, density),
                                        p=0.15)
        else:
            G = generate_barabasi_albert(n, m=max(2, n // 20))
        G_train, test_edges = split_edges(G, test_frac)
        neg_edges = sample_negative_pairs(G_train, len(test_edges))
        for algo_name in algo_names:
            fn = ALGORITHMS[algo_name]
            tracemalloc.start()
            t0 = time.perf_counter()
            _ = [fn(G_train, u, v) for u, v in test_edges[:200]]
            elapsed = time.perf_counter() - t0
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            rows.append({
                "N": n,
                "Алгоритм": algo_name,
                "Время, мс": elapsed * 1000.0,
                "Память, КБ": peak / 1024.0,
            })
    return pd.DataFrame(rows)


# ============================================================
# 6.  СООБЩЕСТВА И ПОДГОТОВКА CYTOSCAPE-ЭЛЕМЕНТОВ
# ============================================================
def compute_communities(G: nx.Graph) -> Dict[int, int]:
    """greedy_modularity_communities → dict {node: community_id}."""
    if G.number_of_nodes() < 2 or G.number_of_edges() < 1:
        return {n: 0 for n in G.nodes()}
    try:
        if G.number_of_nodes() > 5000:
            nodes = list(G.nodes())
            indices = np.linspace(
                0, len(nodes) - 1, num=min(2500, len(nodes)), dtype=int,
            )
            sample_nodes = [nodes[index] for index in indices]
            comms = nx.community.label_propagation_communities(
                G.subgraph(sample_nodes)
            )
        elif G.number_of_nodes() > 1500:
            comms = nx.community.label_propagation_communities(G)
        else:
            comms = greedy_modularity_communities(G)
    except Exception:
        comms = [set(G.nodes())]
    mapping: Dict[int, int] = {}
    for cid, comm in enumerate(comms):
        for node in comm:
            mapping[node] = cid
    return mapping


# Палитра для сообществ (20 цветов Cytoscape-style)
COMMUNITY_PALETTE: List[str] = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    "#aec7e8", "#ffbb78", "#98df8a", "#ff9896", "#c5b0d5",
    "#c49c94", "#f7b6d2", "#c7c7c7", "#dbdb8d", "#9edae5",
]


def node_color(community_id: int) -> str:
    return COMMUNITY_PALETTE[community_id % len(COMMUNITY_PALETTE)]


def build_cytoscape_elements(G: nx.Graph,
                             communities: Dict[int, int],
                             predicted_edges: Dict[Tuple[int, int], Tuple[str, float]] | None = None,
                             max_display_nodes: int = 2500,
                             max_display_edges: int = 25000,
                             ) -> List[dict]:
    """Готовит список elements для dash-cytoscape.

    predicted_edges: {(u,v): ("TP"|"FP", score)}
        TP — зелёный пунктир (истинный позитив)
        FP — красный пунктир (ложный позитив)
    """
    predicted_edges = predicted_edges or {}
    elements: List[dict] = []
    degrees = dict(G.degree())
    max_deg = max(degrees.values()) if degrees else 1
    all_nodes = list(G.nodes())
    if len(all_nodes) > max_display_nodes:
        indices = np.linspace(
            0, len(all_nodes) - 1, num=max_display_nodes, dtype=int,
        )
        display_nodes = [all_nodes[index] for index in indices]
    else:
        display_nodes = all_nodes
    display_node_set = set(display_nodes)
    for node in display_nodes:
        deg = degrees[node]
        # размер 12..40 в зависимости от степени
        size = 12 + 28 * (deg / max_deg if max_deg else 0)
        cid = communities.get(node, 0)
        elements.append({
            "data": {
                "id": str(node),
                "label": str(node),
                "degree": deg,
                "community": cid,
                "size": size,
                "color": node_color(cid),
            },
        })
    edges = [
        (u, v) for u, v in G.edges()
        if u in display_node_set and v in display_node_set
    ]
    if len(edges) > max_display_edges:
        edge_indices = np.linspace(
            0, len(edges) - 1, num=max_display_edges, dtype=int,
        )
        edges = [edges[index] for index in edge_indices]
    for u, v in edges:
        elements.append({
            "data": {
                "id": f"e-{u}-{v}",
                "source": str(u),
                "target": str(v),
                "kind": "existing",
            },
        })
    # Предсказанные рёбра (TP/FP) — добавляем как виртуальные ребра
    seen = set(frozenset((u, v)) for u, v in G.edges())
    for (u, v), (kind, score) in predicted_edges.items():
        if u not in display_node_set or v not in display_node_set:
            continue
        key = frozenset((u, v))
        if key in seen:
            continue
        seen.add(key)
        elements.append({
            "data": {
                "id": f"p-{u}-{v}-{kind}",
                "source": str(u),
                "target": str(v),
                "kind": kind,  # "TP" or "FP"
                "score": float(score),
            },
        })
    return elements


def top_predictions(G_train: nx.Graph,
                    profiles: Dict[str, AlgoProfile],
                    test_edges: List[Tuple[int, int]],
                    neg_edges: List[Tuple[int, int]],
                    top_k: int = 20,
                    algo_name: str | None = None
                    ) -> Dict[Tuple[int, int], Tuple[str, float]]:
    """Возвращает топ-K предсказанных рёбер с метками TP/FP.

    Использует алгоритм algo_name (или лучший по AUC, если None).
    Для каждого предсказанного ребра вычисляем score и сравниваем
    с истинными test_edges.
    """
    if not profiles:
        return {}
    if algo_name is None:
        algo_name = max(profiles, key=lambda k: profiles[k].auc)
    fn = ALGORITHMS[algo_name]
    # Кандидаты — все не-рёбра в G_train (сэмплируем, чтобы не было O(n²))
    nodes = list(G_train.nodes())
    if len(nodes) < 2:
        return {}
    rng = np.random.default_rng(42)
    candidates: List[Tuple[int, int]] = []
    existing = set(frozenset(e) for e in G_train.edges())
    test_set = set(frozenset(e) for e in test_edges)
    # добавляем истинные тестовые рёбра (чтобы получить TP)
    candidates.extend(test_edges)
    # и некоторое число не-рёбер (для FP)
    tries = 0
    while len(candidates) < top_k * 10 and tries < top_k * 100:
        u, v = rng.choice(nodes, size=2, replace=False)
        if u != v and frozenset((int(u), int(v))) not in existing \
                and frozenset((int(u), int(v))) not in test_set:
            candidates.append((int(u), int(v)))
        tries += 1
    scored = [(u, v, fn(G_train, u, v)) for u, v in candidates]
    scored.sort(key=lambda x: -x[2])
    out: Dict[Tuple[int, int], Tuple[str, float]] = {}
    for u, v, s in scored[:top_k]:
        kind = "TP" if frozenset((u, v)) in test_set else "FP"
        out[(u, v)] = (kind, float(s))
    return out


# ============================================================
# 7.  ИНСПЕКТОР ЭЛЕМЕНТА
# ============================================================
def inspect_node(G: nx.Graph, node: int, max_candidates: int = 5000) -> Dict:
    """Все метрики узла для карточки «Инспектор элемента»."""
    if not G.has_node(node):
        return {}
    deg = G.degree(node)
    try:
        clust = nx.clustering(G, node)
    except Exception:
        clust = 0.0
    neighbors = list(G.neighbors(node))
    # Скоры для всех возможных пар (node, w) где w не сосед
    scores = {}
    candidates = [
        w for w in G.nodes()
        if w != node and not G.has_edge(node, w)
    ]
    if len(candidates) > max_candidates:
        rng = np.random.default_rng(42)
        candidates = [
            int(w) for w in rng.choice(
                candidates, size=max_candidates, replace=False,
            )
        ]
    for name, fn in ALGORITHMS.items():
        scores[name] = {}
        for w in candidates:
            try:
                scores[name][w] = float(fn(G, node, w))
            except Exception:
                scores[name][w] = 0.0
    return {
        "node": node,
        "degree": deg,
        "clustering": clust,
        "neighbors": neighbors,
        "scores": scores,
    }


def inspect_edge(G: nx.Graph, u: int, v: int) -> Dict:
    """Метрики ребра (u, v) — существует ли оно и какие скоры дают алгоритмы."""
    info = {
        "u": u, "v": v,
        "exists": G.has_edge(u, v),
        "scores": {},
    }
    for name, fn in ALGORITHMS.items():
        try:
            info["scores"][name] = float(fn(G, u, v))
        except Exception:
            info["scores"][name] = 0.0
    return info
