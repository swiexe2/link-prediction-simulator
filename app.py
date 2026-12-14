"""
app.py
======
Главный файл Dash-приложения «Симуляция и профилирование алгоритмов
предсказания связей в социальных сетях».

Запуск:
    pip install -r requirements.txt
    python app.py
Откройте в браузере: http://127.0.0.1:8050

Структура:
  • Sidebar (генератор графа, слайдеры, чекбоксы алгоритмов, укладка)
  • Центральная панель: dash-cytoscape с динамической стилизацией
  • Инспектор элемента (метрики узла/ребра по клику)
  • Вкладки:
      1) Качество предсказаний (ROC + таблица метрик)
      2) Профилирование (время, память, масштабируемость)

Автор: студент группы SI-255. Курс: Анализ и построение алгоритмов.
"""
from __future__ import annotations

import base64
import io
import json
from functools import lru_cache
from typing import Any, Dict, List, Tuple

import dash
import dash_bootstrap_components as dbc
import dash_cytoscape as cyto
import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import dcc, html, dash_table, Input, Output, State, no_update, ctx
from plotly.subplots import make_subplots

# Импорт движка и стилей
import graph_engine as ge
from graph_engine import (ALGORITHMS, AlgoProfile,
                          generate_barabasi_albert, generate_watts_strogatz,
                          load_graph_from_csv, density_to_m, density_to_k_ws,
                          split_edges, sample_negative_pairs,
                          profile_algorithm, run_scalability_benchmark,
                          compute_communities, build_cytoscape_elements,
                          top_predictions, inspect_node, inspect_edge,
                          roc_curve_points)
from styles import (EXTERNAL_THEME, ICON_FONT, APP_CSS, CYTO_STYLESHEET,
                    COLOR_PRIMARY, COLOR_ACCENT, COLOR_TP, COLOR_FP,
                    COLOR_EXISTING, PLOTLY_PALETTE)

# ============================================================
# 1.  ИНИЦИАЛИЗАЦИЯ ПРИЛОЖЕНИЯ
# ============================================================
app = dash.Dash(
    __name__,
    external_stylesheets=[EXTERNAL_THEME, ICON_FONT],
    title="Link Prediction — Simulator",
    suppress_callback_exceptions=True,
    assets_folder="assets",
)

server = app.server  # exposes Flask server (для gunicorn / deployment)

# Встраиваем CSS через index_string (в Dash 4.x html.Style убран)
app.index_string = """
<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        {%css%}
        <style>
""" + APP_CSS + """
        </style>
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>
"""

# ============================================================
# 2.  LAYOUT
# ============================================================
def build_sidebar() -> dbc.Col:
    """Левая панель управления."""
    return dbc.Col(
        html.Div(
            className="sidebar",
            children=[
                html.H6([html.I(className="bi bi-diagram-3 me-2"),
                         "Источник графа"]),
                dbc.RadioItems(
                    id="graph-source",
                    options=[
                        {"label": "Barabási–Albert (Preferential Attachment)",
                         "value": "ba"},
                        {"label": "Watts–Strogatz (Small-World)",
                         "value": "ws"},
                        {"label": "Загрузить CSV (source,target)",
                         "value": "csv"},
                    ],
                    value="ba",
                    inline=False,
                ),

                html.H6([html.I(className="bi bi-sliders me-2"),
                         "Параметры"]),
                html.Div([
                    html.Label("Количество вершин N", className="form-label"),
                    dcc.Slider(id="n-nodes", min=30, max=100000, step=10, value=120,
                               marks={30: "30", 1000: "1000", 3000: "3000",
                                      10000: "10000", 50000: "50000",
                                      100000: "100000"},
                               tooltip={"placement": "bottom",
                                        "always_visible": True}),
                ], className="mb-2"),
                html.Div([
                    html.Label("Плотность связей", className="form-label"),
                    dcc.Slider(id="density", min=0.05, max=0.5, step=0.05,
                               value=0.15,
                               marks={0.05: "0.05", 0.15: "0.15",
                                      0.30: "0.30", 0.50: "0.50"},
                               tooltip={"placement": "bottom",
                                        "always_visible": True}),
                ], className="mb-2"),
                html.Div([
                    html.Label("Доля скрытых тестовых рёбер", className="form-label"),
                    dcc.Slider(id="test-frac", min=0.10, max=0.40, step=0.05,
                               value=0.20,
                               marks={0.10: "10%", 0.20: "20%",
                                      0.30: "30%", 0.40: "40%"},
                               tooltip={"placement": "bottom",
                                        "always_visible": True}),
                ], className="mb-2"),

                html.H6([html.I(className="bi bi-cpu me-2"),
                         "Алгоритмы Link Prediction"]),
                dbc.Checklist(
                    id="algos",
                    options=[
                        {"label": "Common Neighbors (CN)", "value": "CN"},
                        {"label": "Adamic–Adar Index (AA)", "value": "AA"},
                        {"label": "Jaccard Coefficient (JC)", "value": "JC"},
                        {"label": "Preferential Attachment (PA)", "value": "PA"},
                    ],
                    value=["CN", "AA", "JC", "PA"],
                    inline=False,
                ),
                html.H6([html.I(className="bi bi-layout-three-columns me-2"),
                         "Укладка графа (Layout)"]),
                dbc.Select(
                    id="layout-select",
                    options=[
                        {"label": "cose — силовая (по умолчанию)", "value": "cose"},
                        {"label": "circle — круговая", "value": "circle"},
                        {"label": "grid — сетка", "value": "grid"},
                        {"label": "breadthfirst — обход в ширину", "value": "breadthfirst"},
                    ],
                    value="cose",
                ),

                html.Div([
                    html.Label("Seed (для воспроизводимости)", className="form-label mt-2"),
                    dbc.Input(id="seed", type="number", value=42, size="sm"),
                ], className="mt-2"),

                html.H6([html.I(className="bi bi-lightning-charge me-2"),
                         "Действия"]),
                dbc.Button("Запустить симуляцию",
                           id="run-btn", color="success",
                           className="btn-run", n_clicks=0),
                dbc.Button("Экспорт графа в PNG",
                           id="export-btn", color="primary",
                           className="btn-export", n_clicks=0),
                dbc.Button("Справка и формулы",
                           id="help-btn", color="secondary",
                           className="btn-export", n_clicks=0,
                           outline=True),
                dcc.Upload(
                    id="csv-upload",
                    children=dbc.Button("Загрузить CSV", color="secondary",
                                        className="w-100 mt-2", size="sm",
                                        outline=True),
                    accept=".csv,.txt",
                    style={"display": "none"},  # открывается через кнопку
                ),
                html.Div(id="csv-status", className="small text-muted mt-1"),
                html.Div(id="sandbox-status", style={"display": "none"}),
                html.Div(id="sandbox-edit-status", style={"display": "none"}),

                html.Hr(),
                html.Div([
                    html.I(className="bi bi-info-circle me-1"),
                    html.Span("Подсказка: кликни на узел или ребро графа, "
                              "чтобы увидеть его метрики в Инспекторе.",
                              className="small text-muted"),
                ]),
            ],
        ),
        width=3,
        style={"padding": 0},
    )


def build_sandbox_sidebar() -> dbc.Col:
    """Панель отдельной страницы песочницы."""
    return dbc.Col(
        html.Div(
            className="sidebar",
            children=[
                html.H6([html.I(className="bi bi-pencil-square me-2"),
                         "Песочница"]),
                dbc.RadioItems(
                    id="graph-source",
                    options=[{"label": "Создать свой граф", "value": "sandbox"}],
                    value="sandbox",
                    inline=False,
                ),
                html.Label("Количество вершин", className="form-label mt-2"),
                dbc.Input(
                    id="sandbox-nodes",
                    type="number",
                    min=2,
                    max=100000,
                    step=1,
                    value=10,
                    size="sm",
                ),
                dbc.Button(
                    "Создать пустой граф",
                    id="sandbox-create",
                    color="info",
                    className="w-100 mt-2",
                    size="sm",
                ),
                html.Div(id="sandbox-status", className="small text-muted mt-1"),
                html.Div(
                    "Кликните одну вершину, затем другую — ребро "
                    "добавится или удалится. Клик по ребру удаляет его.",
                    className="small text-muted mt-2",
                ),
                html.Div(
                    id="sandbox-edit-status",
                    className="small text-info mt-1",
                ),
                html.H6([html.I(className="bi bi-layout-three-columns me-2"),
                         "Укладка графа"]),
                dbc.Select(
                    id="layout-select",
                    options=[
                        {"label": "cose — силовая", "value": "cose"},
                        {"label": "circle — круговая", "value": "circle"},
                        {"label": "grid — сетка", "value": "grid"},
                        {"label": "breadthfirst — обход в ширину",
                         "value": "breadthfirst"},
                    ],
                    value="cose",
                ),
                html.H6([html.I(className="bi bi-lightning-charge me-2"),
                         "Действия"]),
                dbc.Button(
                    "Запустить анализ",
                    id="run-btn",
                    color="success",
                    className="btn-run",
                    n_clicks=0,
                ),
                dbc.Button(
                    "Экспорт графа в PNG",
                    id="export-btn",
                    color="primary",
                    className="btn-export",
                    n_clicks=0,
                ),
                dbc.Button(
                    "Справка и формулы",
                    id="help-btn",
                    color="secondary",
                    className="btn-export",
                    n_clicks=0,
                    outline=True,
                ),
                dcc.Upload(
                    id="csv-upload",
                    style={"display": "none"},
                ),
                dcc.Input(id="n-nodes", value=120, style={"display": "none"}),
                dcc.Input(id="density", value=0.15, style={"display": "none"}),
                dcc.Input(id="test-frac", value=0.2, style={"display": "none"}),
                dcc.Input(id="seed", value=42, style={"display": "none"}),
                dcc.Checklist(
                    id="algos",
                    options=[
                        {"label": "CN", "value": "CN"},
                        {"label": "AA", "value": "AA"},
                        {"label": "JC", "value": "JC"},
                        {"label": "PA", "value": "PA"},
                    ],
                    value=["CN", "AA", "JC", "PA"],
                    style={"display": "none"},
                ),
            ],
        ),
        width=3,
        style={"padding": 0},
    )


def build_cyto_panel(mode: str = "generator") -> dbc.Col:
    """Центральная панель с dash-cytoscape."""
    return dbc.Col(
        width=6,
        children=[
            html.Div(
                className="cy-container",
                children=[
                    html.Div(
                        className="cy-toolbar",
                        children=[
                            html.Span([
                                html.I(className="bi bi-graph-up me-2"),
                                html.B("Граф социальной сети"),
                                " — существующие рёбра серые, ",
                                html.Span("предсказанные TP — зелёные",
                                          style={"color": COLOR_TP, "fontWeight": "600"}),
                                ", ",
                                html.Span("FP — красные",
                                          style={"color": COLOR_FP, "fontWeight": "600"}),
                            ]),
                            html.Span(id="cy-stats", className="text-muted"),
                        ],
                    ),
                    cyto.Cytoscape(
                        id="cytoscape",
                        layout={"name": "cose",
                                "animate": False,
                                "nodeRepulsion": 8000,
                                "idealEdgeLength": 50,
                                "nodeOverlap": 20,
                                "padding": 10},
                        elements=[],
                        style={"width": "100%", "height": "calc(70vh - 40px)"},
                        stylesheet=CYTO_STYLESHEET,
                        minZoom=0.2,
                        maxZoom=3.0,
                        responsive=True,
                        userPanningEnabled=True,
                        userZoomingEnabled=True,
                        boxSelectionEnabled=True,
                    ),
                    dcc.Store(id="cy-png-store"),  # сюда приходит PNG из cytoscape
                ],
            ),
            html.Div(
                id="status-banner",
                className="status-banner mt-2",
                children=(
                    "Нажмите «Запустить анализ» для инициализации."
                    if mode == "sandbox"
                    else "Нажмите «Запустить симуляцию» для инициализации."
                ),
            ),
        ],
    )


def build_inspector() -> dbc.Col:
    """Правая панель — Инспектор элемента."""
    return dbc.Col(
        width=3,
        children=[
            html.Div(
                className="inspector-card",
                children=[
                    html.H6([html.I(className="bi bi-search me-2"),
                             "Инспектор элемента"]),
                    html.Div(id="inspector-content",
                             className="inspector-empty",
                             children="Кликните на узел или ребро графа, "
                                      "чтобы увидеть метрики."),
                    html.Hr(),
                    html.H6([html.I(className="bi bi-bar-chart me-2"),
                             "Сводка по графу"]),
                    html.Div(id="graph-summary"),
                ],
            ),
        ],
        style={"padding": 0},
    )


def build_metrics_cards(profiles: Dict[str, AlgoProfile] | None) -> List[dbc.Card]:
    """Карточки верхнего уровня — AUC лучшего алгоритма, кол-во узлов и т.д."""
    if not profiles:
        return []
    best_name = max(profiles, key=lambda k: profiles[k].auc)
    best = profiles[best_name]
    cards = [
        {"label": "Лучший алгоритм", "value": best_name},
        {"label": "ROC-AUC", "value": f"{best.auc:.4f}"},
        {"label": "PR-AUC", "value": f"{best.pr_auc:.4f}"},
        {"label": "Precision@10", "value": f"{best.precision_at_10:.3f}"},
    ]
    return [
        dbc.Card(
            dbc.CardBody([
                html.Div(c["label"], className="label"),
                html.Div(c["value"], className="value"),
            ]),
            className="metric-card",
        ) for c in cards
    ]


def build_tabs() -> dbc.Tabs:
    """Вкладки аналитики под графом."""
    return dbc.Tabs(
        [
            dbc.Tab(
                label="Качество предсказаний (ROC / PR / Precision@K)",
                tab_id="tab-quality",
                children=[
                    dbc.Row(id="metrics-cards-row", className="mb-3 mt-3"),
                    dcc.Graph(id="roc-graph", style={"height": "55vh"}),
                    html.H6("Сводная таблица метрик", className="mt-3"),
                    html.Div(id="metrics-table-container"),
                ],
            ),
            dbc.Tab(
                label="Профилирование производительности",
                tab_id="tab-profile",
                children=[
                    dbc.Row([
                        dbc.Col(dcc.Graph(id="time-graph", style={"height": "40vh"}), width=6),
                        dbc.Col(dcc.Graph(id="memory-graph", style={"height": "40vh"}), width=6),
                    ], className="mt-3"),
                    html.H6("Масштабируемость: время vs N вершин", className="mt-4"),
                    dcc.Graph(id="scalability-graph", style={"height": "45vh"}),
                    html.Div(id="scalability-note", className="small text-muted mt-1"),
                ],
            ),
        ],
        id="tabs",
        active_tab="tab-quality",
    )


def build_header() -> html.Div:
    """Заголовок, общий для обеих страниц."""
    return html.Div(
        className="app-header",
        children=[
            html.H1([
                html.I(className="bi bi-share-fill me-2"),
                "Link Prediction — симуляция и профилирование",
            ]),
            html.Div(
                "Алгоритмы Common Neighbors · Adamic–Adar · Jaccard · "
                "Preferential Attachment — на синтетических социальных графах",
                className="subtitle",
            ),
        ],
    )


def build_generator_page() -> html.Div:
    """Страница генерации и анализа синтетических графов."""
    return html.Div([
        build_header(),
        dbc.Row(
            [build_sidebar(), build_cyto_panel(), build_inspector()],
            className="mt-2",
        ),
        dbc.Row(
            dbc.Col(build_tabs(), width=12),
            className="mt-2",
        ),
    ])


def build_sandbox_page() -> html.Div:
    """Страница интерактивной песочницы."""
    return html.Div([
        build_header(),
        dbc.Row(
            [build_sandbox_sidebar(), build_cyto_panel("sandbox"),
             build_inspector()],
            className="mt-2",
        ),
        dbc.Row(
            dbc.Col(build_tabs(), width=12),
            className="mt-2",
        ),
    ])


app.layout = dbc.Container(
    fluid=True,
    style={"padding": "0 12px"},
    children=[
        dcc.Location(id="url", refresh=False),
        html.Div(
            [
                dcc.Link("Генерация графов", href="/", className="me-3"),
                dcc.Link("Песочница", href="/sandbox"),
            ],
            className="page-nav py-2",
        ),
        html.Div(id="page-content"),
        dcc.Store(id="graph-store", data={"initialized": False}),
        dcc.Store(id="profiles-store", data={}),
        dcc.Store(id="predicted-edges-store", data={}),
        dcc.Store(id="communities-store", data={}),
        dcc.Store(id="sandbox-store", data={}),
        dcc.Store(id="sandbox-edit-store", data={}),
        dcc.Store(id="sandbox-selection", data={}),
        dbc.Modal(
            [
                dbc.ModalHeader(dbc.ModalTitle("Справка по модели и формулам")),
                dbc.ModalBody(
                    dcc.Markdown(
                        """
### Что рассчитывает приложение

Приложение скрывает часть рёбер графа, затем оценивает, сможет ли алгоритм
найти эти скрытые рёбра. Скрытые рёбра называются **позитивами**, а случайные
пары вершин без ребра — **негативами**.

### Модель графа

- **Barabási–Albert (BA)**: новые вершины чаще соединяются с уже популярными
  вершинами. Параметр `m` определяется плотностью и ограничен для стабильной
  работы.
- **Watts–Strogatz (WS)**: вершины сначала образуют регулярное кольцо, затем
  часть связей случайно перепутывается.

### Алгоритмы предсказания связей

Для пары вершин `u` и `v` обозначим `Γ(u)` множество соседей вершины `u`.

**Common Neighbors (CN)** — число общих соседей:

$$
s_{CN}(u,v)=|\\Gamma(u)\\cap\\Gamma(v)|
$$

Чем больше общих соседей, тем вероятнее связь.

**Adamic–Adar (AA)** — общие соседей взвешиваются обратно пропорционально
логарифму их степени:

$$
s_{AA}(u,v)=\\sum_{w\\in\\Gamma(u)\\cap\\Gamma(v)}
\\frac{1}{\\log(\\deg(w))}
$$

Редкие общие соседей получают больший вес.

**Jaccard (JC)** — доля общих соседей среди всех соседей двух вершин:

$$
s_{JC}(u,v)=
\\frac{|\\Gamma(u)\\cap\\Gamma(v)|}
{|\\Gamma(u)\\cup\\Gamma(v)|}
$$

**Preferential Attachment (PA)** — произведение степеней вершин:

$$
s_{PA}(u,v)=\\deg(u)\\cdot\\deg(v)
$$

Этот алгоритм предпочитает пары, где обе вершины имеют много связей.

### Разделение на train и test

Случайно выбирается доля `test-frac` рёбер. В коде используется целая часть
произведения:

$$
N_{test}=\\lfloor E\\cdot test\\_frac\\rfloor
$$

Они удаляются из обучающего графа и становятся истинными позитивами.
Для проверки также создаётся такое же число случайных пар без ребра —
истинных негативов.

Если тестовая выборка получается меньше пяти рёбер, приложение берёт до пяти
рёбер. Это защищает метрики от пустого или слишком маленького теста.

### Метрики качества

**ROC-AUC** показывает, насколько часто позитив получает больший score, чем
негатив:

$$
ROC\\!-AUC =
\\frac{\\#(s_{pos}>s_{neg})+0.5\\cdot\\#(s_{pos}=s_{neg})}
{N_{pos}N_{neg}}
$$

Значение `0.5` соответствует случайному угадыванию, `1.0` — идеальному
разделению.

**PR-AUC** — average precision. Сначала пары сортируются по score от большего
к меньшему, затем для каждого позитивного результата рассчитывается precision:

$$
AP=\\sum_n (R_n-R_{n-1})P_n
$$

**Precision@10** — доля истинных позитивов среди 10 пар с самым высоким score:

$$
Precision@10=\\frac{TP_{top10}}{10}
$$

### Параметры управления

- **Количество вершин N** — размер синтетического графа.
- **Плотность связей** — влияет на число связей у каждой новой вершины.
- **Доля скрытых рёбер** — сколько рёбер удаляется для теста.
- **Seed** — начальное число генератора случайных чисел. Одинаковый seed,
  параметры и источник дают одинаковый граф и одинаковый результат.
- **Алгоритмы** — можно выбрать только нужные меры для ускорения расчёта.

### Как читать граф

- серые рёбра — рёбра обучающего графа;
- зелёные пунктирные рёбра — True Positive;
- красные пунктирные рёбра — False Positive;
- размер узла зависит от его степени;
- цвет узла показывает сообщество.

Для больших графов на экране показывается выборка узлов и рёбер.
Для скорости качество алгоритмов рассчитывается по 3000 позитивным и 3000
негативным парам. Полный граф остаётся доступным в инспекторе и сводке.
                        """,
                        mathjax=True,
                        style={"fontSize": "0.95rem"},
                    )
                ),
                dbc.ModalFooter(
                    dbc.Button("Закрыть", id="help-close", color="primary")
                ),
            ],
            id="help-modal",
            is_open=False,
            size="xl",
            scrollable=True,
            centered=True,
        ),
    ],
)


@app.callback(
    Output("page-content", "children"),
    Input("url", "pathname"),
)
def render_page(pathname):
    """Переключает отдельные страницы генерации и песочницы."""
    if pathname == "/sandbox":
        return build_sandbox_page()
    return build_generator_page()


@app.callback(
    Output("help-modal", "is_open"),
    Input("help-btn", "n_clicks"),
    Input("help-close", "n_clicks"),
    State("help-modal", "is_open"),
    prevent_initial_call=True,
)
def toggle_help(help_clicks, close_clicks, is_open):
    """Открывает или закрывает справку."""
    if ctx.triggered_id == "help-btn":
        return True
    if ctx.triggered_id == "help-close":
        return False
    return is_open


@app.callback(
    Output("sandbox-store", "data"),
    Output("sandbox-status", "children"),
    Input("sandbox-create", "n_clicks"),
    State("sandbox-nodes", "value"),
    prevent_initial_call=True,
)
def create_sandbox_graph(n_clicks, n_nodes):
    """Создаёт пустой граф для интерактивного редактирования."""
    try:
        node_count = int(n_nodes or 10)
        if node_count < 2 or node_count > 100000:
            raise ValueError("Количество вершин должно быть от 2 до 100000.")
        return (
            {
                "version": int(n_clicks or 1),
                "n_nodes": node_count,
                "edges": [],
            },
            f"Пустой граф готов: {node_count} вершин.",
        )
    except (TypeError, ValueError) as exc:
        return {}, f"Ошибка: {exc}"


@lru_cache(maxsize=1)
def get_synthetic_graph(graph_source: str, n_nodes: int, density: float,
                        seed: int) -> nx.Graph:
    """Кэширует генерацию, чтобы смена укладки не повторяла тяжёлый расчёт."""
    if graph_source == "ws":
        return generate_watts_strogatz(
            n_nodes,
            k=density_to_k_ws(n_nodes, density),
            p=0.15,
            seed=seed,
        )
    return generate_barabasi_albert(
        n_nodes,
        m=density_to_m(n_nodes, density),
        seed=seed,
    )


def current_sandbox_data(base_data: Dict[str, Any],
                         edit_data: Dict[str, Any]) -> Dict[str, Any]:
    """Выбирает актуальную интерактивную версию песочницы."""
    if (
        edit_data
        and base_data
        and edit_data.get("base_version") == base_data.get("version")
    ):
        return edit_data
    return base_data


@app.callback(
    Output("sandbox-edit-store", "data"),
    Output("sandbox-selection", "data"),
    Output("sandbox-edit-status", "children"),
    Input("cytoscape", "tapNodeData"),
    Input("cytoscape", "tapEdgeData"),
    State("graph-source", "value"),
    State("sandbox-store", "data"),
    State("sandbox-edit-store", "data"),
    State("sandbox-selection", "data"),
    prevent_initial_call=True,
)
def edit_sandbox_graph(node_data, edge_data, graph_source, base_data,
                       edit_data, selection):
    """Добавляет ребро двумя кликами или удаляет ребро кликом."""
    if graph_source != "sandbox":
        return no_update, no_update, no_update
    current = current_sandbox_data(base_data, edit_data)
    if not current or "n_nodes" not in current:
        return no_update, no_update, "Сначала создайте пустой граф."

    trigger = ctx.triggered[0]["prop_id"]
    edges = [tuple(edge) for edge in current.get("edges", [])]
    selection = selection or {}
    if trigger.endswith("tapEdgeData"):
        if not edge_data:
            return no_update, no_update, no_update
        try:
            edge = (int(edge_data["source"]), int(edge_data["target"]))
        except (KeyError, TypeError, ValueError):
            return no_update, no_update, "Не удалось прочитать ребро."
        key = tuple(sorted(edge))
        filtered = [item for item in edges if tuple(sorted(item)) != key]
        if len(filtered) == len(edges):
            return no_update, no_update, "Такого ребра нет."
        edit_store = {
            "base_version": base_data.get("version"),
            "n_nodes": current["n_nodes"],
            "edges": [list(item) for item in filtered],
        }
        return (
            edit_store,
            {},
            f"Ребро {edge[0]}–{edge[1]} удалено.",
        )

    if not node_data:
        return no_update, no_update, no_update
    try:
        node = int(node_data["id"])
    except (KeyError, TypeError, ValueError):
        return no_update, no_update, "Не удалось прочитать вершину."
    previous = selection.get("node")
    if previous is None:
        return no_update, {"node": node}, (
            f"Выбрана вершина {node}. Кликните другую вершину."
        )
    if previous == node:
        return no_update, {}, "Выбор сброшен."

    key = tuple(sorted((previous, node)))
    if key in [tuple(sorted(item)) for item in edges]:
        edges = [item for item in edges if tuple(sorted(item)) != key]
        action = f"Ребро {previous}–{node} удалено."
    else:
        edges.append(key)
        action = f"Ребро {previous}–{node} добавлено."
    edit_store = {
        "base_version": base_data.get("version"),
        "n_nodes": current["n_nodes"],
        "edges": [list(item) for item in edges],
    }
    return edit_store, {}, action


@lru_cache(maxsize=8)
def calculate_profiles(graph_source: str, n_nodes: int, density: float,
                       test_frac: float, seed: int, algo_tuple: Tuple[str, ...],
                       edge_tuple: Tuple[Tuple[int, int], ...]) -> Dict[str, Any]:
    """Кэширует полный расчёт, чтобы повторный запуск был мгновенным."""
    if graph_source in ("csv", "sandbox"):
        G = nx.Graph()
        if graph_source == "sandbox":
            G.add_nodes_from(range(n_nodes))
        G.add_edges_from(edge_tuple)
    else:
        G = get_synthetic_graph(
            graph_source, n_nodes, density, seed,
        )
    G_train, test_edges = split_edges(
        G, test_frac=test_frac, seed=seed,
    )
    neg_edges = sample_negative_pairs(
        G_train, n=len(test_edges), seed=seed,
    )

    profiles: Dict[str, AlgoProfile] = {}
    for algo_name in algo_tuple:
        if algo_name in ALGORITHMS:
            profiles[algo_name] = profile_algorithm(
                algo_name,
                ALGORITHMS[algo_name],
                G_train,
                test_edges,
                neg_edges,
                max_pairs=3000,
            )

    communities = compute_communities(G)
    predicted = top_predictions(
        G_train,
        profiles,
        test_edges,
        neg_edges,
        top_k=20,
        algo_name=max(profiles, key=lambda k: profiles[k].auc)
        if profiles else None,
    )
    profiles_data = {
        name: {
            "name": p.name,
            "time_ms": p.time_ms,
            "peak_memory_kb": p.peak_memory_kb,
            "auc": p.auc,
            "pr_auc": p.pr_auc,
            "precision_at_10": p.precision_at_10,
            "pos_scores": p.pos_scores.tolist()
            if p.pos_scores is not None else [],
            "neg_scores": p.neg_scores.tolist()
            if p.neg_scores is not None else [],
        } for name, p in profiles.items()
    }
    predicted_data = {
        f"{u}-{v}": {"u": u, "v": v, "kind": kind, "score": score}
        for (u, v), (kind, score) in predicted.items()
    }
    communities_data = {
        str(node): int(community)
        for node, community in communities.items()
    }
    best = max(profiles, key=lambda k: profiles[k].auc) if profiles else ""
    banner = (
        f"Граф: {G.number_of_nodes()} узлов, {G.number_of_edges()} рёбер, "
        f"train={G_train.number_of_edges()}, test={len(test_edges)}, "
        f"neg={len(neg_edges)} | Алгоритмов: {len(profiles)}"
    )
    if best:
        banner += f" | Лучший по AUC: {best} ({profiles[best].auc:.4f})"
    return {
        "profiles": profiles_data,
        "predicted": predicted_data,
        "communities": communities_data,
        "banner": banner,
    }


# ============================================================
# 3.  CALLBACK: Триггер загрузки CSV
# ============================================================
@app.callback(
    Output("csv-upload", "contents"),
    Input("graph-source", "value"),
    State("csv-upload", "contents"),
    prevent_initial_call=True,
)
def open_csv_upload(graph_source: str, current_contents):
    """Когда выбрана опция CSV, не делаем ничего (пользователь должен нажать
    на кнопку «Загрузить CSV» — но Upload-компонент обрабатывает файлы
    автоматически через свою внутреннюю кнопку). Здесь мы не вмешиваемся.
    """
    return no_update


@app.callback(
    Output("csv-status", "children"),
    Input("csv-upload", "contents"),
    prevent_initial_call=True,
)
def handle_csv_upload(contents):
    """Обрабатывает загруженный CSV и кладёт граф в store."""
    if not contents:
        return no_update
    try:
        content_type, content_string = contents.split(",")
        decoded = base64.b64decode(content_string)
        G = load_graph_from_csv(io.BytesIO(decoded))
        return f"Загружен граф: {G.number_of_nodes()} узлов, {G.number_of_edges()} рёбер."
    except Exception as e:
        return f"Ошибка: {e}"


# ============================================================
# 4.  CALLBACK: Запуск симуляции
# ============================================================
@app.callback(
    Output("graph-store", "data"),
    Output("profiles-store", "data"),
    Output("predicted-edges-store", "data"),
    Output("communities-store", "data"),
    Output("status-banner", "children"),
    Input("run-btn", "n_clicks"),
    Input("csv-upload", "contents"),
    State("graph-source", "value"),
    State("n-nodes", "value"),
    State("density", "value"),
    State("test-frac", "value"),
    State("algos", "value"),
    State("seed", "value"),
    State("sandbox-store", "data"),
    State("sandbox-edit-store", "data"),
    prevent_initial_call=True,
)
def run_simulation(n_clicks, csv_contents, graph_source, n_nodes,
                   density, test_frac, algos, seed, sandbox_base,
                   sandbox_edit):
    """Быстро готовит граф и запускает отдельный расчёт алгоритмов."""
    if not algos:
        return (no_update, no_update, no_update, no_update,
                "Выберите хотя бы один алгоритм.")
    try:
        # ---- 1. Генерация графа ----
        if graph_source == "csv" and csv_contents:
            content_type, content_string = csv_contents.split(",")
            decoded = base64.b64decode(content_string)
            G = load_graph_from_csv(io.BytesIO(decoded))
        elif graph_source == "csv" and not csv_contents:
            return (no_update, no_update, no_update, no_update,
                    "Загрузите CSV-файл через кнопку выше.")
        elif graph_source == "sandbox":
            sandbox_data = current_sandbox_data(sandbox_base, sandbox_edit)
            if not sandbox_data or "n_nodes" not in sandbox_data:
                if n_clicks == 0:
                    return (no_update, no_update, no_update, no_update,
                            no_update)
                return (no_update, no_update, no_update, no_update,
                        "Сначала примените свой граф в песочнице.")
            G = nx.Graph()
            G.add_nodes_from(range(int(sandbox_data["n_nodes"])))
            G.add_edges_from(sandbox_data.get("edges", []))
        else:
            G = get_synthetic_graph(graph_source, n_nodes, density, seed)

        # Быстро считаем размеры тестовой выборки без копирования графа.
        edge_count = G.number_of_edges()
        n_test = int(edge_count * test_frac)
        if n_test < 5:
            n_test = min(5, max(0, edge_count - 1))
        graph_data = {
            "initialized": True,
            "n_nodes": G.number_of_nodes(),
            "n_edges": G.number_of_edges(),
            "n_train_edges": edge_count - n_test,
            "n_test_edges": n_test,
            "n_neg": n_test,
            "graph_source": graph_source,
            "density": float(density),
            "test_frac": float(test_frac),
            "seed": int(seed),
            "algos": list(algos),
        }
        if graph_source in ("csv", "sandbox"):
            graph_data["edges"] = [
                [int(u), int(v)] for u, v in G.edges()
            ]
        banner = (
            f"Граф подготовлен: {G.number_of_nodes()} узлов, "
            f"{G.number_of_edges()} рёбер. Расчёт алгоритмов..."
        )
        return graph_data, {}, {}, {}, banner

    except Exception as e:
        return (no_update, no_update, no_update, no_update,
                f"Ошибка симуляции: {e}")


@app.callback(
    Output("profiles-store", "data", allow_duplicate=True),
    Output("predicted-edges-store", "data", allow_duplicate=True),
    Output("communities-store", "data", allow_duplicate=True),
    Output("status-banner", "children", allow_duplicate=True),
    Input("graph-store", "data"),
    prevent_initial_call=True,
)
def run_profiles(graph_data):
    """Профилирует алгоритмы после быстрой отрисовки графа."""
    if not graph_data or not graph_data.get("initialized"):
        return no_update, no_update, no_update, no_update
    algos = graph_data.get("algos", [])
    if not algos:
        return no_update, no_update, no_update, "Выберите хотя бы один алгоритм."
    try:
        result = calculate_profiles(
            graph_data["graph_source"],
            graph_data["n_nodes"],
            graph_data["density"],
            graph_data["test_frac"],
            graph_data["seed"],
            tuple(algos),
            tuple(tuple(edge) for edge in graph_data.get("edges", [])),
        )
        return (
            result["profiles"],
            result["predicted"],
            result["communities"],
            result["banner"],
        )
    except Exception as e:
        return no_update, no_update, no_update, f"Ошибка профилирования: {e}"


# ============================================================
# 5.  CALLBACK: Отрисовка графа в Cytoscape
# ============================================================
@app.callback(
    Output("cytoscape", "elements"),
    Output("cytoscape", "layout"),
    Output("cy-stats", "children"),
    Input("graph-store", "data"),
    Input("predicted-edges-store", "data"),
    Input("communities-store", "data"),
    Input("sandbox-store", "data"),
    Input("sandbox-edit-store", "data"),
    Input("layout-select", "value"),
    Input("graph-source", "value"),
    State("n-nodes", "value"),
    State("density", "value"),
    State("seed", "value"),
)
def update_cytoscape(graph_data, predicted_data, communities_data,
                     sandbox_base, sandbox_edit, layout_name, graph_source,
                     n_nodes, density, seed):
    """Перестраивает elements графа при изменении состояния."""
    if graph_source == "sandbox":
        sandbox_data = current_sandbox_data(sandbox_base, sandbox_edit)
        if not sandbox_data or "n_nodes" not in sandbox_data:
            return [], {"name": layout_name, "animate": False}, ""
        G = nx.Graph()
        G.add_nodes_from(range(int(sandbox_data["n_nodes"])))
        G.add_edges_from(sandbox_data.get("edges", []))
        G_train = G
        communities = {}
        predicted_edges = {}
    elif not graph_data or not graph_data.get("initialized"):
        return [], {"name": layout_name, "animate": False}, ""
    else:
        graph_source = graph_data["graph_source"]
        if graph_source == "csv":
            G = nx.Graph()
            G.add_edges_from(graph_data.get("edges", []))
        else:
            G = get_synthetic_graph(
                graph_source,
                graph_data["n_nodes"],
                graph_data["density"],
                graph_data["seed"],
            )
        if predicted_data:
            G_train, _ = split_edges(G, test_frac=graph_data["test_frac"],
                                     seed=graph_data["seed"])
        else:
            G_train = G
        communities = {int(k): int(v) for k, v in communities_data.items()}
        predicted_edges = {}
        for key, info in predicted_data.items():
            predicted_edges[(info["u"], info["v"])] = (
                info["kind"], info["score"],
            )

    elements = build_cytoscape_elements(
        G_train, communities, predicted_edges,
        max_display_nodes=2500, max_display_edges=15000,
    )

    stats = (f"Узлов: {G.number_of_nodes()} | "
             f"Рёбер: {G.number_of_edges()} | "
             f"Сообществ: {len(set(communities.values()))}")
    if layout_name == "concentric":
        layout_name = "circle"
    layout = {
        "name": layout_name,
        "animate": False,
        "padding": 10,
        # Для cose — дополнительные параметры
        **({"nodeRepulsion": 8000, "idealEdgeLength": 50, "nodeOverlap": 20}
           if layout_name == "cose" else {}),
        **({"spacingFactor": 1.2}
           if layout_name in ("circle", "breadthfirst") else {}),
        **({"minNodeSpacing": 20}
           if layout_name == "grid" else {}),
    }
    return elements, layout, stats


# ============================================================
# 6.  CALLBACK: Клик по элементу → Инспектор
# ============================================================
@app.callback(
    Output("inspector-content", "children"),
    Output("graph-summary", "children"),
    Input("cytoscape", "tapNodeData"),
    Input("cytoscape", "tapEdgeData"),
    State("graph-store", "data"),
    State("n-nodes", "value"),
    State("density", "value"),
    State("seed", "value"),
    State("graph-source", "value"),
    State("sandbox-store", "data"),
    State("sandbox-edit-store", "data"),
    prevent_initial_call=True,
)
def on_element_click(node_data, edge_data, graph_data, n_nodes, density, seed,
                     graph_source, sandbox_base, sandbox_edit):
    """Обработчик клика: показывает метрики узла или ребра в Инспекторе."""
    if graph_source == "sandbox":
        sandbox_data = current_sandbox_data(sandbox_base, sandbox_edit)
        if not sandbox_data or "n_nodes" not in sandbox_data:
            return no_update, no_update
        G = nx.Graph()
        G.add_nodes_from(range(int(sandbox_data["n_nodes"])))
        G.add_edges_from(sandbox_data.get("edges", []))
        graph_data = {
            "n_nodes": G.number_of_nodes(),
            "n_edges": G.number_of_edges(),
            "n_train_edges": G.number_of_edges(),
            "n_test_edges": 0,
            "n_neg": 0,
            "graph_source": "sandbox",
        }
        G_for_inspect = G
    elif not graph_data or not graph_data.get("initialized"):
        return no_update, no_update
    else:
        # Восстановить граф по сохранённым параметрам запуска.
        graph_source = graph_data["graph_source"]
        if graph_source == "csv":
            G = nx.Graph()
            G.add_edges_from(graph_data.get("edges", []))
        else:
            G = get_synthetic_graph(
                graph_source,
                graph_data["n_nodes"],
                graph_data["density"],
                graph_data["seed"],
            )
        G_train, _ = split_edges(G, test_frac=graph_data["test_frac"],
                                 seed=graph_data["seed"])
        G_for_inspect = G_train

    inspector_content = []
    if node_data:
        # Клик по узлу
        try:
            node_id = int(node_data.get("id"))
        except (TypeError, ValueError):
            return no_update, no_update
        info = inspect_node(G_for_inspect, node_id)
        if not info:
            inspector_content = [html.Div("Узел не найден.", className="text-muted")]
        else:
            # Сводка по узлу
            inspector_content = [
                html.Div([
                    html.Span("ID узла", className="k"),
                    html.Span(str(info["node"]), className="v"),
                ], className="inspector-row"),
                html.Div([
                    html.Span("Степень", className="k"),
                    html.Span(str(info["degree"]), className="v"),
                ], className="inspector-row"),
                html.Div([
                    html.Span("Кл. коэффициент", className="k"),
                    html.Span(f"{info['clustering']:.4f}", className="v"),
                ], className="inspector-row"),
                html.Div([
                    html.Span("Соседей", className="k"),
                    html.Span(str(len(info["neighbors"])), className="v"),
                ], className="inspector-row"),
                html.Hr(),
                html.H6("Скоры Link Prediction (топ-5 соседей-кандидатов)"),
            ]
            # Для каждого алгоритма показываем топ-5 кандидатов
            for algo, scores_dict in info["scores"].items():
                if not scores_dict:
                    continue
                top5 = sorted(scores_dict.items(), key=lambda kv: -kv[1])[:5]
                inspector_content.append(
                    html.Div([
                        html.Span(f"{algo}", className="k"),
                        html.Span(
                            ", ".join(f"{n}:{s:.3f}" for n, s in top5),
                            className="v",
                            style={"fontSize": "0.75rem"},
                        ),
                    ], className="inspector-row")
                )
    elif edge_data:
        # Клик по ребру
        try:
            source_id = int(edge_data.get("source"))
            target_id = int(edge_data.get("target"))
        except (TypeError, ValueError):
            return no_update, no_update
        info = inspect_edge(G_for_inspect, source_id, target_id)
        kind = edge_data.get("kind", "existing")
        kind_label = {"existing": "существующее", "TP": "True Positive",
                      "FP": "False Positive"}.get(kind, kind)
        kind_color = {"existing": COLOR_EXISTING, "TP": COLOR_TP,
                      "FP": COLOR_FP}.get(kind, COLOR_EXISTING)
        inspector_content = [
            html.Div([
                html.Span("Ребро", className="k"),
                html.Span(f"{source_id} ↔ {target_id}", className="v"),
            ], className="inspector-row"),
            html.Div([
                html.Span("Тип", className="k"),
                html.Span(kind_label, className="v",
                          style={"color": kind_color, "fontWeight": "700"}),
            ], className="inspector-row"),
            html.Div([
                html.Span("Существует в графе", className="k"),
                html.Span("Да" if info["exists"] else "Нет", className="v"),
            ], className="inspector-row"),
            html.Hr(),
            html.H6("Скоры Link Prediction"),
        ]
        for algo, score in info["scores"].items():
            inspector_content.append(
                html.Div([
                    html.Span(algo, className="k"),
                    html.Span(f"{score:.4f}", className="v"),
                ], className="inspector-row")
            )

    # Сводка по графу
    summary_content = [
        html.Div([
            html.Span("Узлов", className="k"),
            html.Span(str(graph_data["n_nodes"]), className="v"),
        ], className="inspector-row"),
        html.Div([
            html.Span("Рёбер (всего)", className="k"),
            html.Span(str(graph_data["n_edges"]), className="v"),
        ], className="inspector-row"),
        html.Div([
            html.Span("Train рёбер", className="k"),
            html.Span(str(graph_data["n_train_edges"]), className="v"),
        ], className="inspector-row"),
        html.Div([
            html.Span("Test рёбер", className="k"),
            html.Span(str(graph_data["n_test_edges"]), className="v"),
        ], className="inspector-row"),
        html.Div([
            html.Span("Негативных пар", className="k"),
            html.Span(str(graph_data["n_neg"]), className="v"),
        ], className="inspector-row"),
        html.Div([
            html.Span("Модель", className="k"),
            html.Span(graph_data["graph_source"].upper(), className="v"),
        ], className="inspector-row"),
    ]
    return inspector_content, summary_content


# ============================================================
# 7.  CALLBACK: Вкладка «Качество предсказаний»
# ============================================================
@app.callback(
    Output("metrics-cards-row", "children"),
    Output("roc-graph", "figure"),
    Output("metrics-table-container", "children"),
    Input("profiles-store", "data"),
    prevent_initial_call=True,
)
def update_quality_tab(profiles_data):
    """Строит ROC-кривые и таблицу метрик."""
    if not profiles_data:
        return [], go.Figure(), []

    profiles: Dict[str, AlgoProfile] = {}
    for name, d in profiles_data.items():
        p = AlgoProfile(
            name=name,
            time_ms=d["time_ms"],
            peak_memory_kb=d["peak_memory_kb"],
            auc=d["auc"],
            pr_auc=d["pr_auc"],
            precision_at_10=d["precision_at_10"],
            pos_scores=np.array(d["pos_scores"]) if d["pos_scores"] else np.array([]),
            neg_scores=np.array(d["neg_scores"]) if d["neg_scores"] else np.array([]),
        )
        profiles[name] = p

    # ---- Карточки ----
    cards = build_metrics_cards(profiles)

    # ---- ROC-кривые ----
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode="lines",
        line=dict(dash="dash", color="#95a5a6", width=1),
        name="Random (AUC=0.5)",
        showlegend=True,
    ))
    for i, (name, p) in enumerate(profiles.items()):
        if p.pos_scores is None or len(p.pos_scores) == 0:
            continue
        fpr, tpr = roc_curve_points(p.pos_scores, p.neg_scores, n_thr=100)
        fig.add_trace(go.Scatter(
            x=fpr, y=tpr,
            mode="lines",
            line=dict(color=PLOTLY_PALETTE[i % len(PLOTLY_PALETTE)], width=2.5),
            name=f"{name} (AUC={p.auc:.4f})",
            hovertemplate=f"<b>{name}</b><br>FPR={{{{x:.3f}}}}<br>"
                          f"TPR={{{{y:.3f}}}}<br>AUC={p.auc:.4f}<extra></extra>",
        ))
    fig.update_layout(
        title="ROC-кривые алгоритмов Link Prediction",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        legend=dict(x=0.98, y=0.02, xanchor="right", yanchor="bottom",
                    bgcolor="rgba(255,255,255,0.85)"),
        template="plotly_white",
        margin=dict(l=50, r=20, t=50, b=40),
        height=450,
    )

    # ---- Таблица ----
    rows = []
    for name, p in profiles.items():
        rows.append({
            "Алгоритм": name,
            "ROC-AUC": f"{p.auc:.4f}",
            "PR-AUC": f"{p.pr_auc:.4f}",
            "Precision@10": f"{p.precision_at_10:.3f}",
            "Время, мс": f"{p.time_ms:.2f}",
            "Память, КБ": f"{p.peak_memory_kb:.1f}",
        })
    df = pd.DataFrame(rows).sort_values("ROC-AUC", ascending=False)
    table = dash_table.DataTable(
        data=df.to_dict("records"),
        columns=[{"name": c, "id": c} for c in df.columns],
        style_table={"overflowX": "auto", "border": "1px solid #dee2e6"},
        style_header={
            "backgroundColor": COLOR_PRIMARY, "color": "white",
            "fontWeight": "bold", "textAlign": "center",
            "border": "1px solid #1a252f",
        },
        style_cell={
            "textAlign": "center", "padding": "6px",
            "fontFamily": "monospace", "fontSize": "0.85rem",
        },
        style_data_conditional=[
            {"if": {"row_index": "odd"}, "backgroundColor": "#f8f9fa"},
            {"if": {"column_id": "ROC-AUC"},
             "backgroundColor": "#ecf0f1", "fontWeight": "bold"},
        ],
    )
    return cards, fig, table


# ============================================================
# 8.  CALLBACK: Вкладка «Профилирование»
# ============================================================
@app.callback(
    Output("time-graph", "figure"),
    Output("memory-graph", "figure"),
    Output("scalability-graph", "figure"),
    Output("scalability-note", "children"),
    Input("profiles-store", "data"),
    Input("graph-store", "data"),
    State("algos", "value"),
    State("graph-source", "value"),
    State("density", "value"),
    State("test-frac", "value"),
    prevent_initial_call=True,
)
def update_profile_tab(profiles_data, graph_data, algos,
                       graph_source, density, test_frac):
    """Строит графики времени, памяти и масштабируемости."""
    if not profiles_data:
        empty = go.Figure()
        empty.update_layout(template="plotly_white",
                            annotations=[dict(text="Нет данных",
                                              showarrow=False,
                                              font=dict(size=18, color="#bdc3c7"))])
        return empty, empty, empty, ""

    names = list(profiles_data.keys())
    times = [profiles_data[n]["time_ms"] for n in names]
    mems = [profiles_data[n]["peak_memory_kb"] for n in names]
    colors = [PLOTLY_PALETTE[i % len(PLOTLY_PALETTE)] for i in range(len(names))]

    # ---- Время ----
    fig_time = go.Figure(go.Bar(
        x=names, y=times, marker_color=colors,
        text=[f"{t:.2f} мс" for t in times],
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>Время: %{y:.2f} мс<extra></extra>",
    ))
    fig_time.update_layout(
        title="Время выполнения алгоритмов",
        xaxis_title="Алгоритм", yaxis_title="Время (мс)",
        template="plotly_white", height=320,
        margin=dict(l=40, r=20, t=50, b=40),
    )

    # ---- Память ----
    fig_mem = go.Figure(go.Bar(
        x=names, y=mems, marker_color=colors,
        text=[f"{m:.1f} КБ" for m in mems],
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>Память: %{y:.1f} КБ<extra></extra>",
    ))
    fig_mem.update_layout(
        title="Пиковое потребление памяти (tracemalloc)",
        xaxis_title="Алгоритм", yaxis_title="Память (КБ)",
        template="plotly_white", height=320,
        margin=dict(l=40, r=20, t=50, b=40),
    )

    # ---- Масштабируемость ----
    # Запускаем на 4 размерах (30, 100, 200, 300) — но не больше N графа
    sizes = sorted(set([30, 100, 200, 300]))
    sizes = [s for s in sizes if s <= 400]
    if len(sizes) < 2:
        sizes = [30, 100, 200, 300][:4]
    try:
        df_scal = run_scalability_benchmark(
            algo_names=algos,
            graph_type=graph_source if graph_source in ("ba", "ws") else "ba",
            sizes=sizes,
            density=density,
            test_frac=test_frac,
        )
    except Exception as e:
        empty = go.Figure()
        empty.update_layout(template="plotly_white",
                            annotations=[dict(text=f"Ошибка: {e}",
                                              showarrow=False)])
        return fig_time, fig_mem, empty, ""

    fig_scal = go.Figure()
    for i, name in enumerate(algos):
        sub = df_scal[df_scal["Алгоритм"] == name].sort_values("N")
        fig_scal.add_trace(go.Scatter(
            x=sub["N"], y=sub["Время, мс"],
            mode="lines+markers",
            line=dict(color=PLOTLY_PALETTE[i % len(PLOTLY_PALETTE)], width=2),
            marker=dict(size=8),
            name=name,
            hovertemplate=f"<b>{name}</b><br>N=" + "%{x}<br>Время=%{y:.2f} мс<extra></extra>",
        ))
    fig_scal.update_layout(
        title="Зависимость времени от числа вершин графа",
        xaxis_title="Число вершин N",
        yaxis_title="Время (мс, лог. шкала)",
        yaxis_type="log",
        template="plotly_white", height=380,
        legend=dict(x=0.02, y=0.98, bgcolor="rgba(255,255,255,0.85)"),
        margin=dict(l=50, r=20, t=50, b=40),
    )
    note = (f"Бенчмарк запущен на {len(sizes)} размерах графа "
            f"({', '.join(str(s) for s in sizes)} вершин). "
            f"PA имеет сложность O(1) на пару, поэтому масштабируется почти линейно; "
            f"CN/AA/JC имеют O(d(u)+d(v)) — растут быстрее.")
    return fig_time, fig_mem, fig_scal, note


# ============================================================
# 9.  CALLBACK: Экспорт графа в PNG (через cytoscape.png())
# ============================================================
@app.callback(
    Output("cy-png-store", "data"),
    Input("export-btn", "n_clicks"),
    State("cytoscape", "elements"),
    prevent_initial_call=True,
)
def export_png(n_clicks, elements):
    """Инициирует сохранение PNG-картинки графа.

    Использует клиентский API cytoscape.png() через clientside_callback.
    Здесь просто возвращаем триггер.
    """
    if not n_clicks:
        return no_update
    return {"triggered": True, "ts": dash.callback_context.triggered_id}


# Clientside callback: вызывает cytoscape.png() и вставляет в <a download>
app.clientside_callback(
    """
    function(nClicks, data) {
        if (!nClicks) return window.dash_clientside.no_update;
        // Найти инстанс cytoscape
        const cy = window.cy;  // глобальный объект, регистрируется в dash-cytoscape
        // dash-cytoscape хранит инстанс в cytoscapeInstance; обращаемся через DOM
        var cyInstance = null;
        // Обходим все элементы cytoscape
        var containers = document.querySelectorAll('.cy-container cytoscape, .cy-container [id^=cytoscape]');
        containers.forEach(function(c) {
            if (c._cy) cyInstance = c._cy;
        });
        // Альтернативно — через глобальный window.dash_cytoscape
        if (!cyInstance && window.dash_cytoscape && window.dash_cytoscape.cytoscape) {
            cyInstance = window.dash_cytoscape.cytoscape;
        }
        // Если не нашли — попробуем по ID
        if (!cyInstance) {
            var el = document.getElementById('cytoscape');
            if (el && el._cy) cyInstance = el._cy;
        }
        if (cyInstance && cyInstance.png) {
            var pngData = cyInstance.png({full: true, scale: 2, bg: '#ffffff'});
            // Создаём ссылку для скачивания
            var link = document.createElement('a');
            link.href = pngData;
            link.download = 'graph_' + Date.now() + '.png';
            document.body.appendChild(link);
            link.click();
            document.body.removeChild(link);
            return {'downloaded': true};
        } else {
            alert('Cytoscape instance not found. Используйте правую кнопку → Сохранить изображение как...');
            return window.dash_clientside.no_update;
        }
    }
    """,
    Output("cy-png-store", "data", allow_duplicate=True),
    Input("export-btn", "n_clicks"),
    prevent_initial_call=True,
)


# ============================================================
# 10.  CALLBACK: Подсветка соседей при клике (классы CSS)
# ============================================================
app.clientside_callback(
    """
    function(tapNodeData, elements) {
        if (!tapNodeData || !elements) return elements;
        var nodeId = tapNodeData.id;
        var neighborIds = new Set();
        elements.forEach(function(el) {
            if (el.data && el.data.source === nodeId) neighborIds.add(el.data.target);
            if (el.data && el.data.target === nodeId) neighborIds.add(el.data.source);
        });
        neighborIds.add(nodeId);
        var newElements = elements.map(function(el) {
            var copy = JSON.parse(JSON.stringify(el));
            if (copy.classes === undefined) copy.classes = '';
            if (el.group === 'nodes' || (el.data && !el.data.source)) {
                if (neighborIds.has(el.data.id)) {
                    copy.classes = (copy.classes + ' highlighted').trim();
                } else {
                    copy.classes = (copy.classes + ' faded').trim();
                }
            } else {
                if (neighborIds.has(el.data.source) && neighborIds.has(el.data.target)) {
                    copy.classes = copy.classes.replace(/faded|highlighted/g, '').trim();
                } else {
                    copy.classes = (copy.classes + ' faded').trim();
                }
            }
            return copy;
        });
        return newElements;
    }
    """,
    Output("cytoscape", "elements", allow_duplicate=True),
    Input("cytoscape", "tapNodeData"),
    State("cytoscape", "elements"),
    prevent_initial_call=True,
)


# ============================================================
# 11.  ЗАПУСК
# ============================================================
if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=8050,
        debug=True,
        dev_tools_hot_reload=False,
    )
