"""
styles.py
=========
Стили приложения в эстетике Cytoscape / Cytoscape Web.

Содержит:
  • Тему dash-bootstrap-components (COSMO / FLATLY).
  • CSS-блок для dash-cytoscape stylesheet (динамический размер узлов,
    цвет по сообществу, стилизация существующих и предсказанных рёбер).
  • CSS-блок для layout-компонентов (sidebar, инспектор, таблицы).

Автор: студент группы SI-255. Курс: Анализ и построение алгоритмов.
"""
from dash import html, dash_table
import dash_bootstrap_components as dbc

# ============================================================
# 1.  ВНЕШНЯЯ ТЕМА (COSMO — светлая научная)
# ============================================================
EXTERNAL_THEME = dbc.themes.COSMO
ICON_FONT = dbc.icons.BOOTSTRAP

# ============================================================
# 2.  ЦВЕТА И ПАЛИТРА
# ============================================================
COLOR_PRIMARY    = "#2c3e50"
COLOR_ACCENT     = "#18bc9c"
COLOR_TP         = "#27ae60"   # зелёный — True Positive
COLOR_FP         = "#c0392b"   # красный — False Positive
COLOR_EXISTING   = "#95a5a6"   # серый — существующие рёбра
COLOR_BG         = "#ffffff"
COLOR_PANEL      = "#f8f9fa"
COLOR_BORDER     = "#dee2e6"
COLOR_TEXT       = "#2c3e50"
COLOR_MUTED      = "#7f8c8d"

# Палитра для графиков plotly (colorway)
PLOTLY_PALETTE = ["#2c3e50", "#18bc9c", "#3498db", "#e74c3c",
                  "#9b59b6", "#f39c12", "#1abc9c", "#34495e"]


# ============================================================
# 3.  STYLESHEET ДЛЯ DASH-CYTOSCAPE
# ============================================================
# Это передаётся в параметр stylesheet= компонента cyto.Cytoscape.
# Селекторы и синтаксис повторяют CSS-стили Cytoscape Web.
CYTO_STYLESHEET = [
    # ----- Узлы -----
    {
        "selector": "node",
        "style": {
            "label": "data(label)",
            "width":  "data(size)",
            "height": "data(size)",
            "background-color": "data(color)",
            "border-width": 2,
            "border-color": "#ffffff",
            "border-opacity": 0.9,
            "color": "#ffffff",
            "font-size": 8,
            "font-weight": "bold",
            "text-valign": "center",
            "text-halign": "center",
            "text-outline-width": 2,
            "text-outline-color": "#2c3e50",
            "text-opacity": 0.95,
            "min-zoomed-font-size": 6,
        },
    },
    # Выделенный узел (tap)
    {
        "selector": "node:selected",
        "style": {
            "border-width": 5,
            "border-color": "#f39c12",
            "overlay-opacity": 0.25,
            "overlay-color": "#f39c12",
        },
    },
    # Соседи выделенного узла
    {
        "selector": ".highlighted",
        "style": {
            "border-width": 4,
            "border-color": "#18bc9c",
            "opacity": 1.0,
        },
    },
    # Несоседи выделенного узла — приглушить
    {
        "selector": ".faded",
        "style": {
            "opacity": 0.25,
        },
    },
    # ----- Существующие рёбра -----
    {
        "selector": "edge[kind='existing']",
        "style": {
            "width": 1.2,
            "line-color": "#bdc3c7",
            "line-opacity": 0.7,
            "curve-style": "bezier",
            "target-arrow-shape": "none",
        },
    },
    # ----- True Positives: зелёный пунктир -----
    {
        "selector": "edge[kind='TP']",
        "style": {
            "width": 3,
            "line-color": "#27ae60",
            "line-style": "dashed",
            "line-opacity": 0.95,
            "curve-style": "bezier",
            "target-arrow-shape": "triangle",
            "target-arrow-color": "#27ae60",
            "arrow-scale": 1.0,
            "label": "TP",
            "color": "#27ae60",
            "font-size": 7,
            "font-weight": "bold",
            "text-background-color": "#ffffff",
            "text-background-opacity": 0.9,
            "text-background-padding": 1,
            "text-rotation": "autorotate",
        },
    },
    # ----- False Positives: красный пунктир -----
    {
        "selector": "edge[kind='FP']",
        "style": {
            "width": 3,
            "line-color": "#c0392b",
            "line-style": "dashed",
            "line-opacity": 0.95,
            "curve-style": "bezier",
            "target-arrow-shape": "triangle",
            "target-arrow-color": "#c0392b",
            "arrow-scale": 1.0,
            "label": "FP",
            "color": "#c0392b",
            "font-size": 7,
            "font-weight": "bold",
            "text-background-color": "#ffffff",
            "text-background-opacity": 0.9,
            "text-background-padding": 1,
            "text-rotation": "autorotate",
        },
    },
    # Выделенное ребро
    {
        "selector": "edge:selected",
        "style": {
            "width": 4,
            "line-color": "#f39c12",
            "overlay-opacity": 0.2,
            "overlay-color": "#f39c12",
        },
    },
    # Приглушённое ребро
    {
        "selector": "edge.faded",
        "style": {
            "line-opacity": 0.15,
        },
    },
]


# ============================================================
# 4.  CSS ДЛЯ LAYOUT-КОМПОНЕНТОВ
# ============================================================
APP_CSS = """
/* Общий layout */
body { background-color: #ecf0f1; color: #2c3e50; }

.app-header {
    background: linear-gradient(90deg, #2c3e50 0%, #18bc9c 100%);
    color: #ffffff;
    padding: 12px 24px;
    border-bottom: 3px solid #1a252f;
    border-radius: 0 0 8px 8px;
    box-shadow: 0 4px 10px rgba(0,0,0,0.1);
}
.app-header h1 {
    margin: 0; font-size: 1.5rem; font-weight: 600; letter-spacing: 0.5px;
}
.app-header .subtitle {
    font-size: 0.85rem; color: #bdc3c7; margin-top: 2px;
}

/* Sidebar */
.sidebar {
    background-color: #ffffff;
    border-right: 1px solid #dee2e6;
    padding: 14px;
    height: calc(100vh - 90px);
    overflow-y: auto;
}
.sidebar h6 {
    text-transform: uppercase;
    letter-spacing: 0.8px;
    color: #7f8c8d;
    font-size: 0.72rem;
    font-weight: 700;
    margin-top: 14px;
    margin-bottom: 6px;
    border-bottom: 2px solid #ecf0f1;
    padding-bottom: 4px;
}
.sidebar .form-label {
    font-size: 0.8rem; color: #2c3e50; margin-bottom: 2px;
}
.sidebar .btn-run {
    background-color: #18bc9c; border-color: #18bc9c; font-weight: 600;
    width: 100%; margin-top: 10px;
}
.sidebar .btn-run:hover { background-color: #149f82; border-color: #149f82; }
.sidebar .btn-export {
    background-color: #2c3e50; border-color: #2c3e50; font-weight: 600;
    width: 100%; margin-top: 6px;
}
.sidebar .btn-export:hover { background-color: #1a252f; border-color: #1a252f; }

/* Cytoscape canvas */
.cy-container {
    background: #ffffff;
    border: 1px solid #dee2e6;
    border-radius: 6px;
    padding: 0; overflow: hidden;
    height: 70vh;
    box-shadow: 0 2px 4px rgba(0,0,0,0.04);
}
.cy-toolbar {
    background: #f8f9fa;
    border-bottom: 1px solid #dee2e6;
    padding: 6px 12px;
    font-size: 0.78rem;
    color: #7f8c8d;
    display: flex; justify-content: space-between; align-items: center;
}

/* Inspector */
.inspector-card {
    background: #ffffff;
    border: 1px solid #dee2e6;
    border-radius: 6px;
    padding: 12px;
    height: 70vh;
    overflow-y: auto;
    box-shadow: 0 2px 4px rgba(0,0,0,0.04);
}
.inspector-card h6 {
    text-transform: uppercase;
    letter-spacing: 0.8px;
    color: #18bc9c;
    font-size: 0.72rem;
    font-weight: 700;
    margin-bottom: 8px;
    border-bottom: 2px solid #ecf0f1;
    padding-bottom: 4px;
}
.inspector-row {
    display: flex; justify-content: space-between;
    border-bottom: 1px dotted #ecf0f1;
    padding: 4px 0; font-size: 0.82rem;
}
.inspector-row .k { color: #7f8c8d; }
.inspector-row .v { color: #2c3e50; font-weight: 600; font-family: monospace; }
.inspector-empty {
    color: #bdc3c7; text-align: center; margin-top: 30%;
    font-size: 0.85rem; font-style: italic;
}

/* Metric cards */
.metric-card {
    background: #ffffff; border-radius: 6px; padding: 12px;
    text-align: center; border-top: 3px solid #18bc9c;
    box-shadow: 0 2px 4px rgba(0,0,0,0.04);
}
.metric-card .label { font-size: 0.72rem; color: #7f8c8d;
    text-transform: uppercase; letter-spacing: 0.5px; }
.metric-card .value { font-size: 1.6rem; color: #2c3e50;
    font-weight: 700; margin-top: 4px; }

/* Status banner */
.status-banner {
    background: #f8f9fa; border-left: 4px solid #18bc9c;
    padding: 6px 12px; font-size: 0.82rem; color: #2c3e50;
    border-radius: 0 4px 4px 0; margin-bottom: 8px;
}

/* Tabs */
.nav-tabs .nav-link {
    color: #7f8c8d; font-weight: 600; border: 1px solid transparent;
}
.nav-tabs .nav-link.active {
    color: #18bc9c; background-color: #ffffff;
    border-color: #dee2e6 #dee2e6 #ffffff;
}
"""

# ============================================================
# 5.  HELPER: ИКОНКИ ДЛЯ SIDEBAR
# ============================================================
def sidebar_icon(kind: str):
    """HTML-иконка Bootstrap-icons."""
    return html.I(className=f"bi bi-{kind} me-2",
                  style={"color": COLOR_ACCENT, "fontSize": "0.85rem"})
