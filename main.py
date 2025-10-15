from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Tuple, List

import numpy as np
from scipy.integrate import solve_ivp

import dash
from dash import dcc, html, Input, Output, State, callback_context
from dash.dash_table import DataTable
import plotly.graph_objects as go


@dataclass
class System2D:
    name: str
    f: Callable[[float, float], float]
    g: Callable[[float, float], float]
    jac: Callable[[float, float], np.ndarray]
    equilibria: List[Tuple[float, float]]
    x_range: Tuple[float, float]
    y_range: Tuple[float, float]
    description: str


def classify_equilibrium(J: np.ndarray) -> str:
    vals = np.linalg.eigvals(J)
    a, b = np.real(vals), np.imag(vals)
    if np.allclose(b, 0):
        sgn = np.sign(a)
        if sgn[0] * sgn[1] < 0:
            return "Сідло (нестійка)"
        if sgn[0] > 0 and sgn[1] > 0:
            return "Вузол (нестійкий)"
        if sgn[0] < 0 and sgn[1] < 0:
            return "Вузол (стійкий)"
        return "Вироджена / невизначена"
    return "Центр (маргінальна)" if np.isclose(a[0], 0) else ("Фокус (нестійкий)" if a[0] > 0 else "Фокус (стійкий)")


sys1 = System2D(
    name="Приклад 1:  x'=-y,  y'=x-3x^2",
    f=lambda x, y: -y,
    g=lambda x, y: x - 3 * x**2,
    jac=lambda x, y: np.array([[0.0, -1.0], [1.0 - 6.0 * x, 0.0]]),
    equilibria=[(0.0, 0.0), (1.0 / 3.0, 0.0)],
    x_range=(-1.5, 2.0),
    y_range=(-2.0, 2.0),
    description="Очікування: (0,0) — центр; (1/3,0) — сідло."
)

sys2 = System2D(
    name="Приклад 2:  x'=2y,  y'=4x-4x^3",
    f=lambda x, y: 2 * y,
    g=lambda x, y: 4 * x - 4 * x**3,
    jac=lambda x, y: np.array([[0.0, 2.0], [4.0 - 12.0 * x**2, 0.0]]),
    equilibria=[(0.0, 0.0), (1.0, 0.0), (-1.0, 0.0)],
    x_range=(-2.0, 2.0),
    y_range=(-2.0, 2.0),
    description="Очікування: (0,0) — сідло; (±1,0) — центри."
)

sys3 = System2D(
    name="Приклад 3:  x'=-2xy,  y'=x^2+y^2-1",
    f=lambda x, y: -2 * x * y,
    g=lambda x, y: x**2 + y**2 - 1.0,
    jac=lambda x, y: np.array([[-2.0 * y, -2.0 * x], [2.0 * x, 2.0 * y]]),
    equilibria=[(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)],
    x_range=(-2.0, 2.0),
    y_range=(-2.0, 2.0),
    description="Очікування: (±1,0), (0,±1) — попарно седла/центри за лінеаризацією."
)

SYSTEMS: Dict[str, System2D] = {s.name: s for s in (sys1, sys2, sys3)}


# -------- WebGL-friendly drawing helpers --------

def marching_squares_zero(x, y, z) -> List[np.ndarray]:
    nx, ny = len(x), len(y)
    lines = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            z00 = z[j, i];     z10 = z[j, i+1]
            z01 = z[j+1, i];   z11 = z[j+1, i+1]
            case = (z00 > 0) + 2*(z10 > 0) + 4*(z11 > 0) + 8*(z01 > 0)
            if case in (0, 15):
                continue

            def interp(a, b, va, vb):
                t = va / (va - vb + 1e-16)
                return a + t * (b - a)

            edges = []
            if (z00 > 0) != (z10 > 0):
                xh = interp(x[i], x[i+1], z00, z10); yh = y[j]
                edges.append((xh, yh))
            if (z10 > 0) != (z11 > 0):
                xh = x[i+1]; yh = interp(y[j], y[j+1], z10, z11)
                edges.append((xh, yh))
            if (z11 > 0) != (z01 > 0):
                xh = interp(x[i+1], x[i], z11, z01); yh = y[j+1]
                edges.append((xh, yh))
            if (z01 > 0) != (z00 > 0):
                xh = x[i]; yh = interp(y[j+1], y[j], z01, z00)
                edges.append((xh, yh))

            if len(edges) >= 2:
                lines.append(np.array(edges[:2]))
    return lines


def build_nullclines_gpu(s: System2D, x_rng, y_rng, nx=220):
    xs = np.linspace(*x_rng, nx)
    ys = np.linspace(*y_rng, nx)
    X, Y = np.meshgrid(xs, ys)
    F = s.f(X, Y)
    G = s.g(X, Y)

    lines_f = marching_squares_zero(xs, ys, F)
    lines_g = marching_squares_zero(xs, ys, G)

    def to_scattergl(lines, name, dash=None):
        if not lines:
            return go.Scattergl(x=[], y=[], mode="lines", name=name)
        x_plot = []; y_plot = []
        for seg in lines:
            x_plot += [seg[0, 0], seg[1, 0], None]
            y_plot += [seg[0, 1], seg[1, 1], None]
        return go.Scattergl(
            x=x_plot, y=y_plot, mode="lines",
            line=dict(width=2, dash=dash) if dash else dict(width=2),
            name=name, hoverinfo="skip"
        )

    return [to_scattergl(lines_f, "f(x,y)=0"),
            to_scattergl(lines_g, "g(x,y)=0", dash="dash")]


def integrate_streamlines(
    s: System2D,
    x_rng: Tuple[float, float],
    y_rng: Tuple[float, float],
    seeds_grid: int = 14,
    t_forward: float = 8.0,
    t_backward: float = 8.0,
    extra_seeds: List[Tuple[float, float]] | None = None
):
    x0 = np.linspace(x_rng[0], x_rng[1], seeds_grid)
    y0 = np.linspace(y_rng[0], y_rng[1], seeds_grid)
    seeds = [(xi, yi) for xi in x0 for yi in y0]
    if extra_seeds:
        seeds.extend(extra_seeds)

    def rhs(t, z):
        x, y = z
        return [s.f(x, y), s.g(x, y)]

    def in_bounds(t, z):
        x, y = z
        pad = 0.1 * max(x_rng[1]-x_rng[0], y_rng[1]-y_rng[0])
        return float((x_rng[0]-pad <= x <= x_rng[1]+pad) and (y_rng[0]-pad <= y <= y_rng[1]+pad))
    in_bounds.terminal = True
    in_bounds.direction = -1

    curves = []
    for (xi, yi) in seeds:
        if any(np.hypot(xi - ex, yi - ey) < 1e-2 for ex, ey in s.equilibria):
            continue
        sol_f = solve_ivp(rhs, (0, t_forward), [xi, yi], events=in_bounds, max_step=0.08, rtol=1e-5, atol=1e-8)
        sol_b = solve_ivp(rhs, (0, -t_backward), [xi, yi], events=in_bounds, max_step=0.08, rtol=1e-5, atol=1e-8)
        x = np.hstack([sol_b.y[0][::-1], sol_f.y[0]])
        y = np.hstack([sol_b.y[1][::-1], sol_f.y[1]])
        curves.append((x, y))
    return curves


def vector_field_trace(s: System2D, x_rng, y_rng, density=18):
    xs = np.linspace(*x_rng, density)
    ys = np.linspace(*y_rng, density)
    XX, YY = np.meshgrid(xs, ys)
    U = s.f(XX, YY); V = s.g(XX, YY)

    S = np.sqrt(U**2 + V**2) + 1e-9
    U /= S; V /= S
    scale = 0.07 * (x_rng[1] - x_rng[0])

    qx, qy = [], []
    for i in range(XX.size):
        x0 = XX.ravel()[i]; y0 = YY.ravel()[i]
        x1 = x0 + scale * U.ravel()[i]; y1 = y0 + scale * V.ravel()[i]
        qx += [x0, x1, None]; qy += [y0, y1, None]

    return go.Scattergl(x=qx, y=qy, mode="lines", line=dict(width=1.2), name="Векторне поле", hoverinfo="skip")


def figure_for_system(
    s: System2D,
    x_rng: Tuple[float, float],
    y_rng: Tuple[float, float],
    show_vec=True, show_null=True, show_stream=True,
    density=18, seeds_grid=14, tspan=8.0,
    extra_seeds: List[Tuple[float, float]] | None = None,
    theme_dark=False
) -> go.Figure:
    fig = go.Figure()

    if show_vec:
        fig.add_trace(vector_field_trace(s, x_rng, y_rng, density=density))

    if show_null:
        for t in build_nullclines_gpu(s, x_rng, y_rng):
            fig.add_trace(t)

    if show_stream:
        for (x, y) in integrate_streamlines(s, x_rng, y_rng, seeds_grid, tspan, tspan, extra_seeds):
            fig.add_trace(go.Scattergl(x=x, y=y, mode="lines", line=dict(width=1), showlegend=False, hoverinfo="skip"))

    for (ex, ey) in s.equilibria:
        typ = classify_equilibrium(s.jac(ex, ey))
        fig.add_trace(go.Scattergl(x=[ex], y=[ey], mode="markers+text",
                                   marker=dict(size=10, symbol="x"),
                                   text=[typ], textposition="top center",
                                   name=f"Рівновага ({ex:.3g},{ey:.3g})"))

    bg = "#0f0f12" if theme_dark else "#ffffff"
    grid = "#2b2b37" if theme_dark else "#eaeaea"
    font = "#e9eef2" if theme_dark else "#121212"

    fig.update_layout(
        margin=dict(l=10, r=10, t=36, b=10),
        xaxis=dict(range=x_rng, zeroline=True, gridcolor=grid),
        yaxis=dict(range=y_rng, zeroline=True, gridcolor=grid, scaleanchor="x", scaleratio=1),
        plot_bgcolor=bg, paper_bgcolor=bg, font=dict(color=font),
        legend=dict(bgcolor="rgba(0,0,0,0)" if theme_dark else "rgba(255,255,255,0.8)", borderwidth=0),
    )
    return fig


def eigen_table(s: System2D):
    rows = []
    for (ex, ey) in s.equilibria:
        J = s.jac(ex, ey)
        vals = np.linalg.eigvals(J)
        rows.append({"x*": f"{ex:.6g}", "y*": f"{ey:.6g}", "λ1": f"{vals[0]:.6g}", "λ2": f"{vals[1]:.6g}",
                     "Тип": classify_equilibrium(J)})
    return rows

# ▼▼ New theme + structure (looks very different, same IDs/callbacks) ▼▼
external_stylesheets = [
    # different look & spacing from previous Cosmo theme
    "https://cdn.jsdelivr.net/npm/bootswatch@5.3.3/dist/morph/bootstrap.min.css",
    # minimal custom tweaks for a cleaner split layout
    "https://cdn.jsdelivr.net/gh/propjockey/cdn@main/micro/micro-utilities.css",
]

app = dash.Dash(__name__, external_stylesheets=external_stylesheets)
app.title = "Фазові портрети — Особливі точки"
server = app.server

system_names = list(SYSTEMS.keys())


def pill(label):
    return html.Span(label, className="badge rounded-pill bg-secondary-subtle text-secondary-emphasis")


def panel(header_children, body_children):
    return html.Div(className="card border-0 shadow-sm mb-3", children=[
        html.Div(className="card-header bg-transparent fw-semibold", children=header_children),
        html.Div(className="card-body", children=body_children),
    ])

# ---------- NEW LAYOUT ----------
app.layout = html.Div(className="container-fluid py-3", children=[
    # Top bar
    html.Div(className="d-flex align-items-center justify-content-between mb-3 gap-3", children=[
        html.Div(className="d-flex align-items-center gap-3", children=[
            html.Div(className="h4 m-0", children="Лабораторна №3"),
            pill("Фазові портрети"),
            pill("Особливі точки"),
        ]),
        html.Div(className="d-flex align-items-center gap-2", children=[
            html.Label("Модель:", className="me-1 text-muted small"),
            dcc.Dropdown(options=[{"label": n, "value": n} for n in system_names],
                         value=system_names[0], id="sys", clearable=False, style={"minWidth": 360}),
        ]),
    ]),

    # Two-column split: left = controls (sticky), right = canvas/table
    html.Div(className="row g-3", children=[
        # LEFT SIDEBAR (controls)
        html.Div(className="col-12 col-lg-4", children=[
            panel("Налаштування області", [
                html.Div(className="row g-2", children=[
                    html.Div(className="col-6", children=[html.Label("x_min"), dcc.Input(id="x-min", type="number", className="form-control")]),
                    html.Div(className="col-6", children=[html.Label("x_max"), dcc.Input(id="x-max", type="number", className="form-control")]),
                    html.Div(className="col-6", children=[html.Label("y_min"), dcc.Input(id="y-min", type="number", className="form-control")]),
                    html.Div(className="col-6", children=[html.Label("y_max"), dcc.Input(id="y-max", type="number", className="form-control")]),
                ]),
                html.Hr(className="my-3"),
                html.Label("Щільність векторного поля", className="form-label small text-muted"),
                dcc.Slider(10, 35, 1, value=18, id="density"),
                html.Label("К-ть сімен сітки (інтеграція)", className="form-label small text-muted mt-2"),
                dcc.Slider(6, 24, 1, value=14, id="seeds-grid"),
                html.Label("Час інтегрування", className="form-label small text-muted mt-2"),
                dcc.Slider(2, 20, 0.5, value=8.0, id="tspan"),
                html.Hr(className="my-3"),
                html.Label("Шари", className="form-label"),
                dcc.Checklist(
                    id="layers",
                    options=[
                        {"label": "Векторне поле", "value": "vec"},
                        {"label": "Ізокліни f=0, g=0", "value": "null"},
                        {"label": "Струминні лінії", "value": "stream"},
                    ],
                    value=["vec", "null", "stream"],
                    inputClassName="form-check-input me-2",
                    labelClassName="form-check-label d-block"
                ),
            ]),

            panel("Лінеаризація у рівновазі", [
                html.Label("Обрати точку рівноваги"),
                dcc.Dropdown(id="eq-choose", clearable=True, placeholder="Оберіть точку рівноваги"),
                html.Div(id="lin-info", className="mt-2 small")
            ]),

            panel("Початкові точки", [
                html.Div(className="small text-muted mb-2", children="Клацніть по графіку праворуч, щоб додати точку."),
                dcc.Store(id="seeds-store", data=[]),
                html.Div(id="seed-list", className="mb-2"),
                html.Div(className="d-flex gap-2", children=[
                    html.Button("Очистити", id="btn-clear-seeds", className="btn btn-sm btn-outline-danger"),
                ])
            ]),
        ]),

        # RIGHT CONTENT (figure + tables)
        html.Div(className="col-12 col-lg-8", children=[
            panel(html.Div(className="d-flex align-items-center justify-content-between", children=[
                html.Span("Полотно векторного поля", className=""),
                html.Div(className="d-flex align-items-center gap-2", children=[
                    html.Div(className="form-check form-switch m-0", children=[
                        dcc.Checklist(id="theme-dark", options=[{"label": "Темна тема", "value": "dark"}],
                                      value=[], inputClassName="form-check-input", labelClassName="form-check-label")
                    ]),
                    html.Button("Експорт PNG", id="btn-export", className="btn btn-outline-primary btn-sm"),
                    dcc.Download(id="download-fig"),
                ])
            ]), [
                dcc.Graph(id="fig", clear_on_unhover=True, config={"displayModeBar": True}),
            ]),

            panel("Власні значення Якобіана", [
                DataTable(
                    id="eig-table",
                    columns=[{"name": c, "id": c} for c in ["x*", "y*", "λ1", "λ2", "Тип"]],
                    data=[], style_table={"overflowX": "auto"},
                    style_cell={"padding": "6px", "fontFamily": "monospace"},
                    style_header={"fontWeight": "600"}
                )
            ]),
        ])
    ])
])


@app.callback(
    Output("eq-choose", "options"),
    Output("x-min", "value"),
    Output("x-max", "value"),
    Output("y-min", "value"),
    Output("y-max", "value"),
    Output("eig-table", "data"),
    Input("sys", "value")
)
def on_system_change(system_name):
    s = SYSTEMS[system_name]
    eq_opts = [{"label": f"({ex:.3g}, {ey:.3g})", "value": f"{ex},{ey}"} for (ex, ey) in s.equilibria]
    return eq_opts, s.x_range[0], s.x_range[1], s.y_range[0], s.y_range[1], eigen_table(s)


@app.callback(
    Output("seeds-store", "data", allow_duplicate=True),
    Output("seed-list", "children"),
    Input("fig", "clickData"),
    Input("btn-clear-seeds", "n_clicks"),
    State("seeds-store", "data"),
    prevent_initial_call=True
)
def handle_click_add_seed(click, clear_clicks, seeds):
    triggered = [t["prop_id"] for t in callback_context.triggered]
    seeds = list(seeds or [])
    if "btn-clear-seeds.n_clicks" in triggered:
        seeds = []
    elif click and "points" in click and click["points"]:
        p = click["points"][0]
        seeds.append((float(p["x"]), float(p["y"])) )
    items = [html.Code(f"({x:.3g}, {y:.3g})") for x, y in seeds] or [html.Span("— немає —", className="text-muted")]
    return seeds, html.Div(["Поточні точки: "] + items)


@app.callback(
    Output("fig", "figure"),
    Output("lin-info", "children"),
    Input("sys", "value"),
    Input("x-min", "value"), Input("x-max", "value"),
    Input("y-min", "value"), Input("y-max", "value"),
    Input("layers", "value"),
    Input("density", "value"),
    Input("seeds-grid", "value"),
    Input("tspan", "value"),
    Input("eq-choose", "value"),
    Input("seeds-store", "data"),
    Input("theme-dark", "value"),
)
def update_figure(system_name, xmin, xmax, ymin, ymax, layers,
                  density, seeds_grid, tspan, eq_value, seeds, theme_val):
    s = SYSTEMS[system_name]
    x_rng = (xmin, xmax); y_rng = (ymin, ymax)
    fig = figure_for_system(
        s, x_rng, y_rng,
        show_vec=("vec" in layers),
        show_null=("null" in layers),
        show_stream=("stream" in layers),
        density=density, seeds_grid=seeds_grid, tspan=tspan,
        extra_seeds=seeds or [],
        theme_dark=("dark" in (theme_val or []))
    )
    fig.update_layout(title=system_name)

    if not eq_value:
        return fig, ""
    ex, ey = map(float, eq_value.split(","))
    J = s.jac(ex, ey); vals = np.linalg.eigvals(J); typ = classify_equilibrium(J)
    info = html.Div([
        html.Div(f"Точка рівноваги: ({ex:.6g}, {ey:.6g})"),
        html.Div(f"Якобіан: [[{J[0,0]:.6g}, {J[0,1]:.6g}], [{J[1,0]:.6g}, {J[1,1]:.6g}]]"),
        html.Div(f"λ1 = {vals[0]:.6g},  λ2 = {vals[1]:.6g}  →  {typ}"),
    ])
    return fig, info


@app.callback(
    Output("download-fig", "data"),
    Input("btn-export", "n_clicks"),
    State("fig", "figure"),
    prevent_initial_call=True
)
def export_png(n, fig_dict):
    fig = go.Figure(fig_dict)
    return dcc.send_bytes(fig.to_image(format="png", scale=2), "phase_portrait.png")


if __name__ == "__main__":
    app.run(debug=True)
