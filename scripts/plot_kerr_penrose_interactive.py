"""Create a compactified causal view of one Kerr corpus sample.

The page is an illustrative conformal chart, not a metric embedding. Its first
panel maps the actual corpus amplitude into compactified null coordinates and
marks the initial Gaussian plus its outgoing and ingoing null rays. The second
panel raises that same mapped amplitude into an interactive 3-D surface.

Example
-------
python scripts/plot_kerr_penrose_interactive.py \
    --dataset dataset_train_n1024-002.npz --sample 0
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
from scipy.integrate import solve_ivp
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kerr.src.teukolsky_minimal_gauge import build_teukolsky_op
from plot_kerr_corpus_interactive import downsample_axis, read_sample, read_small_array


COMPACTIFICATION_SCALE = 50.0


def kerr_rstar(radius: np.ndarray, mass: float, r_plus: float, r_minus: float) -> np.ndarray:
    """Return Kerr tortoise radius, up to an additive constant."""
    gap = r_plus - r_minus
    return (
        radius
        + (2.0 * mass * r_plus / gap) * np.log((radius - r_plus) / mass)
        - (2.0 * mass * r_minus / gap) * np.log((radius - r_minus) / mass)
    )


def minimal_gauge_height(rstar: np.ndarray, sigma: np.ndarray, reference: int) -> np.ndarray:
    """Integrate the implemented boost function dh/drstar = 1 - 2 sigma^2."""
    order = np.argsort(rstar)
    sorted_rstar = rstar[order]
    boost = 1.0 - 2.0 * sigma[order] ** 2
    increments = 0.5 * (boost[1:] + boost[:-1]) * np.diff(sorted_rstar)
    sorted_height = np.concatenate(([0.0], np.cumsum(increments)))
    height = np.empty_like(sorted_height)
    height[order] = sorted_height
    return height - height[reference]


def causal_chart(
    tau: np.ndarray,
    sigma: np.ndarray,
    spin: float,
    r0: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Map the hyperboloidal grid to an illustrative compactified null chart."""
    mass = 1.0
    root = np.sqrt(1.0 - spin * spin)
    r_plus = mass * (1.0 + root)
    r_minus = mass * (1.0 - root)
    radius = r_plus / sigma
    rstar = kerr_rstar(radius, mass, r_plus, r_minus)
    reference = int(np.argmin(np.abs(radius - r0)))
    height = minimal_gauge_height(rstar, sigma, reference)

    t = tau[:, None] + height[None, :]
    u = t - rstar[None, :]
    v = t + rstar[None, :]
    compact_u = np.arctan(u / COMPACTIFICATION_SCALE)
    compact_v = np.arctan(v / COMPACTIFICATION_SCALE)
    return 0.5 * (compact_v - compact_u), 0.5 * (compact_v + compact_u), u, v


def null_rays(u0: float, v0: float) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Return outgoing u=constant and ingoing v=constant rays in the chart."""
    endpoint = 1.0e7 * COMPACTIFICATION_SCALE
    outgoing_v = np.linspace(v0, endpoint, 500)
    ingoing_u = np.linspace(u0, endpoint, 500)
    u_out = np.arctan(np.full_like(outgoing_v, u0) / COMPACTIFICATION_SCALE)
    v_out = np.arctan(outgoing_v / COMPACTIFICATION_SCALE)
    u_in = np.arctan(ingoing_u / COMPACTIFICATION_SCALE)
    v_in = np.arctan(np.full_like(ingoing_u, v0) / COMPACTIFICATION_SCALE)
    return (
        (0.5 * (v_out - u_out), 0.5 * (v_out + u_out)),
        (0.5 * (v_in - u_in), 0.5 * (v_in + u_in)),
    )


def _legacy_build_figure(
    tau: np.ndarray,
    sigma: np.ndarray,
    field: np.ndarray,
    parameters: np.ndarray,
    max_tau: int,
    max_sigma: int,
) -> go.Figure:
    """Build stacked 2-D and 3-D causal views for one corpus field."""
    spin, r0, width = (float(value) for value in parameters)
    chart_x, chart_y, u, v = causal_chart(tau, sigma, spin, r0)
    amplitude = np.abs(field)
    initial_peak = float(amplitude[0].max())
    log_amplitude = np.log10(amplitude / max(initial_peak, 1.0e-30) + 1.0e-4)
    pulse_index = int(np.argmax(amplitude[0]))
    support = np.flatnonzero(amplitude[0] >= initial_peak * 1.0e-3)

    tau_index = downsample_axis(tau, max_tau)
    sigma_index = downsample_axis(sigma, max_sigma)
    x_plot = chart_x[np.ix_(tau_index, sigma_index)]
    y_plot = chart_y[np.ix_(tau_index, sigma_index)]
    z_plot = log_amplitude[np.ix_(tau_index, sigma_index)]
    (x_out, y_out), (x_in, y_in) = null_rays(u[0, pulse_index], v[0, pulse_index])
    z_max = max(1.0, float(np.nanmax(z_plot)))

    figure = make_subplots(
        rows=2,
        cols=1,
        specs=[[{"type": "xy"}], [{"type": "surface"}]],
        subplot_titles=(
            "Causal propagation map: initial Gaussian and null causal cone",
            "3-D amplitude surface over the same compactified causal chart",
        ),
        vertical_spacing=0.10,
    )
    figure.add_trace(
        go.Scattergl(
            x=x_plot.ravel(),
            y=y_plot.ravel(),
            mode="markers",
            marker=dict(
                size=4,
                color=z_plot.ravel(),
                colorscale="Magma",
                cmin=-4,
                cmax=z_max,
                opacity=0.85,
                colorbar=dict(title="log10(|Psi| / initial peak)", x=1.02, len=0.39, y=0.77),
            ),
            hovertemplate="compactified x=%{x:.3f}<br>compactified T=%{y:.3f}<br>log amplitude=%{marker.color:.3f}<extra></extra>",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            x=chart_x[:, -1], y=chart_y[:, -1], mode="lines",
            line=dict(color="#b23a48", width=5), name="Horizon H+",
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            x=chart_x[:, 0], y=chart_y[:, 0], mode="lines",
            line=dict(color="#1769aa", width=5), name="Future null infinity scri+",
        ),
        row=1,
        col=1,
    )
    for row_index in np.linspace(0, tau.size - 1, 6, dtype=int):
        figure.add_trace(
            go.Scatter(
                x=chart_x[row_index], y=chart_y[row_index], mode="lines",
                line=dict(color="rgba(255,255,255,0.55)", width=1),
                hoverinfo="skip", showlegend=False,
            ),
            row=1,
            col=1,
        )
    figure.add_trace(
        go.Scatter(
            x=chart_x[0, support], y=chart_y[0, support], mode="lines+markers",
            line=dict(color="#f28e2b", width=6), marker=dict(size=5, color="#f28e2b"),
            name="Initial Gaussian support",
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            x=[chart_x[0, pulse_index]], y=[chart_y[0, pulse_index]], mode="markers+text",
            marker=dict(size=14, color="#f28e2b", symbol="diamond"),
            text=["pulse centre"], textposition="top center", name="Pulse centre",
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            x=x_out, y=y_out, mode="lines", line=dict(color="#2a9d8f", width=4, dash="dash"),
            name="Outgoing null ray to scri+",
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            x=x_in, y=y_in, mode="lines", line=dict(color="#7b2cbf", width=4, dash="dash"),
            name="Ingoing null ray to H+",
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Surface(
            x=x_plot, y=y_plot, z=z_plot, surfacecolor=z_plot,
            colorscale="Magma", cmin=-4, cmax=z_max, showscale=False,
            hovertemplate="compactified x=%{x:.3f}<br>compactified T=%{y:.3f}<br>log amplitude=%{z:.3f}<extra></extra>",
        ),
        row=2,
        col=1,
    )
    figure.add_trace(
        go.Scatter3d(
            x=chart_x[0, support], y=chart_y[0, support], z=log_amplitude[0, support],
            mode="lines+markers", line=dict(color="#00d4ff", width=8),
            marker=dict(size=4, color="#00d4ff"), name="Initial Gaussian in 3-D",
        ),
        row=2,
        col=1,
    )
    figure.add_trace(
        go.Scatter3d(
            x=[chart_x[0, pulse_index]], y=[chart_y[0, pulse_index]],
            z=[log_amplitude[0, pulse_index]], mode="markers",
            marker=dict(size=8, color="#00d4ff", symbol="diamond"), name="Initial centre in 3-D",
        ),
        row=2,
        col=1,
    )

    figure.update_layout(
        title=(
            "Kerr causal geometry and corpus propagation "
            f"| a/M={spin:.5f}, r0/M={r0:.5f}, w/M={width:.5f}"
            "<br><sup>Red: horizon; blue: scri; orange: initial pulse; "
            "teal/purple dashes: outgoing/ingoing null rays. "
            "Illustrative conformal chart only: physical distances are not preserved.</sup>"
        ),
        height=1450,
        margin=dict(l=50, r=105, t=115, b=35),
        autosize=True,
        showlegend=False,
    )
    figure.update_xaxes(title_text="compactified radial direction", showgrid=False, zeroline=False, row=1, col=1)
    figure.update_yaxes(
        title_text="compactified time direction", showgrid=False, zeroline=False,
        scaleanchor="x", scaleratio=1, row=1, col=1,
    )
    figure.update_scenes(
        xaxis_title="compactified radial direction",
        yaxis_title="compactified time direction",
        zaxis_title="log10(|Psi| / initial peak)",
        aspectmode="manual",
        aspectratio=dict(x=1.45, y=1.0, z=0.42),
        camera=dict(eye=dict(x=1.55, y=-1.55, z=1.05)),
        row=2,
        col=1,
    )
    return figure


def _ray_segments(
    chart_x: np.ndarray,
    chart_y: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    pulse_index: int,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Trace the pulse-centre null rays only as far as their domain exits."""
    u0 = float(u[0, pulse_index])
    v0 = float(v[0, pulse_index])
    outgoing_index = int(np.argmin(np.abs(u[:, 0] - u0)))
    ingoing_index = int(np.argmin(np.abs(v[:, -1] - v0)))
    pulse_x = float(chart_x[0, pulse_index])
    pulse_y = float(chart_y[0, pulse_index])
    outgoing = (
        np.linspace(pulse_x, float(chart_x[outgoing_index, 0]), 160),
        np.linspace(pulse_y, float(chart_y[outgoing_index, 0]), 160),
    )
    ingoing = (
        np.linspace(pulse_x, float(chart_x[ingoing_index, -1]), 160),
        np.linspace(pulse_y, float(chart_y[ingoing_index, -1]), 160),
    )
    return outgoing, ingoing


def characteristic_paths(
    sigma_grid: np.ndarray,
    spin: float,
    pulse_sigma: float,
    tau_final: float,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Integrate both model characteristics from the initial pulse centre."""
    op = build_teukolsky_op(
        N=sigma_grid.size,
        a_over_M=spin,
        M=1.0,
        ell=4,
        m=2,
        include_potential=False,
        eps_scri=float(sigma_grid[0]),
        eps_horizon=float(1.0 - sigma_grid[-1]),
    )

    def integrate(speed: np.ndarray, boundary: float, direction: float):
        def rhs(_tau: float, state: np.ndarray) -> list[float]:
            value = float(np.clip(state[0], op.sigma[0], op.sigma[-1]))
            return [float(np.interp(value, op.sigma, speed))]

        def reached_boundary(_tau: float, state: np.ndarray) -> float:
            return float(state[0] - boundary)

        reached_boundary.terminal = True
        reached_boundary.direction = direction
        solution = solve_ivp(
            rhs,
            (0.0, tau_final),
            [pulse_sigma],
            events=reached_boundary,
            rtol=1.0e-10,
            atol=1.0e-12,
            max_step=0.05,
        )
        if not solution.success:
            raise RuntimeError(solution.message)
        return solution.y[0], solution.t

    outgoing = integrate(op.lambda_out, float(op.sigma[0]), -1.0)
    ingoing = integrate(op.lambda_in, float(op.sigma[-1]), 1.0)
    return outgoing, ingoing


def build_causal_figure(
    tau: np.ndarray,
    sigma: np.ndarray,
    field: np.ndarray,
    parameters: np.ndarray,
) -> go.Figure:
    """Show the pulse and exact characteristics in model coordinates."""
    spin, r0, _width = (float(value) for value in parameters)
    initial_amplitude = np.abs(field[0])
    pulse_index = int(np.argmax(initial_amplitude))
    support = np.flatnonzero(initial_amplitude >= initial_amplitude[pulse_index] * 1.0e-3)
    pulse_sigma = float(sigma[pulse_index])
    outgoing, ingoing = characteristic_paths(sigma, spin, pulse_sigma, float(tau[-1]))
    display_tau_final = min(
        float(tau[-1]),
        1.2 * max(float(outgoing[1][-1]), float(ingoing[1][-1])),
    )

    figure = go.Figure()
    figure.add_trace(go.Scatter(
        x=[1.0, 1.0], y=[0.0, display_tau_final], mode="lines",
        line=dict(color="#b32635", width=5), name="Future horizon",
    ))
    figure.add_trace(go.Scatter(
        x=[0.0, 0.0], y=[0.0, display_tau_final], mode="lines",
        line=dict(color="#1261a0", width=5), name="Future null infinity",
    ))
    slice_times = np.linspace(0.0, display_tau_final, 5)
    for slice_time in slice_times:
        figure.add_trace(go.Scatter(
            x=[0.0, 1.0], y=[slice_time, slice_time], mode="lines",
            line=dict(color="#9aa3a8", width=1.5),
            hovertemplate=f"tau/M = {slice_time:.2f}<extra></extra>",
            showlegend=False,
        ))
    figure.add_trace(go.Scatter(
        x=sigma[support], y=np.zeros(support.size), mode="lines",
        line=dict(color="#e87500", width=9), name="Initial Gaussian",
        hovertemplate="Initial Gaussian support<extra></extra>",
    ))
    figure.add_trace(go.Scatter(
        x=[pulse_sigma], y=[0.0], mode="markers",
        marker=dict(color="#e87500", size=14, symbol="diamond", line=dict(color="white", width=2)),
        name="Pulse centre",
        hovertemplate=f"Pulse centre<br>r0/M={r0:.4f}<br>sigma={pulse_sigma:.5f}<extra></extra>",
    ))
    figure.add_trace(go.Scatter(
        x=outgoing[0], y=outgoing[1], mode="lines",
        line=dict(color="#008f7a", width=4, dash="dash"), name="Outgoing characteristic to scri",
        hovertemplate="Outgoing characteristic<br>sigma=%{x:.5f}<br>tau/M=%{y:.3f}<extra></extra>",
    ))
    figure.add_trace(go.Scatter(
        x=[outgoing[0][-1]], y=[outgoing[1][-1]], mode="markers",
        marker=dict(color="#008f7a", size=15, symbol="triangle-left"),
        showlegend=False,
        hovertemplate="Exits at scri<br>sigma=%{x:.5f}<br>tau/M=%{y:.3f}<extra></extra>",
    ))
    figure.add_trace(go.Scatter(
        x=ingoing[0], y=ingoing[1], mode="lines",
        line=dict(color="#7047a3", width=4, dash="dash"), name="Ingoing characteristic to horizon",
        hovertemplate="Ingoing characteristic<br>sigma=%{x:.5f}<br>tau/M=%{y:.3f}<extra></extra>",
    ))
    figure.add_trace(go.Scatter(
        x=[ingoing[0][-1]], y=[ingoing[1][-1]], mode="markers",
        marker=dict(color="#7047a3", size=15, symbol="triangle-right"),
        showlegend=False,
        hovertemplate="Exits at horizon<br>sigma=%{x:.5f}<br>tau/M=%{y:.3f}<extra></extra>",
    ))
    figure.update_layout(
        template="plotly_white",
        height=650,
        margin=dict(l=65, r=35, t=25, b=100),
        xaxis=dict(
            title="Compactified radius sigma (scri = 0, horizon = 1)",
            range=[-0.02, 1.02], showgrid=True, zeroline=False,
        ),
        yaxis=dict(
            title="Hyperboloidal time tau / M", range=[0.0, display_tau_final],
            showgrid=True, zeroline=False,
        ),
        legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.16, yanchor="top"),
        hovermode="closest",
    )
    return figure


def build_surface_figure(
    tau: np.ndarray,
    sigma: np.ndarray,
    field: np.ndarray,
    max_tau: int,
    max_sigma: int,
    component: str,
) -> go.Figure:
    """Show one complex component over the full computational domain."""
    if component == "real":
        values = field.real
        label = "Re Psi"
    elif component == "imag":
        values = field.imag
        label = "Im Psi"
    else:
        raise ValueError(f"component must be 'real' or 'imag', got {component!r}")

    tau_index = downsample_axis(tau, max_tau)
    sigma_index = downsample_axis(sigma, max_sigma)
    display = values[np.ix_(tau_index, sigma_index)]
    color_limit = max(float(np.nanmax(np.abs(display))), 1.0e-12)

    figure = go.Figure(go.Surface(
        x=tau[tau_index], y=sigma[sigma_index], z=display.T,
        surfacecolor=display.T, colorscale="RdBu", reversescale=True,
        cmin=-color_limit, cmax=color_limit,
        colorbar=dict(title=label, len=0.72),
        hovertemplate=f"tau/M=%{{x:.2f}}<br>sigma=%{{y:.4f}}<br>{label}=%{{z:.5g}}<extra></extra>",
    ))
    figure.update_layout(
        template="plotly_white", height=700, margin=dict(l=20, r=40, t=20, b=20),
        scene=dict(
            xaxis_title="Hyperboloidal time tau / M",
            yaxis_title="sigma (scri = 0, horizon = 1)",
            zaxis_title=label,
            aspectmode="manual", aspectratio=dict(x=1.6, y=1.0, z=0.55),
            camera=dict(eye=dict(x=1.55, y=-1.65, z=1.05)),
        ),
    )
    return figure


def build_animation_figure(
    tau: np.ndarray,
    sigma: np.ndarray,
    field: np.ndarray,
) -> go.Figure:
    """Animate the radial profile over the complete corpus time domain."""
    frame_indices = np.unique(np.linspace(0, tau.size - 1, 56, dtype=int))

    def profile(index: int) -> np.ndarray:
        values = np.abs(field[index])
        return values / max(float(values.max()), 1.0e-30)

    frames = [go.Frame(
        name=str(index),
        data=[go.Scatter(x=sigma, y=profile(index), mode="lines")],
        layout=go.Layout(title_text=f"tau / M = {tau[index]:.2f}"),
    ) for index in frame_indices]
    figure = go.Figure(
        data=[go.Scatter(
            x=sigma, y=profile(int(frame_indices[0])), mode="lines",
            line=dict(color="#1261a0", width=3),
            fill="tozeroy", fillcolor="rgba(18,97,160,0.12)",
            hovertemplate="sigma=%{x:.5f}<br>normalised |Psi|=%{y:.4f}<extra></extra>",
        )],
        frames=frames,
    )
    steps = [dict(
        method="animate",
        args=[[str(index)], {"mode": "immediate", "frame": {"duration": 0, "redraw": True}, "transition": {"duration": 0}}],
        label=f"{tau[index]:.1f}",
    ) for index in frame_indices]
    figure.update_layout(
        template="plotly_white", height=520,
        margin=dict(l=70, r=35, t=55, b=100),
        title=f"tau / M = {tau[frame_indices[0]]:.2f}",
        xaxis=dict(title="sigma (scri = 0, horizon = 1)", range=[0, 1]),
        yaxis=dict(title="|Psi| / max_sigma |Psi|", range=[0, 1.05]),
        updatemenus=[dict(
            type="buttons", direction="left", x=0.0, y=-0.20,
            buttons=[
                dict(label="Play", method="animate", args=[None, {"fromcurrent": True, "frame": {"duration": 120, "redraw": True}, "transition": {"duration": 0}}]),
                dict(label="Pause", method="animate", args=[[None], {"mode": "immediate", "frame": {"duration": 0, "redraw": False}}]),
            ],
        )],
        sliders=[dict(active=0, y=-0.10, currentvalue=dict(prefix="tau / M = "), steps=steps)],
    )
    return figure


def build_ringdown_waveform_figure(
    tau: np.ndarray,
    sigma: np.ndarray,
    field: np.ndarray,
) -> go.Figure:
    """Plot the complex hyperboloidal waveform at the stored scri grid point."""
    scri = field[:, 0]
    figure = go.Figure()
    figure.add_trace(go.Scatter(
        x=tau, y=scri.real, mode="lines",
        line=dict(color="#1261a0", width=2), name="Re Psi at scri",
        hovertemplate="tau/M=%{x:.2f}<br>Re Psi=%{y:.5g}<extra></extra>",
    ))
    figure.add_trace(go.Scatter(
        x=tau, y=scri.imag, mode="lines",
        line=dict(color="#b32635", width=2), name="Im Psi at scri",
        hovertemplate="tau/M=%{x:.2f}<br>Im Psi=%{y:.5g}<extra></extra>",
    ))
    figure.update_layout(
        template="plotly_white",
        height=530,
        margin=dict(l=75, r=35, t=75, b=110),
        title=dict(
            text=f"Complex waveform at sigma = {sigma[0]:.2e}",
            x=0.5, xanchor="center",
        ),
        xaxis=dict(title="Hyperboloidal time tau / M", range=[float(tau[0]), float(tau[-1])]),
        yaxis=dict(title="Psi(tau, scri)"),
        legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.24, yanchor="top"),
        hovermode="x unified",
    )
    return figure


def build_ringdown_envelope_figure(
    tau: np.ndarray,
    sigma: np.ndarray,
    field: np.ndarray,
) -> go.Figure:
    """Plot the scri magnitude on a logarithmic axis to expose ringdown decay."""
    magnitude = np.abs(field[:, 0])
    positive = magnitude[magnitude > 0.0]
    floor = max(float(positive.min()) * 0.5, 1.0e-14) if positive.size else 1.0e-14
    figure = go.Figure(go.Scatter(
        x=tau,
        y=np.maximum(magnitude, floor),
        mode="lines",
        line=dict(color="#3f7d52", width=2.5),
        fill="tozeroy",
        fillcolor="rgba(63,125,82,0.10)",
        hovertemplate="tau/M=%{x:.2f}<br>|Psi|=%{y:.5g}<extra></extra>",
        showlegend=False,
    ))
    figure.update_layout(
        template="plotly_white",
        height=460,
        margin=dict(l=85, r=35, t=55, b=65),
        title=dict(
            text=f"Ringdown magnitude at sigma = {sigma[0]:.2e}",
            x=0.5, xanchor="center",
        ),
        xaxis=dict(title="Hyperboloidal time tau / M", range=[float(tau[0]), float(tau[-1])]),
        yaxis=dict(title="|Psi(tau, scri)|", type="log"),
        hovermode="x",
    )
    return figure


def write_dashboard(
    output: Path,
    causal: go.Figure,
    real_surface: go.Figure,
    imaginary_surface: go.Figure,
    animation: go.Figure,
    ringdown: go.Figure,
    envelope: go.Figure,
    parameters: np.ndarray,
) -> None:
    """Write independent Plotly figures into a responsive scientific dashboard."""
    spin, r0, width = (float(value) for value in parameters)
    config = {"responsive": True, "displaylogo": False}
    ringdown_config = {"responsive": True, "displaylogo": False, "displayModeBar": False}
    causal_html = pio.to_html(causal, include_plotlyjs="inline", full_html=False, config=config)
    real_surface_html = pio.to_html(real_surface, include_plotlyjs=False, full_html=False, config=config)
    imaginary_surface_html = pio.to_html(imaginary_surface, include_plotlyjs=False, full_html=False, config=config)
    animation_html = pio.to_html(animation, include_plotlyjs=False, full_html=False, config=config)
    ringdown_html = pio.to_html(ringdown, include_plotlyjs=False, full_html=False, config=ringdown_config)
    envelope_html = pio.to_html(envelope, include_plotlyjs=False, full_html=False, config=ringdown_config)
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Kerr pulse propagation</title><style>
* {{ box-sizing: border-box; }}
body {{ margin: 0; color: #202426; background: #eef1f2; font-family: 'Segoe UI', sans-serif; }}
header {{ padding: 28px clamp(20px, 5vw, 72px) 22px; background: #fff; border-bottom: 1px solid #cfd6d9; }}
h1, h2 {{ margin: 0; font-family: Georgia, serif; font-weight: 600; letter-spacing: 0; }}
h1 {{ font-size: clamp(28px, 4vw, 44px); }} h2 {{ font-size: clamp(21px, 2.5vw, 30px); margin-bottom: 8px; }}
p {{ max-width: 980px; line-height: 1.55; margin: 10px 0 0; }}
main {{ width: min(1400px, 100%); margin: 0 auto; }}
section {{ padding: 28px clamp(12px, 3vw, 42px) 34px; background: #fff; border-bottom: 1px solid #cfd6d9; }}
.note {{ color: #535d62; font-size: 15px; }} .plot {{ width: 100%; overflow: hidden; }}
</style></head><body><header><h1>Kerr pulse propagation</h1>
<p>Sample 0 with <strong>a/M = {spin:.5f}</strong>, <strong>r0/M = {r0:.5f}</strong>, and <strong>w/M = {width:.5f}</strong>.</p></header><main>
<section><h2>Location and characteristics in model coordinates</h2><p class="note">This is the exact hyperboloidal computational chart used by the model, not a Penrose embedding. Horizontal lines are constant-tau slices and have no propagation direction. Arrowheads on the dashed curves show the integrated outgoing and ingoing characteristic directions from the initial Gaussian centre. This panel is zoomed to the interval in which both characteristics leave the domain; all field plots below retain tau/M = 0 to 220.</p><div class="plot">{causal_html}</div></section>
<section><h2>Real part of the full field</h2><p class="note">This surface is Re Psi(tau, sigma) over the complete hyperboloidal computational domain, from tau/M = 0 to 220 and sigma = 0 to 1. The values are unnormalised.</p><div class="plot">{real_surface_html}</div></section>
<section><h2>Imaginary part of the full field</h2><p class="note">This surface is Im Psi(tau, sigma) over the same complete domain. The values are unnormalised and use the same diverging colour convention as the real component.</p><div class="plot">{imaginary_surface_html}</div></section>
<section><h2>Full pulse propagation</h2><p class="note">Press Play or drag the time slider through tau/M = 0 to 220. Each profile is normalised by its own maximum so that motion remains visible despite the regularised field's changing amplitude.</p><div class="plot">{animation_html}</div></section>
<section><h2>Ringdown at future null infinity</h2><p class="note">These are the unnormalised corpus values in the model's hyperboloidal time coordinate, read at the stored grid point nearest future null infinity. The first plot shows both complex components. The second uses a logarithmic vertical axis to show the decaying envelope over the full domain.</p><div class="plot">{ringdown_html}</div><div class="plot">{envelope_html}</div></section>
</main></body></html>"""
    output.write_text(page, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("outputs/kerr_penrose_causal_sample.html"))
    parser.add_argument("--max-tau", type=int, default=170)
    parser.add_argument("--max-sigma", type=int, default=170)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.dataset.is_file():
        raise FileNotFoundError(args.dataset)
    tau = read_small_array(args.dataset, "tau")
    sigma = read_small_array(args.dataset, "sigma_fine")
    parameters = read_sample(args.dataset, "train_P", args.sample)
    real = read_sample(args.dataset, "train_psi_fine_re", args.sample)
    imaginary = read_sample(args.dataset, "train_psi_fine_im", args.sample)
    field = real + 1j * imaginary
    if field.shape != (tau.size, sigma.size):
        raise ValueError(f"Unexpected field shape {field.shape}; expected {(tau.size, sigma.size)}")

    causal = build_causal_figure(tau, sigma, field, parameters)
    real_surface = build_surface_figure(
        tau, sigma, field, args.max_tau, args.max_sigma, component="real",
    )
    imaginary_surface = build_surface_figure(
        tau, sigma, field, args.max_tau, args.max_sigma, component="imag",
    )
    animation = build_animation_figure(tau, sigma, field)
    ringdown = build_ringdown_waveform_figure(tau, sigma, field)
    envelope = build_ringdown_envelope_figure(tau, sigma, field)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_dashboard(
        args.output, causal, real_surface, imaginary_surface,
        animation, ringdown, envelope, parameters,
    )
    print(f"Wrote {args.output.resolve()}")


if __name__ == "__main__":
    main()
