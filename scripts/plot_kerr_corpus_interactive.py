"""Create an interactive Plotly view of one Kerr corpus sample.

The corpus archive is too large to load a full field tensor merely to inspect a
single sample. This script streams the requested sample from the compressed
``.npz`` archive and writes a self-contained HTML page with 3-D field surfaces
and the waveform at future null infinity.

Example
-------
python scripts/plot_kerr_corpus_interactive.py \
    --dataset dataset_train_n1024-002.npz --sample 0 --field fine
"""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


FIELD_OPTIONS = ("fine", "k2", "k4", "k8")


def _npy_member_name(key: str) -> str:
    return f"{key}.npy"


def _read_npy_header(stream: zipfile.ZipExtFile) -> tuple[tuple[int, ...], np.dtype, bool]:
    """Read an NPY header from an open compressed archive member."""
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(stream)
    elif version in ((2, 0), (3, 0)):
        shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(stream)
    else:
        raise ValueError(f"Unsupported NPY version {version}")
    return tuple(shape), np.dtype(dtype), bool(fortran_order)


def _skip(stream: zipfile.ZipExtFile, n_bytes: int) -> None:
    """Discard exactly ``n_bytes`` from a sequential compressed stream."""
    remaining = n_bytes
    while remaining:
        chunk = stream.read(min(remaining, 8 * 1024 * 1024))
        if not chunk:
            raise EOFError("Unexpected end of archive member")
        remaining -= len(chunk)


def read_sample(path: Path, key: str, sample: int) -> np.ndarray:
    """Stream one leading-axis sample from an NPY member inside an NPZ file."""
    with zipfile.ZipFile(path) as archive:
        try:
            member = archive.open(_npy_member_name(key))
        except KeyError as error:
            raise KeyError(f"Archive does not contain {key!r}") from error
        with member:
            shape, dtype, fortran_order = _read_npy_header(member)
            if fortran_order or len(shape) < 1:
                raise ValueError(f"{key!r} is not a C-ordered sampled array")
            if not 0 <= sample < shape[0]:
                raise IndexError(f"sample must be in [0, {shape[0] - 1}], got {sample}")
            sample_shape = shape[1:]
            sample_bytes = int(np.prod(sample_shape)) * dtype.itemsize
            _skip(member, sample * sample_bytes)
            raw = member.read(sample_bytes)
            if len(raw) != sample_bytes:
                raise EOFError(f"Could not read complete sample {sample} from {key!r}")
    return np.frombuffer(raw, dtype=dtype).reshape(sample_shape).copy()


def read_small_array(path: Path, key: str) -> np.ndarray:
    """Load a small coordinate or metadata array from the archive."""
    with np.load(path, allow_pickle=True) as archive:
        return np.asarray(archive[key])


def downsample_axis(values: np.ndarray, max_points: int) -> np.ndarray:
    """Return evenly spaced indices that include both endpoints."""
    if values.size <= max_points:
        return np.arange(values.size)
    return np.unique(np.linspace(0, values.size - 1, max_points, dtype=int))


def component_arrays(field: np.ndarray) -> dict[str, np.ndarray]:
    """Return displayable scalar components of a complex field."""
    return {
        "Real part": field.real,
        "Imaginary part": field.imag,
        "Magnitude": np.abs(field),
        "Phase": np.angle(field),
    }


def build_figure(
    tau: np.ndarray,
    sigma: np.ndarray,
    field: np.ndarray,
    parameters: np.ndarray,
    field_name: str,
    sample: int,
    max_tau: int,
    max_sigma: int,
) -> go.Figure:
    """Build 3-D field views plus readable initial-data and scri diagnostics."""
    tau_idx = downsample_axis(tau, max_tau)
    sigma_idx = downsample_axis(sigma, max_sigma)
    tau_plot = tau[tau_idx]
    sigma_plot = sigma[sigma_idx]
    components = component_arrays(field)
    names = list(components)
    magnitude = components["Magnitude"]
    scri = field[:, 0]
    initial_magnitude = magnitude[0]
    pulse_index = int(np.argmax(initial_magnitude))
    pulse_peak = float(initial_magnitude[pulse_index])
    support = np.flatnonzero(initial_magnitude >= pulse_peak * 1.0e-4)
    support_lo = int(support[0]) if support.size else pulse_index
    support_hi = int(support[-1]) if support.size else pulse_index
    support_width = max(float(sigma[support_hi] - sigma[support_lo]), 0.01)
    initial_sigma_range = (
        max(0.0, float(sigma[support_lo]) - 0.35 * support_width),
        min(1.0, float(sigma[support_hi]) + 0.35 * support_width),
    )
    early_stop = max(2, int(np.searchsorted(tau, min(25.0, float(tau[-1])))) + 1)
    early_idx = downsample_axis(tau[:early_stop], min(max_tau, 180))

    figure = make_subplots(
        rows=3,
        cols=2,
        specs=[[{"type": "surface"}, {"type": "surface"}],
               [{"type": "xy"}, {"type": "heatmap"}],
               [{"type": "xy"}, {"type": "xy"}]],
        subplot_titles=(
            "Selected field component",
            "Field magnitude",
            "Initial Gaussian pulse, tau = 0",
            "Early-time log magnitude, tau / M <= 25",
            "Waveform at future null infinity",
            "Phase at future null infinity",
        ),
        vertical_spacing=0.07,
        horizontal_spacing=0.08,
    )

    figure.add_trace(
        go.Surface(
            x=tau_plot,
            y=sigma_plot,
            z=components["Real part"][np.ix_(tau_idx, sigma_idx)].T,
            colorscale="RdBu",
            colorbar=dict(title="field", x=0.43, len=0.26, y=0.86),
            name="Component surface",
            hovertemplate="tau=%{x:.2f}<br>sigma=%{y:.4f}<br>value=%{z:.4g}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Surface(
            x=tau_plot,
            y=sigma_plot,
            z=magnitude[np.ix_(tau_idx, sigma_idx)].T,
            colorscale="Viridis",
            colorbar=dict(title="|Psi|", x=0.98, len=0.26, y=0.86),
            name="Magnitude surface",
            hovertemplate="tau=%{x:.2f}<br>sigma=%{y:.4f}<br>|Psi|=%{z:.4g}<extra></extra>",
        ),
        row=1,
        col=2,
    )
    figure.add_trace(
        go.Scatter(
            x=sigma,
            y=initial_magnitude,
            mode="lines",
            line=dict(color="#146c94", width=2.5),
            name="|Psi(0, sigma)|",
            hovertemplate="sigma=%{x:.5f}<br>|Psi|=%{y:.5g}<extra></extra>",
        ),
        row=2,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            x=[sigma[pulse_index]],
            y=[initial_magnitude[pulse_index]],
            mode="markers",
            marker=dict(color="#c14600", size=10, symbol="diamond"),
            name="Pulse centre",
            hovertemplate="pulse centre<br>sigma=%{x:.5f}<br>|Psi|=%{y:.5g}<extra></extra>",
        ),
        row=2,
        col=1,
    )
    figure.add_trace(
        go.Heatmap(
            x=tau[early_idx],
            y=sigma_plot,
            z=np.log10(magnitude[np.ix_(early_idx, sigma_idx)].T + 1.0e-4),
            colorscale="Viridis",
            colorbar=dict(title="log10 |Psi|", x=0.98, len=0.19, y=0.51),
            name="Early-time magnitude",
            hovertemplate="tau=%{x:.2f}<br>sigma=%{y:.4f}<br>log10 |Psi|=%{z:.4g}<extra></extra>",
        ),
        row=2,
        col=2,
    )
    figure.add_trace(
        go.Scatter(x=tau, y=scri.real, mode="lines", line=dict(color="#1769aa"), name="Re Psi at scri"),
        row=3,
        col=1,
    )
    figure.add_trace(
        go.Scatter(x=tau, y=scri.imag, mode="lines", line=dict(color="#d1495b"), name="Im Psi at scri"),
        row=3,
        col=1,
    )
    figure.add_trace(
        go.Scatter(x=tau, y=np.abs(scri), mode="lines", line=dict(color="#4b7f52", dash="dot"), name="|Psi| at scri"),
        row=3,
        col=1,
    )
    figure.add_trace(
        go.Scatter(x=tau, y=np.unwrap(np.angle(scri)), mode="lines", line=dict(color="#6a4c93"), name="arg Psi at scri"),
        row=3,
        col=2,
    )

    buttons = []
    for name in names:
        component = components[name]
        surface = component[np.ix_(tau_idx, sigma_idx)].T
        buttons.append(
            dict(
                label=name,
                method="update",
                args=[
                    {"z": [surface]},
                    {
                        "scene": {"zaxis": {"title": name}},
                        "title": {"text": title_text(parameters, field_name, sample, name)},
                    },
                ],
            )
        )

    figure.update_layout(
        title=title_text(parameters, field_name, sample, "Real part"),
        height=1480,
        margin=dict(l=50, r=70, t=105, b=45),
        updatemenus=[dict(buttons=buttons, direction="down", x=0.01, y=1.04, xanchor="left")],
        legend=dict(orientation="h", x=0.02, y=0.29),
        autosize=True,
    )
    surface_axes = dict(
        xaxis_title="Hyperboloidal time tau / M",
        yaxis_title="sigma (scri = 0, horizon = 1)",
        zaxis_title="Real part",
        aspectmode="manual",
        aspectratio=dict(x=1.45, y=1.0, z=0.55),
    )
    figure.update_scenes(**surface_axes, row=1, col=1)
    figure.update_scenes(
        xaxis_title="Hyperboloidal time tau / M",
        yaxis_title="sigma (scri = 0, horizon = 1)",
        zaxis_title="|Psi|",
        aspectmode="manual",
        aspectratio=dict(x=1.45, y=1.0, z=0.55),
        row=1,
        col=2,
    )
    figure.update_xaxes(
        title_text="sigma (scri = 0, horizon = 1)", range=initial_sigma_range, row=2, col=1,
    )
    figure.update_yaxes(title_text="|Psi(0, sigma)|", range=[0.0, 1.1 * pulse_peak], row=2, col=1)
    figure.update_xaxes(title_text="tau / M", row=2, col=2)
    figure.update_yaxes(title_text="sigma (scri = 0, horizon = 1)", row=2, col=2)
    figure.update_xaxes(title_text="tau / M", row=3, col=1)
    figure.update_yaxes(title_text="Psi(tau, scri)", row=3, col=1)
    figure.update_xaxes(title_text="tau / M", row=3, col=2)
    figure.update_yaxes(title_text="unwrapped phase [rad]", row=3, col=2)
    return figure


def title_text(parameters: np.ndarray, field_name: str, sample: int, component: str) -> str:
    """Format a compact scientific title for the selected corpus member."""
    spin, r0, width = parameters
    return (
        f"Kerr corpus, sample {sample}: {field_name}; {component} "
        f"| a/M={spin:.5f}, r0/M={r0:.5f}, w/M={width:.5f}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Kerr corpus NPZ archive")
    parser.add_argument("--sample", type=int, default=0, help="Training-sample index")
    parser.add_argument("--field", choices=FIELD_OPTIONS, default="fine", help="Radial grid to display")
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/kerr_corpus_interactive.html"),
        help="Destination HTML file",
    )
    parser.add_argument("--max-tau", type=int, default=220, help="Maximum rendered time points")
    parser.add_argument("--max-sigma", type=int, default=220, help="Maximum rendered radial points")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.dataset.is_file():
        raise FileNotFoundError(args.dataset)

    tau = read_small_array(args.dataset, "tau")
    sigma = read_small_array(args.dataset, f"sigma_{args.field}")
    parameters = read_sample(args.dataset, "train_P", args.sample)
    real = read_sample(args.dataset, f"train_psi_{args.field}_re", args.sample)
    imaginary = read_sample(args.dataset, f"train_psi_{args.field}_im", args.sample)
    field = real + 1j * imaginary
    if field.shape != (tau.size, sigma.size):
        raise ValueError(f"Unexpected field shape {field.shape}; expected {(tau.size, sigma.size)}")

    figure = build_figure(
        tau, sigma, field, parameters, args.field, args.sample, args.max_tau, args.max_sigma,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.write_html(
        args.output,
        include_plotlyjs=True,
        full_html=True,
        config={"responsive": True, "displaylogo": False},
    )

    metadata = json.loads(str(read_small_array(args.dataset, "meta_json").item()))
    print(f"Wrote {args.output.resolve()}")
    print(f"Sample {args.sample}: a/M={parameters[0]:.5f}, r0/M={parameters[1]:.5f}, w/M={parameters[2]:.5f}")
    print(f"Field={args.field}, shape={field.shape}, corpus split={metadata.get('split', 'unknown')}")


if __name__ == "__main__":
    main()