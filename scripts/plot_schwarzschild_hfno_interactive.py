"""Create an interactive 3-D browser view of a Schwarzschild hFNO result.

The script accepts either a canonical field cache or the aligned ``k=4`` and
``k=2`` corpora plus a trained checkpoint. The generated HTML is self-contained
and can be opened directly in a browser.

Examples
--------
Use a cache produced by ``make_hybrid_paper_figs.py``::

    python scripts/plot_schwarzschild_hfno_interactive.py \
        --cache outputs/hybrid/fno_sw_gate_s1em3_t100/field_cache/canonical.npz

Evaluate one held-out corpus member and then plot it::

    python scripts/plot_schwarzschild_hfno_interactive.py \
        --config configs/hybrid_sw_gate_s1em3_t100.yaml \
        --split test --sample 0
"""
from __future__ import annotations

import argparse
import json
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@dataclass
class FieldBundle:
    """Fields and metadata needed by the interactive dashboard."""

    x: np.ndarray
    t: np.ndarray
    fine: np.ndarray
    prior: np.ndarray
    hybrid: np.ndarray
    ground_truth: Optional[np.ndarray]
    parameters: np.ndarray
    source: str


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
            member = archive.open(f"{key}.npy")
        except KeyError as error:
            raise KeyError(f"{path} does not contain {key!r}") from error
        with member:
            shape, dtype, fortran_order = _read_npy_header(member)
            if fortran_order or not shape:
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
    """Read one coordinate or metadata array from an NPZ archive."""
    with np.load(path, allow_pickle=True) as archive:
        if key not in archive:
            raise KeyError(f"{path} does not contain {key!r}")
        return np.asarray(archive[key])


def load_cache(path: Path) -> FieldBundle:
    """Load the canonical field-cache format used by the paper-figure script."""
    with np.load(path, allow_pickle=True) as archive:
        required = {"x", "t", "psi_fine", "psi_coarse_up", "psi_hybrid"}
        missing = sorted(required.difference(archive.files))
        if missing:
            raise KeyError(f"Cache is missing required arrays: {', '.join(missing)}")
        fine = np.asarray(archive["psi_fine"], dtype=np.float64)
        prior = np.asarray(archive["psi_coarse_up"], dtype=np.float64)
        hybrid = np.asarray(archive["psi_hybrid"], dtype=np.float64)
        if "ground_truth" in archive:
            ground_truth = np.asarray(archive["ground_truth"], dtype=np.float64)
        elif "psi_richardson" in archive:
            ground_truth = np.asarray(archive["psi_richardson"], dtype=np.float64)
        else:
            ground_truth = None
        if "parameters" in archive:
            parameters = np.asarray(archive["parameters"], dtype=float)
        else:
            parameters = np.array([1.0, 4.0, 5.0], dtype=float)
        return FieldBundle(
            x=np.asarray(archive["x"], dtype=float),
            t=np.asarray(archive["t"], dtype=float),
            fine=fine,
            prior=prior,
            hybrid=hybrid,
            ground_truth=ground_truth,
            parameters=parameters,
            source=f"cache: {path}",
        )


def _load_state(model, checkpoint: Path, device: str) -> None:
    """Load a project checkpoint into a constructed hFNO model."""
    import torch

    state = torch.load(checkpoint, map_location=device, weights_only=False)
    if isinstance(state, dict) and "model_state" in state:
        state = state["model_state"]
    if isinstance(state, dict):
        state.pop("_metadata", None)
    model.load_state_dict(state)


def evaluate_corpus_sample(
    config_path: Path,
    dataset_k4: Path,
    dataset_k2: Path,
    checkpoint: Path,
    split: str,
    sample: int,
    device_name: str,
) -> FieldBundle:
    """Evaluate one aligned corpus member with the trained Schwarzschild hFNO."""
    import torch

    from src.config import load_config
    from src.hybrid_data_pipe import upsample_to_fine
    from src.hybrid_fno import build_hybrid_fno

    for path in (config_path, dataset_k4, dataset_k2, checkpoint):
        if not path.is_file():
            raise FileNotFoundError(path)

    config = load_config(str(config_path))
    x_fine = read_small_array(dataset_k4, "x_fine").astype(float)
    t_fine = read_small_array(dataset_k4, "t_fine").astype(float)
    x_k4 = read_small_array(dataset_k4, "x_coarse").astype(float)
    t_k4 = read_small_array(dataset_k4, "t_coarse").astype(float)
    x_k2 = read_small_array(dataset_k2, "x_coarse").astype(float)
    t_k2 = read_small_array(dataset_k2, "t_coarse").astype(float)

    prefix = f"{split}_"
    fine = read_sample(dataset_k4, f"{prefix}Phi_fine", sample).astype(np.float64)
    coarse_k4 = read_sample(dataset_k4, f"{prefix}Phi_coarse", sample).astype(np.float64)
    coarse_k2 = read_sample(dataset_k2, f"{prefix}Phi_coarse", sample).astype(np.float64)
    potential = read_sample(dataset_k4, f"{prefix}V_fine", sample).astype(np.float64)
    parameters = read_sample(dataset_k4, f"{prefix}P", sample).astype(float)

    prior = upsample_to_fine(coarse_k4, x_k4, t_k4, x_fine, t_fine, method="quintic")
    upsampled_k2 = upsample_to_fine(coarse_k2, x_k2, t_k2, x_fine, t_fine, method="quintic")
    ground_truth = (4.0 * upsampled_k2 - prior) / 3.0

    n_t, n_x = fine.shape
    inputs = np.empty((1, 5, n_t, n_x), dtype=np.float32)
    inputs[0, 0] = prior.astype(np.float32)
    inputs[0, 1] = np.broadcast_to(prior[0].astype(np.float32), (n_t, n_x))
    inputs[0, 2] = np.broadcast_to(potential.astype(np.float32), (n_t, n_x))
    inputs[0, 3] = np.full((n_t, n_x), float(parameters[0]), dtype=np.float32)
    dt_k4 = float(t_k4[1] - t_k4[0])
    velocity_k4 = (coarse_k4[1] - coarse_k4[0]) / dt_k4
    velocity = np.interp(x_fine, x_k4, velocity_k4).astype(np.float32)
    inputs[0, 4] = np.broadcast_to(velocity, (n_t, n_x))

    if device_name == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = device_name
    model = build_hybrid_fno(config).to(device)
    _load_state(model, checkpoint, device)
    model.eval()
    with torch.no_grad():
        correction = model(torch.from_numpy(inputs).to(device)).cpu().numpy()[0, 0]
    hybrid = prior + correction.astype(np.float64)

    expected = (t_fine.size, x_fine.size)
    for name, field in {
        "fine": fine,
        "prior": prior,
        "ground truth": ground_truth,
        "hFNO": hybrid,
    }.items():
        if field.shape != expected:
            raise ValueError(f"Unexpected {name} shape {field.shape}; expected {expected}")

    return FieldBundle(
        x=x_fine,
        t=t_fine,
        fine=fine,
        prior=prior,
        hybrid=hybrid,
        ground_truth=ground_truth,
        parameters=parameters,
        source=f"{split} sample {sample}; checkpoint: {checkpoint}",
    )


def evaluate_canonical(
    config_path: Path,
    dataset_config_path: Path,
    checkpoint: Path,
    device_name: str,
) -> FieldBundle:
    """Solve and evaluate the reported canonical Schwarzschild configuration."""
    import copy
    import torch

    from src.config import load_config
    from src.fd_solver import solve_fd
    from src.hybrid_data_pipe import upsample_to_fine
    from src.hybrid_fno import build_hybrid_fno

    for path in (config_path, dataset_config_path, checkpoint):
        if not path.is_file():
            raise FileNotFoundError(path)

    model_config = load_config(str(config_path))
    dataset_config = load_config(str(dataset_config_path))
    mass, centre, width = 1.0, 4.0, 5.0
    base_dx = float(dataset_config["fd"]["dx"])
    base_dt = float(dataset_config["fd"]["dt"])

    def solve(dx: float, dt: float, coarse: bool) -> dict[str, np.ndarray]:
        config = copy.deepcopy(dataset_config)
        config["physics"]["M"] = mass
        config["initial_data"].update({"A": 1.0, "x0": centre, "sigma": width})
        config["fd"]["dx"] = dx
        config["fd"]["dt"] = dt
        if coarse:
            if "coarse_space_scheme" in dataset_config["fd"]:
                config["fd"]["space_scheme"] = dataset_config["fd"]["coarse_space_scheme"]
            if "coarse_bc_order" in dataset_config["fd"]:
                config["fd"]["bc_order"] = dataset_config["fd"]["coarse_bc_order"]
        return solve_fd(config)

    fine_solution = solve(base_dx, base_dt, coarse=False)
    k2_solution = solve(2.0 * base_dx, 2.0 * base_dt, coarse=True)
    k4_solution = solve(4.0 * base_dx, 4.0 * base_dt, coarse=True)
    x_fine = np.asarray(fine_solution["x"], dtype=float)
    t_fine = np.asarray(fine_solution["t"], dtype=float)
    fine = np.asarray(fine_solution["phi"], dtype=np.float64)
    prior = upsample_to_fine(
        np.asarray(k4_solution["phi"]),
        np.asarray(k4_solution["x"]),
        np.asarray(k4_solution["t"]),
        x_fine,
        t_fine,
        method="quintic",
    )
    upsampled_k2 = upsample_to_fine(
        np.asarray(k2_solution["phi"]),
        np.asarray(k2_solution["x"]),
        np.asarray(k2_solution["t"]),
        x_fine,
        t_fine,
        method="quintic",
    )
    ground_truth = (4.0 * upsampled_k2 - prior) / 3.0

    n_t, n_x = fine.shape
    inputs = np.empty((1, 5, n_t, n_x), dtype=np.float32)
    inputs[0, 0] = prior.astype(np.float32)
    inputs[0, 1] = np.broadcast_to(prior[0].astype(np.float32), (n_t, n_x))
    inputs[0, 2] = np.broadcast_to(
        np.asarray(fine_solution["V"], dtype=np.float32), (n_t, n_x)
    )
    inputs[0, 3] = np.full((n_t, n_x), mass, dtype=np.float32)
    coarse_field = np.asarray(k4_solution["phi"])
    coarse_time = np.asarray(k4_solution["t"])
    coarse_x = np.asarray(k4_solution["x"])
    velocity_coarse = (coarse_field[1] - coarse_field[0]) / float(coarse_time[1] - coarse_time[0])
    velocity = np.interp(x_fine, coarse_x, velocity_coarse).astype(np.float32)
    inputs[0, 4] = np.broadcast_to(velocity, (n_t, n_x))

    if device_name == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = device_name
    model = build_hybrid_fno(model_config).to(device)
    _load_state(model, checkpoint, device)
    model.eval()
    with torch.no_grad():
        correction = model(torch.from_numpy(inputs).to(device)).cpu().numpy()[0, 0]
    hybrid = prior + correction.astype(np.float64)
    return FieldBundle(
        x=x_fine,
        t=t_fine,
        fine=fine,
        prior=prior,
        hybrid=hybrid,
        ground_truth=ground_truth,
        parameters=np.array([mass, centre, width], dtype=float),
        source=f"canonical solve; checkpoint: {checkpoint}",
    )


def write_cache(path: Path, bundle: FieldBundle) -> None:
    """Store an evaluated field bundle for quick repeat visualization."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "x": bundle.x,
        "t": bundle.t,
        "psi_fine": bundle.fine,
        "psi_coarse_up": bundle.prior,
        "psi_hybrid": bundle.hybrid,
        "parameters": bundle.parameters,
    }
    if bundle.ground_truth is not None:
        payload["ground_truth"] = bundle.ground_truth
    np.savez_compressed(path, **payload)


def downsample_indices(size: int, maximum: int) -> np.ndarray:
    """Return evenly spaced indices including both endpoints."""
    if size <= maximum:
        return np.arange(size)
    return np.unique(np.linspace(0, size - 1, maximum, dtype=int))


def relative_l2(reference: np.ndarray, estimate: np.ndarray) -> float:
    """Return the relative L2 field error."""
    return float(np.linalg.norm(estimate - reference) / (np.linalg.norm(reference) + 1.0e-30))


def field_options(bundle: FieldBundle) -> dict[str, np.ndarray]:
    """Return all scalar fields offered by the dashboard selector."""
    fields = {
        "hFNO field": bundle.hybrid,
        "Fine FD reference": bundle.fine,
        "Numerical prior": bundle.prior,
        "Predicted correction": bundle.hybrid - bundle.prior,
        "Absolute hFNO error": np.abs(bundle.hybrid - bundle.fine),
        "Absolute prior error": np.abs(bundle.prior - bundle.fine),
    }
    if bundle.ground_truth is not None:
        fields["Ground truth field"] = bundle.ground_truth
        fields["Correction target"] = bundle.ground_truth - bundle.prior
    return fields


def title_text(bundle: FieldBundle, selected: str) -> str:
    """Return a compact title containing parameters and measured field errors."""
    mass, centre, width = bundle.parameters[:3]
    return (
        f"Schwarzschild hFNO: {selected} | "
        f"M={mass:.4g}, x0/M={centre:.4g}, sigma0/M={width:.4g} | "
        f"rL2 prior={100.0 * relative_l2(bundle.fine, bundle.prior):.3f}%, "
        f"hFNO={100.0 * relative_l2(bundle.fine, bundle.hybrid):.3f}%"
    )


def build_figure(
    bundle: FieldBundle,
    max_t: int = 220,
    max_x: int = 220,
    observer_x: float = 10.0,
) -> go.Figure:
    """Build interactive field surfaces, heatmap, and observer diagnostics."""
    t_index = downsample_indices(bundle.t.size, max_t)
    x_index = downsample_indices(bundle.x.size, max_x)
    t_plot = bundle.t[t_index]
    x_plot = bundle.x[x_index]
    fields = field_options(bundle)
    labels = list(fields)
    selected = labels[0]
    selected_field = fields[selected]
    h_error = np.abs(bundle.hybrid - bundle.fine)
    observer_index = int(np.argmin(np.abs(bundle.x - observer_x)))
    observer_coordinate = float(bundle.x[observer_index])

    figure = make_subplots(
        rows=2,
        cols=2,
        specs=[[{"type": "surface"}, {"type": "surface"}],
               [{"type": "heatmap"}, {"type": "xy"}]],
        subplot_titles=(
            "Selected field",
            "Absolute hFNO error",
            "Selected field on the space-time grid",
            f"Waveform at x/M = {observer_coordinate:.3g}",
        ),
        vertical_spacing=0.10,
        horizontal_spacing=0.08,
    )

    selected_values = selected_field[np.ix_(t_index, x_index)].T
    error_values = h_error[np.ix_(t_index, x_index)].T
    figure.add_trace(
        go.Surface(
            x=t_plot,
            y=x_plot,
            z=selected_values,
            colorscale="RdBu",
            cmid=0.0,
            colorbar=dict(title="field", x=0.43, len=0.36, y=0.80),
            hovertemplate="t/M=%{x:.3f}<br>x/M=%{y:.3f}<br>value=%{z:.5g}<extra></extra>",
            name=selected,
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Surface(
            x=t_plot,
            y=x_plot,
            z=error_values,
            colorscale="Inferno",
            colorbar=dict(title="|error|", x=0.98, len=0.36, y=0.80),
            hovertemplate="t/M=%{x:.3f}<br>x/M=%{y:.3f}<br>|error|=%{z:.5g}<extra></extra>",
            name="Absolute hFNO error",
        ),
        row=1,
        col=2,
    )
    figure.add_trace(
        go.Heatmap(
            x=t_plot,
            y=x_plot,
            z=selected_values,
            colorscale="RdBu",
            zmid=0.0,
            colorbar=dict(title="field", x=0.43, len=0.28, y=0.22),
            hovertemplate="t/M=%{x:.3f}<br>x/M=%{y:.3f}<br>value=%{z:.5g}<extra></extra>",
            name=f"{selected} heatmap",
        ),
        row=2,
        col=1,
    )
    waveform_fields = [
        ("Fine FD reference", bundle.fine, "#111111", "solid"),
        ("hFNO", bundle.hybrid, "#0072B2", "dash"),
        ("Numerical prior", bundle.prior, "#D55E00", "dot"),
    ]
    if bundle.ground_truth is not None:
        waveform_fields.append(("Ground truth", bundle.ground_truth, "#008C95", "dashdot"))
    for name, values, colour, dash in waveform_fields:
        figure.add_trace(
            go.Scatter(
                x=bundle.t,
                y=values[:, observer_index],
                mode="lines",
                line=dict(color=colour, width=2.0, dash=dash),
                name=name,
                hovertemplate="t/M=%{x:.3f}<br>Phi=%{y:.5g}<extra></extra>",
            ),
            row=2,
            col=2,
        )

    buttons = []
    for label, values in fields.items():
        reduced = values[np.ix_(t_index, x_index)].T
        is_nonnegative = label.startswith("Absolute")
        buttons.append(
            dict(
                label=label,
                method="update",
                args=[
                    {
                        "z": [reduced, error_values, reduced],
                        "colorscale": ["Inferno" if is_nonnegative else "RdBu", "Inferno",
                                       "Inferno" if is_nonnegative else "RdBu"],
                    },
                    {
                        "title": {"text": title_text(bundle, label)},
                        "scene": {"zaxis": {"title": label}},
                    },
                ],
            )
        )

    figure.update_layout(
        title=dict(text=title_text(bundle, selected), x=0.5),
        height=1120,
        margin=dict(l=55, r=75, t=115, b=55),
        updatemenus=[dict(
            buttons=buttons,
            direction="down",
            x=0.01,
            y=1.06,
            xanchor="left",
            yanchor="top",
            showactive=True,
        )],
        legend=dict(orientation="h", x=0.53, y=0.43),
        autosize=True,
    )
    for row, column, z_title in ((1, 1, selected), (1, 2, "Absolute hFNO error")):
        figure.update_scenes(
            xaxis_title="t / M",
            yaxis_title="x / M",
            zaxis_title=z_title,
            aspectmode="manual",
            aspectratio=dict(x=1.45, y=1.0, z=0.55),
            row=row,
            col=column,
        )
    figure.update_xaxes(title_text="t / M", row=2, col=1)
    figure.update_yaxes(title_text="x / M", row=2, col=1)
    figure.update_xaxes(title_text="t / M", row=2, col=2)
    figure.update_yaxes(title_text="Phi(t, xq)", row=2, col=2)
    figure.add_annotation(
        text=bundle.source,
        x=0.0,
        y=-0.06,
        xref="paper",
        yref="paper",
        showarrow=False,
        xanchor="left",
        font=dict(size=11, color="#66717E"),
    )
    return figure


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="Canonical field-cache NPZ")
    parser.add_argument(
        "--canonical",
        action="store_true",
        help="Solve the canonical configuration and evaluate the supplied checkpoint",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/hybrid_sw_gate_s1em3_t100.yaml"),
        help="Reported Schwarzschild hFNO training configuration",
    )
    parser.add_argument("--dataset-k4", type=Path, help="Aligned k=4 corpus override")
    parser.add_argument("--dataset-k2", type=Path, help="Aligned k=2 corpus override")
    parser.add_argument("--checkpoint", type=Path, help="Checkpoint override")
    parser.add_argument(
        "--dataset-config",
        type=Path,
        default=Path("configs/hybrid_sw_dataset_t100.yaml"),
        help="Finite-difference configuration used by --canonical",
    )
    parser.add_argument(
        "--write-cache",
        type=Path,
        help="Optional destination for fields generated by --canonical",
    )
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--observer-x", type=float, default=10.0)
    parser.add_argument("--max-t", type=int, default=220)
    parser.add_argument("--max-x", type=int, default=220)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/hybrid/schwarzschild_hfno_interactive.html"),
    )
    return parser.parse_args()


def resolve_model_paths(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    """Resolve corpus and checkpoint paths from command-line overrides/config."""
    from src.config import load_config

    config = load_config(str(args.config))
    dataset_k4 = args.dataset_k4 or Path(config["dataset"]["path"])
    dataset_k2 = args.dataset_k2 or Path(config["dataset"]["path_k2"])
    checkpoint = args.checkpoint or Path(config["logging"]["out_dir"]) / "model_best.pt"
    return dataset_k4, dataset_k2, checkpoint


def main() -> None:
    """Load or evaluate one field bundle and write a self-contained HTML page."""
    args = parse_args()
    if args.cache is not None and args.canonical:
        raise ValueError("Choose either --cache or --canonical, not both")
    if args.cache is not None:
        if not args.cache.is_file():
            raise FileNotFoundError(args.cache)
        bundle = load_cache(args.cache)
    elif args.canonical:
        if args.checkpoint is None:
            raise ValueError("--canonical requires --checkpoint")
        bundle = evaluate_canonical(
            args.config,
            args.dataset_config,
            args.checkpoint,
            args.device,
        )
        if args.write_cache is not None:
            write_cache(args.write_cache, bundle)
            print(f"Wrote {args.write_cache.resolve()}")
    else:
        dataset_k4, dataset_k2, checkpoint = resolve_model_paths(args)
        bundle = evaluate_corpus_sample(
            args.config,
            dataset_k4,
            dataset_k2,
            checkpoint,
            args.split,
            args.sample,
            args.device,
        )

    figure = build_figure(bundle, args.max_t, args.max_x, args.observer_x)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.write_html(
        args.output,
        include_plotlyjs=True,
        full_html=True,
        config={"responsive": True, "displaylogo": False},
    )

    metrics = {
        "prior_relative_l2": relative_l2(bundle.fine, bundle.prior),
        "hfno_relative_l2": relative_l2(bundle.fine, bundle.hybrid),
    }
    print(f"Wrote {args.output.resolve()}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()