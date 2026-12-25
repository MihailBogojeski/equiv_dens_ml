#!/usr/bin/env python3
"""Compute dipole moments and energies along any .npy/.npz/.xyz trajectory."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import time

from ase import Atoms
from ase.io import read as ase_read
import numpy as np
import torch
from tqdm import tqdm

from equiv_dens.md.dft_network_calculator import DenSNetCalculator, load_densnet_calculator

GLOBAL_RANDOM_SEED = 42
_TYPE_KEYS = ("atom_numbers", "atom_types", "numbers", "Z")


class ASECalculatorWrapper(DenSNetCalculator):
    """Compatibility wrapper around DenSNetCalculator."""

    def __init__(self, model, data_atoms=None, grid_spec=None, grid_sampling_fn=None,
                 density_expansion=False, use_gpu=False, cutoff=5.0, atom_dens=None,
                 atom_dens_type=None, cpu_grid_generation=True, profiler=None,
                 gpu_grid_acceleration=False, **kwargs):
        super().__init__(
            model=model,
            cutoff=cutoff,
            use_gpu=use_gpu,
            grid_spec=grid_spec,
            grid_sampling_fn=grid_sampling_fn,
            need_density_grid=density_expansion,
            atom_dens=atom_dens,
            atom_dens_type=atom_dens_type,
            remove_atom_density=(atom_dens is not None),
            **kwargs,
        )


def load_dipole_model(model_path: Path, device: str = "cuda", args_file=None,
                      np_dataset=None, pyscf_grid=None):
    """Load any DenSNet run directory and return a DenSNetCalculator."""
    use_gpu = (device == "cuda") and torch.cuda.is_available()
    return load_densnet_calculator(
        restart=model_path,
        args_file=args_file,
        np_dataset=np_dataset,
        use_gpu=use_gpu,
        pyscf_grid=pyscf_grid,
    )


def load_polythiophene_model(model_path: Path, device: str = "cuda", cpu_grid_generation: bool = True,
                             enable_grid_caching: bool = False, gpu_grid_acceleration: bool = False,
                             oligomer: str = None, args_file=None, np_dataset=None):
    """Compatibility alias for load_dipole_model; returns (calculator, None)."""
    calc = load_dipole_model(model_path, device=device, args_file=args_file, np_dataset=np_dataset)
    return calc, None


def load_trajectory_frames(traj_file: Path, start_frame: int = 0, end_frame: int | None = None):
    """Load frames [start_frame:end_frame] from a .npy/.npz (positions + atom types) or ASE trajectory."""
    suffix = traj_file.suffix.lower()
    if suffix in {".npy", ".npz"}:
        if suffix == ".npy":
            raw = np.load(str(traj_file), allow_pickle=True)
            data = raw.item() if raw.ndim == 0 else raw
        else:
            data = dict(np.load(str(traj_file), allow_pickle=True))
        if not isinstance(data, dict):
            raise ValueError(f"{traj_file} must store a dict with 'positions' and atom types")
        if "positions" not in data:
            raise KeyError(f"{traj_file} is missing 'positions' (found {sorted(data)})")
        type_key = next((k for k in _TYPE_KEYS if k in data), None)
        if type_key is None:
            raise KeyError(f"{traj_file} needs one of {_TYPE_KEYS} (found {sorted(data)})")

        positions = data["positions"]
        atom_types = data[type_key]
        if getattr(positions, "dtype", None) != object:
            positions = np.asarray(positions)
            if positions.ndim == 2:
                positions = positions[None, :, :]
        n_total = len(positions)
        end = n_total if end_frame is None else min(end_frame, n_total)

        const_types = None
        if getattr(atom_types, "dtype", None) != object:
            arr_types = np.asarray(atom_types)
            if arr_types.ndim == 1:
                const_types = arr_types

        atoms_list = []
        for idx in range(start_frame, end):
            pos = np.asarray(positions[idx], dtype=np.float64)
            nums = const_types if const_types is not None else np.asarray(atom_types[idx])
            nums = np.asarray(nums, dtype=np.int64).reshape(-1)
            mask = nums > 0
            atoms_list.append(Atoms(numbers=nums[mask], positions=pos[mask]))
        return atoms_list, start_frame, end

    index = f"{start_frame}:" if end_frame is None else f"{start_frame}:{end_frame}"
    atoms_list = ase_read(str(traj_file), index=index)
    if not isinstance(atoms_list, list):
        atoms_list = [atoms_list]
    return atoms_list, start_frame, start_frame + len(atoms_list)


def _save_npz(output_file: Path, frame_indices, dipole_moments, energies, metadata=None, is_checkpoint=False):
    output_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "frame_indices": np.asarray(frame_indices, dtype=np.int64),
        "dipole_moments": np.asarray(dipole_moments, dtype=np.float64),
        "energies": np.asarray(energies, dtype=np.float64),
    }
    if metadata is not None:
        payload["metadata"] = json.dumps(metadata)
    if is_checkpoint:
        payload["is_checkpoint"] = True
        payload["timestamp"] = time.time()
    np.savez_compressed(output_file, **payload)


def process_frame_range(traj_file: Path, calculator, start_frame: int = 0,
                        end_frame: int | None = None, output_file: Path | None = None,
                        skip_existing: bool = False, checkpoint_interval: int = 50,
                        seed: int = GLOBAL_RANDOM_SEED, oligomer: str | None = None,
                        replica: int | None = None):
    """Evaluate dipole moments and energies over [start_frame, end_frame) and save compressed .npz."""
    t0 = time.time()
    atoms_list, start_frame, end_frame = load_trajectory_frames(traj_file, start_frame, end_frame)
    n_frames = len(atoms_list)
    if output_file is None:
        output_file = Path(f"{traj_file.stem}_frames_{start_frame}_{end_frame}.npz")

    existing = {}
    if skip_existing and output_file.exists():
        cached = np.load(output_file)
        for idx, dip, en in zip(cached["frame_indices"], cached["dipole_moments"], cached["energies"]):
            existing[int(idx)] = (np.asarray(dip, dtype=np.float64), float(en))

    frame_indices, dipole_moments, energies = [], [], []
    pending = []
    for i in range(n_frames):
        frame_idx = start_frame + i
        if frame_idx in existing:
            dip, en = existing[frame_idx]
            frame_indices.append(frame_idx)
            dipole_moments.append(dip)
            energies.append(en)
        else:
            pending.append(i)

    pbar = tqdm(pending, total=len(pending), desc=f"{traj_file.name} [{start_frame}:{end_frame})", unit="frame")
    for count, i in enumerate(pbar, start=1):
        frame_idx = start_frame + i
        atoms = atoms_list[i]
        np.random.seed(seed)
        torch.manual_seed(seed)
        atoms.calc = calculator
        dipole = np.asarray(atoms.get_dipole_moment(), dtype=np.float64).reshape(-1)[:3]
        energy = float(atoms.get_potential_energy())
        frame_indices.append(frame_idx)
        dipole_moments.append(dipole)
        energies.append(energy)
        pbar.set_postfix({"|mu|": f"{np.linalg.norm(dipole):.2f}"})
        if checkpoint_interval > 0 and count % checkpoint_interval == 0:
            _save_npz(output_file, frame_indices, dipole_moments, energies, is_checkpoint=True)
    pbar.close()

    order = np.argsort(frame_indices)
    frame_indices = np.asarray(frame_indices, dtype=np.int64)[order]
    dipole_moments = np.asarray(dipole_moments, dtype=np.float64)[order]
    energies = np.asarray(energies, dtype=np.float64)[order]
    elapsed = time.time() - t0

    mags = np.linalg.norm(dipole_moments, axis=1) if len(dipole_moments) else np.array([0.0])
    results = {
        "trajectory_file": str(traj_file),
        "start_frame": start_frame,
        "end_frame": end_frame,
        "n_frames": int(len(frame_indices)),
        "n_frames_computed": int(len(pending)),
        "n_frames_cached": int(len(existing)),
        "statistics": {
            "dipole_magnitude_mean": float(np.mean(mags)),
            "dipole_magnitude_std": float(np.std(mags)),
            "energy_mean": float(np.nanmean(energies)) if len(energies) else float("nan"),
            "energy_std": float(np.nanstd(energies)) if len(energies) else float("nan"),
        },
        "timing": {
            "total_seconds": elapsed,
            "seconds_per_frame": elapsed / len(pending) if pending else 0.0,
        },
        "timestamp": datetime.now().isoformat(),
    }
    if oligomer is not None:
        results["oligomer"] = oligomer
    if replica is not None:
        results["replica"] = replica

    _save_npz(output_file, frame_indices, dipole_moments, energies, metadata=results)
    print(f"Saved {len(frame_indices)} frames to {output_file} ({elapsed:.1f}s)")
    return results


def _resolve_output_file(output: Path, traj_file: Path, start_frame: int, end_frame: int | None,
                         oligomer: str | None, replica: int | None) -> Path:
    if output.suffix.lower() == ".npz":
        return output
    end_tag = "end" if end_frame is None else str(end_frame)
    if oligomer is not None:
        rep = 0 if replica is None else replica
        return output / oligomer / f"replica_{rep}" / f"frames_{start_frame}_{end_tag}.npz"
    return output / f"{traj_file.stem}_frames_{start_frame}_{end_tag}.npz"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Compute dipole moments and energies along a .npy/.npz/.xyz trajectory",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--trajectory", "-t", type=str, required=True, help="Trajectory .npy, .npz, or .xyz file")
    parser.add_argument("--model", "--model_path", dest="model_path", type=str, required=True, help="Model run directory")
    parser.add_argument("--output_dir", "--output", "-o", dest="output", type=str, default="scratch/dipole",
                        help="Output directory or .npz file path")
    parser.add_argument("--start_frame", type=int, default=0, help="First frame (inclusive)")
    parser.add_argument("--end_frame", type=int, default=None, help="Last frame (exclusive; default: all)")
    parser.add_argument("--args_file", type=str, default=None, help="Optional args.txt override")
    parser.add_argument("--np_dataset", type=str, default=None, help="Optional reference dataset .npy for basis/scaling")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"], help="Compute device")
    parser.add_argument("--skip-existing", action="store_true", help="Resume from existing output .npz")
    parser.add_argument("--seed", type=int, default=GLOBAL_RANDOM_SEED, help="RNG seed for deterministic grid sampling")
    parser.add_argument("--oligomer", type=str, default=None, help="Optional label/subdir (e.g. 8mer)")
    parser.add_argument("--replica", type=int, default=None, help="Optional replica index")
    # Legacy flags kept as no-ops for existing SLURM scripts.
    parser.add_argument("--cpu-grid", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--gpu-grid", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--gpu-grid-accel", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--num-workers", type=int, default=1, help=argparse.SUPPRESS)

    args = parser.parse_args(argv)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    model_path = Path(args.model_path)
    traj_file = Path(args.trajectory)
    if not model_path.exists():
        print(f"Error: Model path not found: {model_path}", file=sys.stderr)
        return 1
    if not traj_file.exists():
        print(f"Error: Trajectory file not found: {traj_file}", file=sys.stderr)
        return 1

    calculator = load_dipole_model(
        model_path,
        device=args.device,
        args_file=args.args_file,
        np_dataset=args.np_dataset,
    )
    output_file = _resolve_output_file(
        Path(args.output), traj_file, args.start_frame, args.end_frame, args.oligomer, args.replica
    )
    process_frame_range(
        traj_file,
        calculator,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
        output_file=output_file,
        skip_existing=args.skip_existing,
        seed=args.seed,
        oligomer=args.oligomer,
        replica=args.replica,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
