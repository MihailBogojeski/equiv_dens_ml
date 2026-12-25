"""Unit tests for the general dipole command on .npy/.npz trajectories."""

from ase.calculators.calculator import Calculator, all_changes
import numpy as np

from equiv_dens.commands.dipole import load_trajectory_frames, process_frame_range


class _DummyDipoleCalc(Calculator):
    implemented_properties = ["energy", "forces", "dipole"]

    def __init__(self):
        super().__init__()
        self.calls = 0

    def calculate(self, atoms=None, properties=("energy", "dipole"), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.calls += 1
        pos = atoms.get_positions()
        self.results = {
            "energy": float(pos.sum()),
            "forces": np.zeros_like(pos),
            "dipole": pos.mean(axis=0),
        }


def test_load_npy_1d_atom_types_and_zero_padding(tmp_path):
    traj = tmp_path / "mol.npy"
    positions = np.arange(3 * 4 * 3, dtype=np.float64).reshape(3, 4, 3)
    atom_types = np.array([8, 1, 1, 0], dtype=np.int64)
    np.save(traj, {"positions": positions, "atom_types": atom_types})

    frames, start, end = load_trajectory_frames(traj, start_frame=1, end_frame=3)
    assert (start, end) == (1, 3)
    assert len(frames) == 2
    assert list(frames[0].get_atomic_numbers()) == [8, 1, 1]
    np.testing.assert_allclose(frames[0].get_positions(), positions[1, :3])


def test_process_frame_range_and_resume(tmp_path):
    traj = tmp_path / "traj.npy"
    positions = np.arange(4 * 2 * 3, dtype=np.float64).reshape(4, 2, 3)
    atom_numbers = np.tile(np.array([6, 8]), (4, 1))
    np.save(traj, {"positions": positions, "atom_numbers": atom_numbers})

    out = tmp_path / "dipoles.npz"
    calc = _DummyDipoleCalc()
    res = process_frame_range(traj, calc, start_frame=0, end_frame=4, output_file=out, checkpoint_interval=2)
    assert res["n_frames"] == 4
    assert calc.calls == 4

    saved = np.load(out)
    np.testing.assert_array_equal(saved["frame_indices"], [0, 1, 2, 3])
    np.testing.assert_allclose(saved["dipole_moments"], positions.mean(axis=1))
    np.testing.assert_allclose(saved["energies"], positions.sum(axis=(1, 2)))

    calc2 = _DummyDipoleCalc()
    res2 = process_frame_range(traj, calc2, start_frame=0, end_frame=4, output_file=out, skip_existing=True)
    assert res2["n_frames_cached"] == 4
    assert calc2.calls == 0
