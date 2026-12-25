"""CLI for run.py and the equiv-dens entry point."""

import equiv_dens.compat  # noqa: F401 - apply patches before any schnetpack import

import argparse
import os
import subprocess
import sys
from pathlib import Path

from equiv_dens.paths import checkout_root, project_root

_REPO_ROOT = project_root()
_SRC = str(_REPO_ROOT / "src")


def _env_with_src():
    env = os.environ.copy()
    # A wheel must not accidentally load an unrelated cwd/src checkout.
    if checkout_root() is not None:
        env["PYTHONPATH"] = _SRC + os.pathsep + env.get("PYTHONPATH", "")
    return env


TRAIN_SCRIPTS = {
    "density": "equiv_dens.training.workflows.density",
    "joint": "equiv_dens.training.workflows.joint",
    "multiphase": "equiv_dens.training.workflows.multiphase",
    "energy": "equiv_dens.training.workflows.energy",
}


def _cmd_train(args: argparse.Namespace) -> int:
    config = args.config
    extra = args.extra or []
    if not config and extra:
        config, extra = extra[0], extra[1:]
    if not config:
        print(
            "Error: provide config, e.g. equiv-dens train @config/training/h2o_small_all_001.txt",
            file=sys.stderr,
        )
        return 1
    config_arg = config if config.startswith("@") else f"@{config}"
    module = TRAIN_SCRIPTS[args.mode]
    cmd = [sys.executable, "-m", module, config_arg] + extra
    return subprocess.call(cmd, cwd=str(_REPO_ROOT), env=_env_with_src())


def _cmd_md(args: argparse.Namespace) -> int:
    config = args.config
    extra = args.extra or []
    if not config and extra:
        config, extra = extra[0], extra[1:]
    if not config:
        print(
            "Error: provide config, e.g. equiv-dens md @config/md/nn/polythiophene_2mer.txt",
            file=sys.stderr,
        )
        return 1
    config_arg = config if config.startswith("@") else f"@{config}"
    module = "equiv_dens.commands.md"
    cmd = [sys.executable, "-m", module, config_arg] + extra
    return subprocess.call(cmd, cwd=str(_REPO_ROOT), env=_env_with_src())


def _cmd_gxtb_md(args: argparse.Namespace) -> int:
    config = args.config
    extra = args.extra or []
    if not config and extra:
        config, extra = extra[0], extra[1:]
    if not config:
        print(
            "Error: provide config, e.g. equiv-dens gxtb-md @config/md/gxtb/gxtb_polythiophene_2mer.txt",
            file=sys.stderr,
        )
        return 1
    config_arg = config if config.startswith("@") else f"@{config}"
    module = "equiv_dens.commands.gxtb_md"
    cmd = [sys.executable, "-m", module, config_arg] + extra
    return subprocess.call(cmd, cwd=str(_REPO_ROOT), env=_env_with_src())


def _cmd_infer(args: argparse.Namespace) -> int:
    model_path = Path(args.model)
    args_file = model_path / "args.txt" if model_path.is_dir() else model_path
    if not args_file.exists():
        print(f"Error: args file not found: {args_file}", file=sys.stderr)
        return 1
    traj = Path(args.trajectory)
    if not traj.exists():
        print(f"Error: trajectory not found: {traj}", file=sys.stderr)
        return 1
    module = "equiv_dens.commands.infer"
    cmd = [
        sys.executable,
        "-m", module,
        str(args_file),
        str(traj),
        "--batch_size",
        str(args.batch_size),
    ]
    if args.dpm_intor:
        cmd.append("--dpm_intor")
    return subprocess.call(cmd, cwd=str(_REPO_ROOT), env=_env_with_src())


def _cmd_test(args: argparse.Namespace) -> int:
    checkpoint = Path(args.checkpoint)
    args_file = checkpoint / "args.txt" if checkpoint.is_dir() else checkpoint
    if not args_file.exists():
        print(f"Error: args file not found: {args_file}", file=sys.stderr)
        return 1
    module = "equiv_dens.commands.evaluate"
    cmd = [sys.executable, "-m", module, f"@{args_file}"] + (args.extra or [])
    return subprocess.call(cmd, cwd=str(_REPO_ROOT), env=_env_with_src())


def _cmd_dipole(args: argparse.Namespace) -> int:
    module = "equiv_dens.commands.dipole"
    cmd = [
        sys.executable,
        "-m", module,
        "--trajectory", str(args.trajectory),
        "--model", str(args.model),
        "--start_frame", str(args.start_frame),
        "--output_dir", str(args.output_dir),
        "--device", str(args.device),
    ]
    if args.end_frame is not None:
        cmd.extend(["--end_frame", str(args.end_frame)])
    if args.args_file is not None:
        cmd.extend(["--args_file", str(args.args_file)])
    if args.np_dataset is not None:
        cmd.extend(["--np_dataset", str(args.np_dataset)])
    if args.skip_existing:
        cmd.append("--skip-existing")
    if args.oligomer is not None:
        cmd.extend(["--oligomer", str(args.oligomer)])
    if args.replica is not None:
        cmd.extend(["--replica", str(args.replica)])
    return subprocess.call(cmd, cwd=str(_REPO_ROOT), env=_env_with_src())


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="equiv_dens_ml unified entry point",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Unified entry point for equiv_dens_ml.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_train = subparsers.add_parser("train", help="Train a model")
    p_train.add_argument("--mode", choices=TRAIN_SCRIPTS, default="joint")
    p_train.add_argument(
        "config",
        nargs="?",
        type=str,
        help="Args config (e.g. @config/training/h2o_small_all_001.txt)",
    )
    p_train.add_argument("extra", nargs=argparse.REMAINDER, help="Extra args passed to train script")
    p_train.set_defaults(func=_cmd_train)

    p_md = subparsers.add_parser("md", help="Run ML-enhanced molecular dynamics")
    p_md.add_argument(
        "config",
        nargs="?",
        type=str,
        help="Args config (e.g. @config/md/nn/polythiophene_2mer.txt)",
    )
    p_md.add_argument("extra", nargs=argparse.REMAINDER, help="Extra args passed to schnetpack_md_run")
    p_md.set_defaults(func=_cmd_md)

    p_gxtb_md = subparsers.add_parser("gxtb-md", help="Run g-xtb MD (no model)")
    p_gxtb_md.add_argument(
        "config",
        nargs="?",
        type=str,
        help="Args config (e.g. @config/md/gxtb/gxtb_polythiophene_2mer.txt)",
    )
    p_gxtb_md.add_argument("extra", nargs=argparse.REMAINDER, help="Extra args passed to gxtb_md_run")
    p_gxtb_md.set_defaults(func=_cmd_gxtb_md)

    p_infer = subparsers.add_parser("infer", help="Inference on trajectory (density, energy, forces, dipole)")
    p_infer.add_argument("--model", "-m", required=True, help="Model dir (args.txt) or args file")
    p_infer.add_argument("--trajectory", "-t", required=True, help="Trajectory .npy")
    p_infer.add_argument("--batch-size", type=int, default=1)
    p_infer.add_argument("--dpm-intor", action="store_true")
    p_infer.set_defaults(func=_cmd_infer)

    p_test = subparsers.add_parser("test", help="Evaluate on dataset")
    p_test.add_argument(
        "--checkpoint",
        "-C",
        type=str,
        required=True,
        help="Path to model directory (contains args.txt) or args file",
    )
    p_test.set_defaults(func=_cmd_test)

    p_dipole = subparsers.add_parser("dipole", help="Compute dipoles along a .npy/.npz/.xyz trajectory")
    p_dipole.add_argument("--trajectory", "-t", type=str, required=True, help="Trajectory .npy, .npz, or .xyz")
    p_dipole.add_argument("--model", "-m", type=str, required=True, help="Model run directory")
    p_dipole.add_argument("--start_frame", type=int, default=0, help="Start frame (inclusive)")
    p_dipole.add_argument("--end_frame", type=int, default=None, help="End frame (exclusive; default: all)")
    p_dipole.add_argument("--output_dir", "-o", type=str, default="scratch/dipole", help="Output directory or .npz")
    p_dipole.add_argument("--args_file", type=str, default=None, help="Optional args.txt override")
    p_dipole.add_argument("--np_dataset", type=str, default=None, help="Optional reference .npy for basis/scaling")
    p_dipole.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"], help="Compute device")
    p_dipole.add_argument("--skip-existing", action="store_true", help="Resume from existing output .npz")
    p_dipole.add_argument("--oligomer", type=str, default=None, help="Optional label/subdir")
    p_dipole.add_argument("--replica", type=int, default=None, help="Optional replica index")
    p_dipole.set_defaults(func=_cmd_dipole)

    p_experiment = subparsers.add_parser("experiment", help="Run repository-local experiments")
    p_experiment.add_argument("campaign", choices=["jacs"])
    p_experiment.add_argument("action", choices=["list", "run", "submit"])
    p_experiment.add_argument("task", nargs="?")
    p_experiment.add_argument("extra", nargs=argparse.REMAINDER)
    from equiv_dens.commands.experiment import dispatch
    p_experiment.set_defaults(func=dispatch)

    args, unknown = parser.parse_known_args(argv)
    if args.command == "test":
        # args files and flags for the evaluation, in their order (the test subparser has no REMAINDER argument)
        args.extra = list(getattr(args, "extra", None) or []) + unknown
    elif unknown:
        parser.error(f"unrecognized arguments: {' '.join(unknown)}")
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
