"""Explicit server variants for tuning the public (or AsyncEP) service.

Overrides are applied after the measurement contract is fixed, so they appear
only as treatment differences and must be declared when comparing arms.
"""
import hashlib
from pathlib import Path
import re

ENV_NAME = re.compile(r"[A-Z_][A-Z0-9_]*")


def add_arguments(parser):
    parser.add_argument("--deepep-config", type=Path,
                        help="Legacy DeepEP normal config JSON inside the repository (SGLang --deepep-config)")
    parser.add_argument("--shared-experts-fusion", action="store_true",
                        help="Drop --disable-shared-experts-fusion")
    parser.add_argument("--two-batch-overlap", action="store_true",
                        help="Add --enable-two-batch-overlap (SGLang prefill TBO)")
    parser.add_argument("--set-env", action="append", default=[], metavar="KEY=VALUE",
                        help="Add or replace a container environment variable")
    parser.add_argument("--unset-env", action="append", default=[], metavar="KEY",
                        help="Remove a container environment variable")


def validate(args, parser, root):
    for item in args.set_env:
        key, sep, _ = item.partition("=")
        if not sep or not ENV_NAME.fullmatch(key):
            parser.error(f"--set-env needs KEY=VALUE: {item}")
    if any(not ENV_NAME.fullmatch(key) for key in args.unset_env):
        parser.error("--unset-env needs an environment variable name")
    keys = [item.partition("=")[0] for item in args.set_env]
    if len(set(keys)) != len(keys) or set(keys) & set(args.unset_env):
        parser.error("Each environment variable may be set or unset once")
    if args.deepep_config is not None:
        path = args.deepep_config.resolve()
        try:
            path.relative_to(Path(root).resolve())
        except ValueError:
            parser.error("--deepep-config must be inside the repository (mounted read-only)")
        if not path.is_file():
            parser.error(f"Missing DeepEP config: {path}")


def apply(command, args, *, root, image):
    """Return the overridden command and the treatment record."""
    command = list(command)
    record = {}
    index = command.index(image)
    environment = {command[i + 1].split("=", 1)[0]: i for i in range(index) if command[i] == "-e"}
    for key in args.unset_env:
        if key not in environment:
            raise ValueError(f"Cannot unset absent environment variable {key}")
    removed = {environment[key] for key in args.unset_env}
    for item in args.set_env:
        key = item.partition("=")[0]
        if key in environment:
            command[environment[key] + 1] = item
    command = [part for i, part in enumerate(command) if i not in removed and i - 1 not in removed]
    index = command.index(image)
    added = [item for item in args.set_env if item.partition("=")[0] not in environment]
    command[index:index] = [part for item in added for part in ("-e", item)]
    if args.set_env or args.unset_env:
        record["set_env"], record["unset_env"] = sorted(args.set_env), sorted(args.unset_env)
    if args.shared_experts_fusion:
        command.remove("--disable-shared-experts-fusion")
        record["shared_experts_fusion"] = True
    if args.two_batch_overlap:
        command.append("--enable-two-batch-overlap")
        record["two_batch_overlap"] = True
    if args.deepep_config is not None:
        path = args.deepep_config.resolve()
        relative = path.relative_to(Path(root).resolve())
        command += ["--deepep-config", "/workspace/" + str(relative)]
        record["deepep_config"] = {"path": str(relative),
                                   "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return command, record
