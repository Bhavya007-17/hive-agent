"""extract_repo: walk one checkout of a car repo and run the structured extractors on the files they understand.

Dispatch (parsing only, nothing in the repo is imported, built or run):
    package.xml                         extract_package.extract_package_xml   (xml)
    setup.py                            extract_setup.extract_setup_py         (ast)
    CMakeLists.txt                      extract_cmake.extract_cmakelists       (regex)
    *.launch.py, launch/**/*.py         extract_launch.extract_launch_py       (ast; commented-out entries: regex)
    other *.py                          extract_pynode.extract_python_nodes    (ast; files without a Node give nothing)
    a folder holding a .ino             extract_ino.extract_sketch over its .ino/.cpp/.c/.h/.hpp files (regex)
    other C/C++ sources                 extract_cppnode.extract_cpp_nodes       (regex; only files including rclcpp/)
    *.sdf, *.world, *.urdf, *.xacro     extract_xmldesc.extract_robot_description (xml; <sdf> / <robot> roots)
    *.yaml / *.yml naming ros_topic_name or gz_topic_name
                                        extract_gzbridge.extract_bridge_yaml   (yaml; ros_gz_bridge configs)
A file an extractor cannot parse gives no facts and one gap line "<path>: not parsed (<reason>)". Facts come back
bound to (repo, commit) with keys unique within the repo (later duplicates get "@<line_start>").
`subdir` (a fleet repo's `path`) limits the walk to that subtree; paths stay relative to the checkout root.
"""
from pathlib import Path, PurePosixPath

from . import (
    extract_cmake, extract_cppnode, extract_gzbridge, extract_ino, extract_launch, extract_package, extract_pynode,
    extract_setup, extract_xmldesc,
)
from .errors import ExtractError
from .facts import bind, unique_keys
from .pyast import parse

__all__ = ["ExtractError", "extract_repo", "repo_files", "read_text"]

SKIP_DIRS = {".git", "build", "install", "log", "__pycache__", "node_modules"}
CPP_SUFFIXES = (".cpp", ".cc", ".cxx", ".c", ".hpp", ".hh", ".hxx", ".h")
DESCRIPTION_SUFFIXES = (".sdf", ".world", ".urdf", ".xacro")
YAML_SUFFIXES = (".yaml", ".yml")
TEXT_SUFFIXES = (".py", ".xml", ".txt", ".cmake", ".md", ".rst", ".json", ".cfg", ".ini", ".toml",
                 ".launch", ".sh", ".rules", ".rviz", ".srv", ".msg", ".action", ".ino") + YAML_SUFFIXES     + DESCRIPTION_SUFFIXES + CPP_SUFFIXES
TEXT_NAMES = ("CMakeLists.txt", "Makefile", "LICENSE", ".gitignore", "COLCON_IGNORE")


def subdir_path(root, subdir):
    """root / subdir for a repo-relative posix directory; ExtractError when it is malformed or not a directory."""
    parts = subdir.split("/") if isinstance(subdir, str) else None
    if not parts or any(p in ("", ".", "..") for p in parts) or "\\" in subdir:
        raise ExtractError(f"subdir must be a repo-relative posix path without empty, '.' or '..' parts, "
                           f"got {subdir!r}")
    path = Path(root).joinpath(*parts)
    if not path.is_dir() or path.is_symlink():
        raise ExtractError(f"subdir {subdir!r} is not a directory of the checkout")
    return path


def repo_files(root, subdir=None):
    """Repo-relative posix paths of the files under root (or only under root/subdir), sorted, without VCS / build
    directories."""
    root = Path(root)
    out = []
    for path in sorted((root if subdir is None else subdir_path(root, subdir)).rglob("*")):
        rel = path.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts[:-1]) or rel.parts[0] in SKIP_DIRS:
            continue
        if path.is_file() and not path.is_symlink():
            out.append(rel.as_posix())
    return out


def is_text_file(rel):
    name = PurePosixPath(rel).name
    return name in TEXT_NAMES or name.endswith(TEXT_SUFFIXES)


def read_text(root, rel):
    """The file's text, or None when it is not UTF-8 (binary)."""
    try:
        return (Path(root) / rel).read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return None


def _is_launch(rel):
    p = PurePosixPath(rel)
    return p.name.endswith(".launch.py") or ("launch" in p.parts[:-1] and p.suffix == ".py")


def _python_facts(text, rel):
    tree = parse(text, rel)
    if PurePosixPath(rel).name == "setup.py":
        return extract_setup.extract_setup_py(text, rel, tree)
    if _is_launch(rel):
        return extract_launch.extract_launch_py(text, rel, tree)
    return extract_pynode.extract_python_nodes(text, rel, tree)


def _file_facts(text, rel):
    name = PurePosixPath(rel).name
    if name == "package.xml":
        return extract_package.extract_package_xml(text, rel)
    if name == "CMakeLists.txt":
        return extract_cmake.extract_cmakelists(text, rel)
    if name.endswith(".py"):
        return _python_facts(text, rel)
    if name.endswith(CPP_SUFFIXES):
        return extract_cppnode.extract_cpp_nodes(text, rel)
    if name.endswith(DESCRIPTION_SUFFIXES):
        return extract_xmldesc.extract_robot_description(text, rel)
    if name.endswith(YAML_SUFFIXES):
        return extract_gzbridge.extract_bridge_yaml(text, rel)
    return []


def _sketch_folders(files):
    return sorted({PurePosixPath(rel).parent.as_posix() for rel in files if rel.endswith(".ino")})


def extract_repo(root, repo, commit, subdir=None):
    """(facts, gaps) of the checkout at `root` (only its `subdir` subtree when given), facts bound to repo / commit."""
    files = repo_files(root, subdir)
    sketches = _sketch_folders(files)
    in_sketch = {rel for rel in files if PurePosixPath(rel).parent.as_posix() in sketches
                 and rel.endswith(extract_ino.SKETCH_SUFFIXES)}
    facts, gaps = [], []
    for rel in files:
        if rel in in_sketch or not is_text_file(rel):
            continue
        text = read_text(root, rel)
        if text is None:
            gaps.append(f"{rel}: not parsed (not UTF-8 text)")
            continue
        try:
            facts += _file_facts(text, rel)
        except ExtractError as exc:
            gaps.append(f"{rel}: not parsed ({exc})")
    for folder in sketches:
        members = sorted(rel for rel in in_sketch if PurePosixPath(rel).parent.as_posix() == folder)
        texts = {rel: read_text(root, rel) for rel in members}
        bad = sorted(rel for rel, text in texts.items() if text is None)
        gaps += [f"{rel}: not parsed (not UTF-8 text)" for rel in bad]
        try:
            facts += extract_ino.extract_sketch({rel: t for rel, t in texts.items() if t is not None})
        except ExtractError as exc:
            gaps.append(f"{folder}: sketch not parsed ({exc})")
    return unique_keys(bind(facts, repo, commit)), gaps
