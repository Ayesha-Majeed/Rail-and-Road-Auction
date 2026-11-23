"""
Central path resolution for BookSync.

Every model / embeddings path should come from here so that a client can
change locations by editing the `.env` file next to BookSync.exe instead of
needing a new build.

Supported .env keys (all optional):
    MODELS_DIR            Folder holding the model files and embeddings.
    VAL_EMBEDDINGS_PATH   Full path to val_embeddings.pt
    TEMP_EMBEDDINGS_PATH  Full path to temp_embeddings.pt (new classes are saved here)
    PHASE5_WEIGHTS_PATH   Full path to phase5_best.pth

When a key is not set, files are searched for in this order:
    MODELS_DIR -> <exe folder>/models -> <exe folder>/weights -> <exe folder>
    -> <bundle>/models (frozen only) -> DesktopApp/models (source runs)
    -> <cwd>/models -> <cwd>/weights -> <cwd>
"""
import os
import sys

from dotenv import load_dotenv


def is_frozen():
    return getattr(sys, "frozen", False)


def exe_dir():
    """Folder containing BookSync.exe (frozen) or DesktopApp/ (source)."""
    if is_frozen():
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def bundle_dir():
    """PyInstaller's internal folder (frozen) or DesktopApp/ (source)."""
    if is_frozen() and hasattr(sys, "_MEIPASS"):
        return sys._MEIPASS
    return exe_dir()


def load_env():
    """Load the .env next to the EXE first, then the bundled one.

    load_dotenv never overrides variables that are already set, so the
    external file wins and calling this more than once is harmless.
    """
    for path in (os.path.join(exe_dir(), ".env"), os.path.join(bundle_dir(), ".env")):
        if os.path.exists(path):
            load_dotenv(path)


# Make sure .env values are available as soon as this module is imported,
# before other modules compute their paths.
load_env()


def _env_path(key):
    val = os.environ.get(key, "").strip().strip('"').strip("'")
    return os.path.normpath(os.path.expanduser(val)) if val else ""


def models_dir_override():
    return _env_path("MODELS_DIR")


def search_dirs():
    """Ordered, de-duplicated list of folders to look in for model files."""
    dirs = []
    override = models_dir_override()
    if override:
        dirs += [override, os.path.join(override, "weights")]
    base = exe_dir()
    dirs += [os.path.join(base, "models"), os.path.join(base, "weights"), base]
    if is_frozen():
        dirs += [os.path.join(bundle_dir(), "models"), bundle_dir()]
    cwd = os.getcwd()
    dirs += [os.path.join(cwd, "models"), os.path.join(cwd, "weights"), cwd]

    seen, ordered = set(), []
    for d in dirs:
        key = os.path.normcase(os.path.abspath(d))
        if key not in seen:
            seen.add(key)
            ordered.append(d)
    return ordered


def find_model_file(filename, env_key=None):
    """Return the first existing path for `filename`, or None."""
    if env_key:
        explicit = _env_path(env_key)
        if explicit:
            return explicit if os.path.exists(explicit) else None
    for d in search_dirs():
        p = os.path.join(d, filename)
        if os.path.exists(p):
            return p
    return None


def _in_bundle(path):
    """True if `path` is inside PyInstaller's internal folder."""
    if not (is_frozen() and hasattr(sys, "_MEIPASS")):
        return False
    b = os.path.normcase(os.path.abspath(bundle_dir()))
    return os.path.normcase(os.path.abspath(path)).startswith(b + os.sep)


def writable_models_dir():
    """Folder where new files (e.g. temp_embeddings.pt) should be written.

    Never the PyInstaller internal folder, so data survives an app update.
    """
    override = models_dir_override()
    if override:
        target = override
    else:
        val = find_model_file("val_embeddings.pt", "VAL_EMBEDDINGS_PATH")
        if val and not _in_bundle(val):
            target = os.path.dirname(val)
        else:
            target = os.path.join(exe_dir(), "models")
    os.makedirs(target, exist_ok=True)
    return target


def val_embeddings_path():
    """Existing val_embeddings.pt, or None."""
    return find_model_file("val_embeddings.pt", "VAL_EMBEDDINGS_PATH")


def temp_embeddings_path():
    """Path for temp_embeddings.pt (may not exist yet)."""
    explicit = _env_path("TEMP_EMBEDDINGS_PATH")
    if explicit:
        return explicit
    found = find_model_file("temp_embeddings.pt")
    if found and not _in_bundle(found):
        return found
    return os.path.join(writable_models_dir(), "temp_embeddings.pt")


def phase5_weights_path():
    """Existing phase5_best.pth, or None."""
    return find_model_file("phase5_best.pth", "PHASE5_WEIGHTS_PATH")


def describe_search(filename):
    """Human-readable list of searched locations, for error messages."""
    return "\n".join(os.path.join(d, filename) for d in search_dirs())
