"""Process-level checks: importing and using commkit has no global side effects.

Each check runs in a fresh interpreter, because the test process itself has
already imported Matplotlib, CuPy and commkit.
"""

import subprocess
import sys
from pathlib import Path

import pytest


def _run(code: str) -> str:
    out = subprocess.run(
        [sys.executable, "-c", code], check=True, capture_output=True, text=True
    )
    return out.stdout.strip().splitlines()[-1]


def test_import_configures_nothing_global():
    """No log handlers and no warning filters of commkit's own.

    NumPy and SciPy install a few warning filters when imported; they are
    imported first so that only commkit's effect is measured.
    """
    result = _run(
        "import logging, warnings\n"
        "import numpy, scipy.signal, scipy.special, scipy.ndimage\n"
        "before = list(warnings.filters)\n"
        "import commkit\n"
        "print(logging.getLogger('commkit').handlers == [],"
        " logging.getLogger().handlers == [],"
        " warnings.filters == before)"
    )
    assert result == "True True True"


def test_import_does_not_load_matplotlib_or_cupy():
    """``import commkit`` loads neither heavy backends nor unused subpackages."""
    result = _run(
        "import sys, commkit\n"
        "loaded = [\n"
        "    m in sys.modules\n"
        "    for m in (\n"
        "        'numpy',\n"
        "        'scipy',\n"
        "        'matplotlib',\n"
        "        'cupy',\n"
        "        'numba',\n"
        "        'commkit.core',\n"
        "        'commkit.filtering',\n"
        "        'commkit.coding',\n"
        "    )\n"
        "]\n"
        "print(*loaded)"
    )
    assert result == "False False False False False False False False"


def test_plotting_defers_matplotlib_until_access():
    """``import commkit.plotting`` loads Matplotlib only when an attribute is used."""
    result = _run(
        "import sys, commkit.plotting\n"
        "before = 'matplotlib' in sys.modules\n"
        "commkit.plotting.plot_psd\n"
        "print(before, 'matplotlib' in sys.modules)"
    )
    assert result == "False True"


def test_subpackage_lms_defers_scipy_and_fiber():
    """``from commkit.equalization import lms`` loads neither SciPy, Numba nor fiber."""
    result = _run(
        "import sys\n"
        "from commkit.equalization import lms\n"
        "print('scipy' in sys.modules, 'numba' in sys.modules,"
        " 'commkit.equalization.fiber' in sys.modules)"
    )
    assert result == "False False False"


def test_load_npz_loads_only_needed_coding_module(tmp_path: Path):
    """``load_npz`` reconstructs stored FEC codes lazily without loading unrelated codecs."""
    from commkit import Constellation, generate, save_npz
    from commkit.coding import Concatenated, LDPCCode

    qpsk = Constellation.psk(4)
    ldpc_path = tmp_path / "ldpc.npz"
    concat_path = tmp_path / "concat.npz"
    save_npz(
        generate(
            qpsk,
            num_symbols=8100,
            symbol_rate=1.0,
            code=LDPCCode.dvbs2("1/2", frame="short"),
            rng=0,
        ),
        ldpc_path,
    )
    save_npz(
        generate(
            qpsk,
            num_symbols=8704,
            symbol_rate=1.0,
            code=Concatenated.ieee_802_3dj(),
            rng=1,
        ),
        concat_path,
    )
    result = _run(
        "import sys\n"
        "from commkit import load_npz\n"
        f"s1 = load_npz({str(ldpc_path)!r})\n"
        f"s2 = load_npz({str(concat_path)!r})\n"
        "print(\n"
        "    type(s1.reference.code).__name__,\n"
        "    type(s2.reference.code).__name__,\n"
        "    type(s2.reference.code.outer).__name__,\n"
        "    'commkit.coding.polar' in sys.modules,\n"
        "    'commkit.coding.turbo' in sys.modules,\n"
        ")"
    )
    assert result == "LDPCCode Concatenated _Repeat False False"


def test_import_does_not_load_coding():
    """``commkit.coding`` loads on first use (``generate`` imports it only for
    ``code=``)."""
    result = _run("import sys, commkit\nprint('commkit.coding' in sys.modules)")
    assert result == "False"


def test_import_leaves_matplotlib_defaults_unchanged():
    """Even with plotting loaded, the commkit theme is applied only on request."""
    result = _run(
        "import matplotlib as mpl\n"
        "before = dict(mpl.rcParams)\n"
        "import commkit.plotting\n"
        "print(dict(mpl.rcParams) == before)"
    )
    assert result == "True"


def test_numerical_modules_do_not_import_matplotlib():
    """Every module outside ``commkit.plotting``, found by walking the
    package, imports without loading matplotlib (the first offender is
    named)."""
    result = _run(
        # Module names come from the file tree: pkgutil.walk_packages imports
        # every package to list it, plotting included.
        "import importlib, pathlib, sys, commkit\n"
        "root = pathlib.Path(commkit.__file__).parent\n"
        "names = sorted('.'.join(('commkit',) + p.relative_to(root).with_suffix('')"
        ".parts).removesuffix('.__init__') for p in root.rglob('*.py')"
        " if 'plotting' not in p.relative_to(root).parts)\n"
        "for name in names:\n"
        "    importlib.import_module(name)\n"
        "    if 'matplotlib' in sys.modules:\n"
        "        print(name)\n"
        "        break\n"
        "else:\n"
        "    print(f'none of {len(names)}')\n"
    )
    assert result.startswith("none of "), f"{result} imports matplotlib"
    assert int(result.split()[-1]) > 50  # the walk found the package


def test_host_signal_never_touches_cupy():
    """Constructing and processing a NumPy Signal never imports CuPy."""
    result = _run(
        "import sys, numpy as np, commkit\n"
        "from commkit.impairments import apply_awgn\n"
        "sig = commkit.Signal(samples=np.ones(64, np.complex64),"
        " sampling_rate=2.0, symbol_rate=1.0)\n"
        "apply_awgn(sig, esn0_db=20, rng=1)\n"
        "print('cupy' in sys.modules)"
    )
    assert result == "False"


def test_subpackages_load_on_attribute_access():
    result = _run(
        "import sys, commkit\n"
        "loaded = 'commkit.plotting' in sys.modules\n"
        "commkit.plotting.plot_psd\n"
        "print(loaded, 'commkit.plotting' in sys.modules)"
    )
    assert result == "False True"


@pytest.mark.gpu_only
def test_gpu_dispatch_emits_no_cupy_jit_warning(backend_device):
    """CuPy's experimental-JIT FutureWarning (raised when cupyx.scipy.signal is
    imported) must not reach users on their first GPU call."""
    result = _run(
        "import warnings\n"
        "warnings.simplefilter('error', FutureWarning)\n"
        "import cupy as cp\n"
        "from commkit.backend import dispatch\n"
        "dispatch(cp.zeros(4))\n"
        "print('ok')"
    )
    assert result == "ok"


def test_top_level_namespace_holds_only_the_api():
    """Every public name of ``commkit`` is in ``__all__``, and ``dir(commkit)``
    does not reify lazy submodules."""
    import commkit

    public = {name for name in dir(commkit) if not name.startswith("_")}
    assert public == set(commkit.__all__) - {"__version__"}
    loaded = _run(
        "import sys, commkit\n"
        "_ = dir(commkit)\n"
        "print('commkit.plotting' in sys.modules, 'commkit.coding' in sys.modules)"
    )
    assert loaded == "False False"
