"""Shared helpers for the validation checks."""
import pathlib, sys, warnings
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 8, "legend.frameon": False})
COLORS = {"raw": "#9aa3ad", "original": "#7b5ea7", "greedy": "#b07cc6", "sign": "#d1495b", "adam": "#edae49",
          "lbfgs": "#00798c", "joint": "#30638e", "geb": "#3d9970", "gebc": "#2e86ab", "gebm": "#8fbc8f", "hybrid": "#e07a5f",
          "greedy_ens": "#6a4c93"}


def save(fig, docs, name):
    (docs / "figures").mkdir(exist_ok=True)
    fig.savefig(docs / "figures" / f"{name}.pdf")
    fig.savefig(docs / "figures" / f"{name}.png", dpi=200)
    plt.close(fig)


def fmt(x, d=1):
    return f"{x:.{d}f}"
