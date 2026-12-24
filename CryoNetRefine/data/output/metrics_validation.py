import os, sys
import logging
import argparse
# from pyrosetta import logging_support
import time
import subprocess
import math
# import argparse
from pathlib import Path
import re
import json
import shlex
try:
    # Package import (e.g. imported as CryoNetRefine.data.output.metrics_validation)
    from .vcx2json import vcx2json
except ImportError:
    # Script import fallback (e.g. python metrics_validation.py ...)
    from vcx2json import vcx2json

from CryoNetRefine.data.parse.validate import sanitize_models
DEFAULT_PHENIX_ENV = "/opt/phenix-1.21.1-5286/phenix_env.sh"
DEFAULT_CHIMERAX_CMD = "/usr/bin/chimerax"
PHENIX_RNA_VALIDATE_START_MARKER = "CRYONET_PHENIX_RNA_VALIDATE_START"
PHENIX_RNA_VALIDATE_DONE_MARKER = "CRYONET_PHENIX_RNA_VALIDATE_DONE"
# Read from environment first to avoid hard-coded tool paths in callers.
phenix_env = os.environ.get("PHENIX_ENV", DEFAULT_PHENIX_ENV)
chimerax_cmd = os.environ.get("CHIMERAX_CMD", DEFAULT_CHIMERAX_CMD)


def _effective_phenix_env() -> str:
    """Resolve Phenix env path at call time (env var has highest priority)."""
    return os.environ.get("PHENIX_ENV", phenix_env)


def _effective_chimerax_cmd() -> str:
    """Resolve ChimeraX command at call time (env var has highest priority)."""
    return os.environ.get("CHIMERAX_CMD", chimerax_cmd)


def _run_bash_with_env(cmd: str, *, cwd: str | Path | None = None, log_path: str | Path | None = None) -> int:
    """
    Run a command under bash, sourcing Phenix env first.
    - cmd: command string WITHOUT redirections
    - cwd: working directory
    - log_path: if provided, append stdout+stderr to this file (binary-safe)
    """
    # Use bash because `/bin/sh` may not support `source`.
    env_src = f"source {shlex.quote(_effective_phenix_env())}"
    full = f"{env_src} && {cmd}"
    stdout_target = None
    try:
        if log_path is not None:
            log_path = str(log_path)
            os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
            stdout_target = open(log_path, "ab")
            p = subprocess.run(
                ["bash", "-lc", full],
                cwd=str(cwd) if cwd is not None else None,
                stdout=stdout_target,
                stderr=subprocess.STDOUT,
            )
        else:
            p = subprocess.run(
                ["bash", "-lc", full],
                cwd=str(cwd) if cwd is not None else None,
            )
        return int(p.returncode)
    finally:
        try:
            if stdout_target is not None:
                stdout_target.close()
        except Exception:
            pass

def parse_args():
    parse = argparse.ArgumentParser(description='Refinement Pipeline Options')   
    parse.add_argument('pdb_file', type=str, help='pdb file for refinement')  
    parse.add_argument('map_file', type=str, help='map file for refinement')  
    parse.add_argument("-r","--resolution",type=float,help="resolution of map file (optional)",required=False,default=None)
    parse.add_argument(
        "--phenix_env",
        type=str,
        help="Phenix env script path (overrides PHENIX_ENV env var)",
        default=None,
    )
    parse.add_argument(
        "--chimerax_cmd",
        type=str,
        help="ChimeraX executable path/name (overrides CHIMERAX_CMD env var)",
        default=None,
    )
    args = parse.parse_args()
    return args
BFACTOR_DEFAULT = "1.00 "  # default b-factor

# Geometry goal
def rama_outliers_goal(rama_out: float, max=1.0, min=0.0):
    return float(rama_out) >= min and rama_out <= max


def rama_favored_goal(rama_fav: float, max=100.0, min=95.0):
    return float(rama_fav) >= min and rama_fav <= max


def rotamer_outliers_goal(rot_out: float, max=1.0, min=0.0):
    return float(rot_out) >= min and rot_out <= max


def rotamer_favored_goal(rot_fav: float, max=100.0, min=95.0):
    return float(rot_fav) >= min and rot_fav <= max


def cbeta_deviations_goal(cbeta_dev: float, max=1.0, min=0.0):
    return float(cbeta_dev) >= min and cbeta_dev <= max


def Bond_goal(rms_bond: float, max=0.02, min=0.0):
    return float(rms_bond) <= max and rms_bond >= min


def Angle_goal(rms_angle: float, max=2.0, min=0.0):
    return float(rms_angle) >= min and rms_angle <= max


def Clash_goal(clashscore: float, max: float = 10.0, min: float = 0.0):
    v = float(clashscore)
    return v <= max and v >= min


def rama_z_goal(rama_z: float, max=2.0, min=-2.0):
    return float(rama_z) >= min and rama_z <= max


# ============================================================
# QScore + CSscore helpers (merged; previously in val_metrics.py)
# ============================================================

def parse_vcx_line(line: str):
    """
    Parse a single-line vcx record like:
      3j2p CC_mask: 0.57 ... QScore: 0.35 CSscore: 0.62
    Returns dict of metrics (excludes leading id token).
    """
    parts = line.strip().split()
    if len(parts) <= 1:
        return {}
    kv = parts[1:]
    metrics = {}
    for i in range(len(kv) // 2):
        k = kv[i * 2].rstrip(":")
        try:
            v = float(kv[i * 2 + 1])
        except ValueError:
            continue
        metrics[k] = v
    return metrics


def load_vcx_metrics(vcx_path: str | Path):
    p = Path(vcx_path)
    if (not p.exists()) or p.stat().st_size == 0:
        return {}
    try:
        line = p.read_text().splitlines()[0]
    except Exception:
        return {}
    return parse_vcx_line(line)


def vcx_has_fields(vcx_path: str | Path, required: tuple[str, ...]) -> bool:
    m = load_vcx_metrics(vcx_path)
    return all(k in m for k in required)


def compute_qscore_chimerax(
    pdb_path: str | Path,
    map_path: str | Path,
    resolution: float,
    sigma: float = 0.4,
    chimerax_cmd: str | None = None,
    timeout_sec: float | None = None,
) -> float:
    """
    Run ChimeraX qscore (headless) and return overall mean Q-Score.
    Uses module-level chimerax_cmd/chimerax_env if not passed.
    If chimerax_env is set, runs `source chimerax_env && chimerax_cmd ...` before calling ChimeraX.
    By default, wait as long as the ChimeraX process is still running. Callers
    may pass an explicit timeout for diagnostics or controlled batch runs.
    Returns NaN if ChimeraX/qscore fails or output can't be parsed.
    """
    if chimerax_cmd is None:
        chimerax_cmd = _effective_chimerax_cmd()
    pdb_path = str(pdb_path)
    map_path = str(map_path)
    try:
        cmd = (
            f"open {pdb_path}; open {map_path}; "
            f"qscore #1 tovolume #2 usegui false mapresolution {float(resolution)} "
            f"referencegaussiansigma {float(sigma)}; exit;"
        )
        cp = subprocess.run(
                [chimerax_cmd, "--nogui", "--cmd", cmd],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
        if cp.returncode != 0:
            return float("nan")
        out = cp.stdout or ""
        m = re.search(
            r"Overall mean Q-Score:\s*([0-9]*\.?[0-9]+)",
            out,
            flags=re.IGNORECASE,
        )
        if not m:
            return float("nan")
        return float(m.group(1))
    except Exception:
        return float("nan")


def _is_finite_number(x) -> bool:
    try:
        xf = float(x)
    except Exception:
        return False
    return math.isfinite(xf)


def CC_goal(cc_value: float, low_95: float, high_95: float) -> bool:
    cc_val = float(cc_value)
    return cc_val >= float(low_95) and cc_val <= float(high_95)

# CC_BOUNDS = {
#     "CC_mask": {"low_95": 0.4131, "high_95": 0.8347},
#     "CC_volume": {"low_95": 0.4642, "high_95": 0.8156},
#     "CC_peaks": {"low_95": 0.1032, "high_95": 0.7493},
#     "CC_box": {"low_95": 0.3950, "high_95": 0.7951},
#     "CC_mc": {"low_95": 0.4711, "high_95": 0.8372},
#     "CC_sc": {"low_95": 0.4800, "high_95": 0.8168},
# }

CC_BOUNDS = {
    "CC_mask": {"low_95": 0.4131, "high_95": 1},
    "CC_volume": {"low_95": 0.4642, "high_95": 1},
    "CC_peaks": {"low_95": 0.1032, "high_95": 1},
    "CC_box": {"low_95": 0.3950, "high_95": 1},
    "CC_mc": {"low_95": 0.4711, "high_95": 1},
    "CC_sc": {"low_95": 0.4800, "high_95": 1},
}


def _cc_goal(metric: str, v: float) -> bool:
    b = CC_BOUNDS[metric]
    return CC_goal(v, b["low_95"], b["high_95"])


def Q_score_goal(q_score: float, resolution: float) -> bool:
    """
    Align with cal_CS_score.py:
      Q_mean = -0.0016*d^3 + 0.0434*d^2 - 0.3956*d + 1.3366
      Q_low_95 = Q_mean - 0.126
      pass if q_score >= Q_low_95
    """
    d = float(resolution)
    q = float(q_score)
    q_mean = (-0.0016 * d**3 + 0.0434 * d**2 - 0.3956 * d + 1.3366)
    q_low_95 = q_mean - 0.126
    return q >= q_low_95

# These key names must match the field names in vcx exactly (case-sensitive)
CS_GOAL_FUNCS = {
    "rama_outliers": lambda v, res: rama_outliers_goal(v),
    "rama_favored": lambda v, res: rama_favored_goal(v),
    "rotamer_outliers": lambda v, res: rotamer_outliers_goal(v),
    "rotamer_favored": lambda v, res: rotamer_favored_goal(v),
    "cbeta_deviations": lambda v, res: cbeta_deviations_goal(v),
    "Bond": lambda v, res: Bond_goal(v),
    "Angle": lambda v, res: Angle_goal(v),
    "clashscore": lambda v, res: Clash_goal(v),
    "rama_z": lambda v, res: rama_z_goal(v),
    "QScore": lambda v, res: Q_score_goal(v, res),
    "CC_mask": lambda v, res: _cc_goal("CC_mask", v),
    "CC_volume": lambda v, res: _cc_goal("CC_volume", v),
    "CC_peaks": lambda v, res: _cc_goal("CC_peaks", v),
    "CC_box": lambda v, res: _cc_goal("CC_box", v),
    "CC_mc": lambda v, res: _cc_goal("CC_mc", v),
    "CC_sc": lambda v, res: _cc_goal("CC_sc", v),
}

def compute_csscore(metrics_dict: dict, resolution: float) -> float:
    """
    Compute CSscore in [0,1]:
      score = (#goals satisfied) / len(CS_GOAL_FUNCS)
    Missing/non-finite metrics contribute 0 (fail).
    """
    score = 0
    for k, func in CS_GOAL_FUNCS.items():
        if k not in metrics_dict:
            continue
        v = metrics_dict.get(k)
        if not _is_finite_number(v):
            continue
        try:
            if func(float(v), float(resolution)):
                score += 1
        except Exception:
            pass
    return score / float(len(CS_GOAL_FUNCS))


metrics = [
    "rama_outliers",
    "rama_favored",
    "rotamer_outliers",
    "rotamer_favored",
    "cbeta_deviations",
    "Bond",
    "Angle",
    "rama_z",
]
cc_metrics = ["CC_mask", "CC_box", "CC_mc", "CC_sc"]
goal_funcs = [m + "_goal" for m in metrics]
RNA_VALIDATION_FIELDS = (
    "rna_backbone",
    "rna_backbone_outliers",
    "rna_backbone_total",
    "rna_backbone_outlier_ratio",
    "rna_pucker_outliers",
    "rna_pucker_total",
    "rna_pucker_outlier_ratio",
)

logger = logging.getLogger(__file__)
consoleHandler = logging.StreamHandler(sys.stdout)
formatter = logging.Formatter(
    "[%(asctime)s] [%(filename)s:%(lineno)d] %(levelname)s - %(message)s",
    datefmt="%m-%d %H:%M:%S",
)
consoleHandler.setFormatter(formatter)
logger.addHandler(consoleHandler)
# logger.setLevel(logging.ERROR)
logger.setLevel(logging.INFO)

def execCmd(cmd):
    r = os.popen(cmd)
    text = r.read()
    r.close()
    return text

def _safe_float(value_str: str) -> float | None:
    """
    Safely convert string to float. Returns None if value is "None", empty, or invalid.
    """
    if not value_str or value_str.strip().lower() in ("none", "") or value_str.strip().lower() in ("nan", ""):
        return None
    try:
        a = float(value_str.strip())
        if (isinstance(a, float) and math.isnan(a)):
            return None
        return a
    except (ValueError, AttributeError):
        return None

def _safe_int(value_str: str) -> int | None:
    """
    Safely convert string to int. Returns None if value is "None", empty, or invalid.
    """
    if not value_str or value_str.strip().lower() in ("none", ""):
        return None
    try:
        return int(value_str.strip())
    except (ValueError, AttributeError):
        return None


def _parse_molprobity_rna_metrics(output: list[str]) -> dict:
    """
    Parse RNA validation summaries from the dedicated phenix.rna_validate output.
    Metrics mirror the RCSB report: backbone suiteness, suite outliers, and
    sugar pucker outliers as count/total.
    """
    # The .vc log also contains phenix.molprobity output, which may include
    # similarly named RNA sections.  If our explicit rna_validate markers are
    # present, only parse the last complete marked section.
    start_idx = None
    done_idx = None
    for idx, line in enumerate(output):
        if PHENIX_RNA_VALIDATE_START_MARKER in line:
            start_idx = idx + 1
            done_idx = None
        elif PHENIX_RNA_VALIDATE_DONE_MARKER in line and start_idx is not None:
            done_idx = idx
    if start_idx is not None and done_idx is not None and start_idx < done_idx:
        output = output[start_idx:done_idx]

    rna_pucker_outliers = None
    rna_pucker_total = None
    rna_backbone = None
    rna_backbone_outliers = None
    rna_backbone_total = None
    in_pucker_section = False
    counted_pucker_rows = 0

    for line in output:
        stripped = line.strip()

        if "----------Sugar pucker----------" in line:
            in_pucker_section = True
            counted_pucker_rows = 0
            continue
        if in_pucker_section and "----------Backbone torsion suites----------" in line:
            in_pucker_section = False
            if rna_pucker_total is None and counted_pucker_rows > 0:
                rna_pucker_total = counted_pucker_rows
            continue

        if in_pucker_section:
            m = re.search(r"(\d+)\s*/\s*(\d+)\s+pucker outliers present", stripped)
            if m:
                rna_pucker_outliers = _safe_int(m.group(1))
                rna_pucker_total = _safe_int(m.group(2))
                continue
            if "All puckers have reasonable geometry" in stripped:
                rna_pucker_outliers = 0
                continue
            fields = stripped.split()
            if (
                len(fields) >= 7
                and _safe_float(fields[3]) is not None
                and fields[4].lower() in ("yes", "no")
                and fields[-1].lower() in ("yes", "no")
            ):
                counted_pucker_rows += 1

        m = re.search(
            r"Found\s+(\d+)\s+complete suites derived from\s+(\d+)\s+entries",
            stripped,
        )
        if m:
            rna_backbone_total = _safe_int(m.group(1))
            continue

        m = re.search(r"For all\s+\d+\s+suites:\s+average suiteness==\s*([0-9]*\.?[0-9]+)", stripped)
        if m:
            rna_backbone = _safe_float(m.group(1))
            continue

        m = re.search(r"(\d+)\s+suites are\s+outliers", stripped)
        if m:
            rna_backbone_outliers = _safe_int(m.group(1))

    if in_pucker_section and rna_pucker_total is None and counted_pucker_rows > 0:
        rna_pucker_total = counted_pucker_rows

    if rna_pucker_outliers == 0 and rna_pucker_total is None and counted_pucker_rows > 0:
        rna_pucker_total = counted_pucker_rows

    rna_pucker_outlier_ratio = None
    if rna_pucker_outliers is not None and rna_pucker_total:
        rna_pucker_outlier_ratio = round(
            float(rna_pucker_outliers) / float(rna_pucker_total), 2
        )

    rna_backbone_outlier_ratio = None
    if rna_backbone_outliers is not None and rna_backbone_total:
        rna_backbone_outlier_ratio = round(
            float(rna_backbone_outliers) / float(rna_backbone_total), 2
        )

    return {
        "rna_backbone": rna_backbone,
        "rna_backbone_outliers": rna_backbone_outliers,
        "rna_backbone_total": rna_backbone_total,
        "rna_backbone_outlier_ratio": rna_backbone_outlier_ratio,
        "rna_pucker_outliers": rna_pucker_outliers,
        "rna_pucker_total": rna_pucker_total,
        "rna_pucker_outlier_ratio": rna_pucker_outlier_ratio,
    }



def parse_vc(ccfile, per_chain_cc=False):

    chains, atoms, atoms_H, residues, residues_aa, residues_na, water, ligands = None, None, None, None, None, None, None, None
    CC_mask, CC_volume, CC_peaks, CC_box = None, None, None, None
    CC_mc, CC_sc = None, None
    clashscore = None
    rama_outliers, rama_allowed, rama_favored = None, None, None

    is_rama_outliers = False
    is_rotamer_outliers = False

    rotamer_outliers, rotamer_allowed, rotamer_favored = None, None, None
    cbeta_deviations = None
    chain_cc = {}
    chain_cc_region = False
    Bond, Angle, Chirality, Planarity, Dihedral = None, None, None, None, None
    rama_z,rama_z_helix, rama_z_sheet, rama_z_loop = None, None, None, None
    molprobity_score = None
    emringer_score = None
    cablam_outliers = None
    with open(ccfile, "r") as f:
        output = f.readlines()
        # output = output.split('\n')
        CIS_PROLINE = 0
        CIS_GENERAL = 0
        TWISTED_PROLINE = 0
        TWISTED_GENERAL = 0
        for idx in range(len(output)):
            # Model properties
            if output[idx].startswith("     all atoms      :"):
                atoms = _safe_int(output[idx].split(":")[1].strip())
            elif output[idx].startswith("     H or D atoms   :"):
                atoms_H = _safe_int(output[idx].split(":")[1].strip())
            elif output[idx].startswith("     chains         :"):
                chains = _safe_int(output[idx].split(":")[1].strip())
            elif output[idx].startswith("     a.a. residues  :"):
                residues_aa = _safe_int(output[idx].split(":")[1].strip())
            elif output[idx].startswith("     nucleotides    :"):
                residues_na = _safe_int(output[idx].split(":")[1].strip())
            elif output[idx].startswith("     water          :"):
                water = _safe_int(output[idx].split(":")[1].strip())
            elif output[idx].startswith("     other (ligands):"):
                ligands = _safe_int(output[idx].split(":")[1].strip())
            # Geometrics
            elif output[idx].startswith("    All-atom Clashscore"):
                clashscore = _safe_float(output[idx].split(":")[1].strip())
            elif output[idx].startswith("    Ramachandran Plot:"):
                is_rama_outliers = True
                is_rotamer_outliers = False
            elif output[idx].startswith("    Rotamer:"):
                is_rama_outliers = False
                is_rotamer_outliers = True
            # elif output[idx].startswith('  ROTAMER OUTLIERS :'):
            # rotamer_outliers = float(output[idx].split(':')[1].strip())
            # rotamer_outliers = float(output[idx].split(':')[1].strip().split()[0].strip())

            # rotamer_allowed = round(random.uniform(0, 10),2)
            # rotamer_favored = 100 - rotamer_allowed

            elif is_rama_outliers and output[idx].startswith("      Outliers :"):
                rama_outliers = _safe_float(
                    output[idx].split(":")[1].strip().split()[0].strip()
                )
            elif is_rama_outliers and output[idx].startswith("      Allowed  :"):
                rama_allowed = _safe_float(
                    output[idx].split(":")[1].strip().split()[0].strip()
                )
            elif is_rama_outliers and output[idx].startswith("      Favored  :"):
                rama_favored = _safe_float(
                    output[idx].split(":")[1].strip().split()[0].strip()
                )

            elif is_rotamer_outliers and output[idx].startswith("      Outliers :"):
                rotamer_outliers = _safe_float(
                    output[idx].split(":")[1].strip().split()[0].strip()
                )
            elif is_rotamer_outliers and output[idx].startswith("      Allowed  :"):
                rotamer_allowed = _safe_float(
                    output[idx].split(":")[1].strip().split()[0].strip()
                )
            elif is_rotamer_outliers and output[idx].startswith("      Favored  :"):
                rotamer_favored = _safe_float(
                    output[idx].split(":")[1].strip().split()[0].strip()
                )

            elif output[idx].startswith("    Bond      :"):
                Bond = _safe_float(output[idx].split(":")[1].strip().split()[0].strip())
            elif output[idx].startswith("    Angle     :"):
                Angle = _safe_float(output[idx].split(":")[1].strip().split()[0].strip())
            elif output[idx].startswith("    Chirality :"):
                Chirality = _safe_float(output[idx].split(":")[1].strip().split()[0].strip())
            elif output[idx].startswith("    Planarity :"):
                Planarity = _safe_float(output[idx].split(":")[1].strip().split()[0].strip())
            elif output[idx].startswith("    Dihedral  :"):
                Dihedral = _safe_float(output[idx].split(":")[1].strip().split()[0].strip())
            elif output[idx].startswith("    whole:"):
                rama_z = _safe_float(output[idx].split(":")[1].strip().split()[0].strip())
            elif output[idx].startswith("    helix:"):
                rama_z_helix = _safe_float(output[idx].split(":")[1].strip().split()[0].strip())
            elif output[idx].startswith("    sheet:"):
                rama_z_sheet = _safe_float(output[idx].split(":")[1].strip().split()[0].strip())
            elif output[idx].startswith("    loop :"):
                rama_z_loop = _safe_float(output[idx].split(":")[1].strip().split()[0].strip())

            elif output[idx].startswith("    Cbeta Deviations :"):
                cbeta_deviations = _safe_float(
                    output[idx].split(":")[1].strip().split()[0].strip()
                )
            elif output[idx].startswith("      Cis-proline     :"):
                val = _safe_float(
                    output[idx].split(":")[1].strip().split()[0].strip()
                )
                CIS_PROLINE = val if val is not None else 0
            elif output[idx].startswith("      Cis-general     :"):
                val = _safe_float(
                    output[idx].split(":")[1].strip().split()[0].strip()
                )
                CIS_GENERAL = val if val is not None else 0
            elif output[idx].startswith("      Twisted Proline :"):
                val = _safe_float(
                    output[idx].split(":")[1].strip().split()[0].strip()
                )
                TWISTED_PROLINE = val if val is not None else 0
            elif output[idx].startswith("      Twisted General :"):
                val = _safe_float(
                    output[idx].split(":")[1].strip().split()[0].strip()
                )
                TWISTED_GENERAL = val if val is not None else 0
            elif output[idx].startswith("Map-model CC (overall)"):
                CC_mask, CC_volume, CC_peaks, CC_box = [
                    _safe_float(line.split(":")[1].strip())
                    for line in output[idx + 2 : idx + 6]
                ]
            elif output[idx].startswith("Main chain:"):
                CC_mc = _safe_float(output[idx + 2].strip().split()[0])
                chain_cc_region = False
            elif per_chain_cc and chain_cc_region:
                fields = output[idx].strip().split()
                # import pdb;pdb.set_trace()
                print(output[idx].strip())
                chain_cc[fields[0]] = fields[1]
            elif per_chain_cc and output[idx].startswith("chain ID  CC"):
                chain_cc_region = True
            elif output[idx].startswith("Side chain:"):
                CC_sc = _safe_float(output[idx + 2].strip().split()[0])
            elif "MolProbity score" in output[idx] and "=" in output[idx]:
                parts = output[idx].split("=")
                if len(parts) >= 2:
                    molprobity_score = _safe_float(parts[1].strip())
            elif "EMRinger Score:" in output[idx]:
                emringer_score = _safe_float(
                    output[idx].split("EMRinger Score:")[1].strip().split()[0]
                )
            elif (
                output[idx].startswith("SUMMARY:")
                and "have outlier conformations." in output[idx]
            ):
                m = re.search(r"\(([0-9]*\.?[0-9]+)%\)", output[idx])
                if m:
                    cablam_outliers = _safe_float(m.group(1))
    # import pdb;pdb.set_trace()
    if residues_aa is not None and residues_na is not None:
        residues = residues_aa + residues_na
    
    # Handle None and NaN for emringer_score
    import math
    if emringer_score is None :
        emringer_score = -100
    rna_metrics = _parse_molprobity_rna_metrics(output)
           
    return {
        "chains": chains,
        "atoms": atoms,
        "atoms_H": atoms_H,
        "residues": residues,
        "residues_aa": residues_aa,
        "residues_na": residues_na,
        "water": water,
        "ligands": ligands,
        "CC_mask": CC_mask,
        "CC_volume": CC_volume,
        "CC_peaks": CC_peaks,
        "CC_box": CC_box,
        "CC_mc": CC_mc,
        "CC_sc": CC_sc,
        "CC_per_chain": chain_cc,
        "clashscore": clashscore,
        "rama_outliers": rama_outliers,
        "rama_allowed": rama_allowed,
        "rama_favored": rama_favored,
        "rotamer_outliers": rotamer_outliers,
        "rotamer_allowed": rotamer_allowed,
        "rotamer_favored": rotamer_favored,
        "cbeta_deviations": cbeta_deviations,
        "cis_proline": CIS_PROLINE,
        "cis_general": CIS_GENERAL,
        "twisted_proline": TWISTED_PROLINE,
        "twisted_general": TWISTED_GENERAL,
        "Bond": Bond,
        "Angle": Angle,
        "Chirality": Chirality,
        "Planarity": Planarity,
        "Dihedral": Dihedral,
        "rama_z": rama_z,
        "rama_z_helix":rama_z_helix, 
        "rama_z_sheet":rama_z_sheet, 
        "rama_z_loop":rama_z_loop,
        "molprobity_score": molprobity_score,  # Include in the returned dictionary.
        "emringer_score": emringer_score,
        "cablam_outliers": cablam_outliers,
        **rna_metrics,
    }


def load_vc(vc_path):
    line = open(vc_path, "r").readlines()[0]
    kv = line.strip().split()[1:]
    vc_dict = {}
    for i in range(len(kv) // 2):
        vc_dict[kv[i * 2].strip(":")] = _safe_float(kv[i * 2 + 1])
    return vc_dict


def score_vc(vc: dict):
    clash10WT = 3
    clash20WT = 1
    ccWT = 5
    ccVal = 0.73

    weight_sum = 0
    # geometry metrics (no clashscore)
    for m, f in zip(metrics, goal_funcs):
        goal = globals()[f](vc[m])
        if goal:
            weight_sum += 1

    # clashscore
    if vc["clashscore"] < 10:
        weight_sum += clash10WT
    elif vc["clashscore"] < 20:
        weight_sum += clash20WT
    # cc
    cc_avg = sum([vc[cc] for cc in cc_metrics]) / 4.0
    if cc_avg > ccVal:
        weight_sum += ccWT

    return weight_sum


def select_vc(vc_path: list):
    assert len(vc_path) > 0
    json_res = dict()

    ret_vc = None
    max_wt = 0
    for p in vc_path:
        vc = load_vc(p)
        cur_wt = score_vc(vc)
        json_res[os.path.basename(p)] = cur_wt
        # print(vc_path[i])
        # print(cur_wt)
        if cur_wt > max_wt:
            ret_vc = p
            max_wt = cur_wt

    wkdir = os.path.dirname(ret_vc)
    emdb = os.path.basename(ret_vc).split("_")[0].split("-")[0]
    json_str = json.dumps(json_res, indent=4)
    res_path=vc_path[0].replace("rsr.vcx","refine.json")
    open(res_path, "w").write(json_str)

    return ret_vc


def save_vc(inputfile, suffix=None):
    inf = Path(inputfile)

    if suffix is None:
        basename = os.path.basename(inputfile)
        emdb = basename.split(".")[0].split("_")[0].split("-")[0]
        suffix = basename.replace(emdb, "")

    per_chain_cc = False
    cc_dict = parse_vc(inputfile, per_chain_cc)
    pdbname = inf.name.replace(suffix, "").replace(".log", "")
    names = pdbname.split("_")
    if len(names) == 2:
        pdbname = names[0]
        mapname = names[1]
    else:
        mapname = "---"
    line = f"{pdbname}"
    for k in cc_dict.keys():
        if k != "CC_per_chain" and cc_dict[k] is not None:
            line += f" {k}: {cc_dict[k]}"
    # line = f"{pdbname} CC_mask: {cc_dict['CC_mask']} CC_volume: {cc_dict['CC_volume']} CC_peaks: {cc_dict['CC_peaks']} CC_box: {cc_dict['CC_box']} CC_mc: {cc_dict['CC_mc']} CC_sc: {cc_dict['CC_sc']}  "
    print(line)
    if inputfile.endswith(".vc"):
        outpath = inputfile.replace(".vc", ".vcx")
    else:
        outpath = f"{inputfile}.vcx"

    if not "None" in line:
        with open(outpath, "w") as f:
            f.write(line + "\n")


def _write_vcx_from_metrics(vcx_path: str, pdb_id: str, metrics_dict: dict):
    """
    Write single-line vcx. Skip None values.
    """
    line = f"{pdb_id}"
    for k, v in metrics_dict.items():
        if k == "CC_per_chain":
            continue
        if v is None:
            continue
        line += f" {k}: {v}"
    if "None" not in line:
        with open(vcx_path, "w") as f:
            f.write(line + "\n")


def _author_chain_metrics(model_path, metrics):
    """Count distinct author IDs, including nonprotein chains sharing no protein ID."""
    import gemmi

    try:
        path = Path(model_path)
        if path.suffix.lower() in {".cif", ".mmcif"}:
            block = gemmi.cif.read(str(path)).sole_block()
            ids = block.find_values("_atom_site.auth_asym_id")
            if not len(ids) or any(value in {".", "?"} for value in ids):
                raise ValueError("Missing author chain ID")
            structure = gemmi.make_structure_from_block(block)
        else:
            structure = gemmi.read_structure(str(path), merge_chain_parts=False)
        if len(structure) != 1:
            raise ValueError("Expected a single model")
        authors, proteins = set(), set()
        for chain in structure[0]:
            if not len(chain):
                continue
            if chain.name.strip() in {"", ".", "?"}:
                raise ValueError("Missing author chain ID")
            authors.add(chain.name)
            if any(gemmi.find_tabulated_residue(r.name).is_amino_acid() for r in chain):
                proteins.add(chain.name)
        if not authors:
            raise ValueError("Empty model")
    except (OSError, ValueError, RuntimeError) as exc:
        logger.warning("Cannot verify author chains for %s: %s", model_path, exc)
        return {}
    return dict(chains=len(authors), author_chain_ids=len(authors),
                protein_chains=len(proteins),
                phenix_chains=metrics.get("phenix_chains", metrics.get("chains")))


def _needs_vcx_update(vcx_path: str) -> bool:
    # Missing or contains "None" -> rebuild
    if is_none_vcx(vcx_path):
        return True
    # Ensure we have required fields (value may be NaN, but key must exist)
    return not vcx_has_fields(
        vcx_path,
        ("QScore", "CSscore", "emringer_score", "cablam_outliers") + RNA_VALIDATION_FIELDS,
    )


def is_none_vcx(path):
    if os.path.exists(path):

        with open(path, "r") as f:
            vcx = f.read()
            if len(vcx) > 0 and "None" in vcx:
                return True
            else:
                return False
    else:
        return True

def _ensure_valid_mmcif_unit_cell(structure, padding: float = 10.0):
    """
    Set a synthetic P1 box when mmCIF rewriting would otherwise emit a 1 A cell.
    Keep Cartesian coordinates unchanged so model/map alignment is preserved.
    """
    import gemmi

    coords = []
    atom_count = 0
    for model in structure:
        for chain in model:
            for residue in chain:
                for atom in residue:
                    coords.append((atom.pos.x, atom.pos.y, atom.pos.z))
                    atom_count += 1
    if atom_count == 0:
        return

    cell = structure.cell
    try:
        current_volume = float(cell.volume)
    except Exception:
        current_volume = 0.0
    if (
        cell.a > 1.0
        and cell.b > 1.0
        and cell.c > 1.0
        and current_volume >= atom_count * 5.0
    ):
        return

    xs, ys, zs = zip(*coords)
    a = max(max(xs) - min(xs) + 2.0 * padding, 10.0)
    b = max(max(ys) - min(ys) + 2.0 * padding, 10.0)
    c = max(max(zs) - min(zs) + 2.0 * padding, 10.0)
    structure.cell = gemmi.UnitCell(a, b, c, 90.0, 90.0, 90.0)
    structure.spacegroup_hm = "P 1"

def reset_bfactor(pdb_path: str, bfactor_value: str = "0.00"):
    """
    Reset B-factor values in a PDB/mmCIF file using gemmi.
    For mmCIF, also clear formal charges to avoid Phenix electron
    scattering-table errors such as O1-.
    """
    try:
        import gemmi
        import os
        import shutil
        
        # Read structure using gemmi
        structure = gemmi.read_structure(pdb_path)
        if len(structure) > 1:
            structure = sanitize_models(structure, Path(pdb_path))
        # Convert bfactor_value to float
        bfactor_float = float(bfactor_value)
        
        is_pdb = pdb_path.lower().endswith(".pdb")

        # Iterate through all models, chains, residues, and atoms
        for model in structure:
            for chain in model:
                for residue in chain:
                    for atom in residue:
                        atom.b_iso = bfactor_float
                        if not is_pdb:  # for mmCIF, clear formal charges to avoid Phenix electron scattering-table errors such as O1-.
                            atom.charge = 0
        
        # Write back to file
        if is_pdb:
            structure.write_pdb(pdb_path)
            # structure.write_minimal_pdb(pdb_path)
        else:
            tmp_path = pdb_path + ".tmp"
            bak_path = pdb_path + ".bak"

            # Let gemmi serialize the mmCIF directly. Rebuilding _atom_site
            # from CIF token values can corrupt quoted atom names such as O5'.
            # Clearing atom.charge makes _atom_site.pdbx_formal_charge write as '?'.
            _ensure_valid_mmcif_unit_cell(structure)
            doc = structure.make_mmcif_document()
            if not os.path.exists(bak_path):
                shutil.copy2(pdb_path, bak_path)
            doc.write_file(tmp_path)
            os.replace(tmp_path, pdb_path)
        
        logger.info(f"Reset bfactor to {bfactor_value} for {pdb_path}")
        return True
    except Exception as e:
        logger.error(f"Error resetting bfactor for {pdb_path}: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False
def pdb_to_cif(pdb_path, cif_path):
    cmd = (
            f"open {pdb_path};save {cif_path} #1;exit; "
        )
    cp = subprocess.run(
            [_effective_chimerax_cmd(), "--nogui", "--cmd", cmd],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    

def run_validation(map_path: str, pdb_path: str, r: float, metrics_key: str = "metrics"):
    # Be robust to Path-like inputs from callers
    map_path = str(map_path)
    pdb_path = str(pdb_path)
    wkdir = os.path.dirname(pdb_path)
    # emdb = os.path.basename(pdb_path).replace(in_suffix+".pdb", "")
    emdb = os.path.basename(pdb_path).split(".")[0].split("_")[0].split("-")[0]
    
    # # If pdb_path with suffix of .pdb, then perform pdb_to_cif
    # if pdb_path.endswith(".pdb"):
    #     cif_path = pdb_path.replace(".pdb", ".cif")
    #     if not os.path.exists(cif_path):
    #         logger.info(f"Converting {pdb_path} to CIF format: {cif_path}")
    #         pdb_to_cif(pdb_path, cif_path)
    #     # Use the CIF file for validation
    #     if os.path.exists(cif_path):
    #         pdb_path = cif_path
    #     else:
    #         logger.warning(f"Failed to convert {pdb_path} to CIF, using original file")

    log_path = str(Path(pdb_path).with_suffix(".vc"))
    vcx_path = str(Path(pdb_path).with_suffix(".vcx"))
    vc_incomplete = False
    if os.path.exists(log_path):
        try:
            with open(log_path, "r", errors="ignore") as f:
                vc_incomplete = "Clashscore" not in f.read()
        except Exception:
            vc_incomplete = True
    need_phenix_run = (not os.path.exists(log_path)) or vc_incomplete
    need_vcx_update = _needs_vcx_update(vcx_path)
    ret = 0
    if need_phenix_run:
        # Reset bfactor before validation (skip for CIF files to avoid format issues)
        # logger.info(f"Reset bfactor to {BFACTOR_DEFAULT.strip()} for {pdb_path}")
        if not pdb_path.lower().endswith((".cif", ".mmcif")):
            reset_bfactor(pdb_path, BFACTOR_DEFAULT.strip())

        cmd0 = f"rm -f {log_path}; "
        os.system(cmd0)

        cmd1 = f"phenix.map_model_cc {shlex.quote(pdb_path)} {shlex.quote(map_path)} resolution={r}"
        # cmd2=f"phenix.molprobity {pdb_path} >> {log_path}_geo"
        cmd2 = f"phenix.molprobity {shlex.quote(pdb_path)} coot=False probe_dots=False"
        logger.info(cmd1)
        logger.info(cmd2)

        t = time.perf_counter()
        ret = _run_bash_with_env(cmd1, cwd=wkdir, log_path=log_path)
        ret2 = _run_bash_with_env(cmd2, cwd=wkdir, log_path=log_path)
        # keep last non-zero if any
        if ret == 0 and ret2 != 0:
            ret = ret2
        validation_time = time.perf_counter() - t
        logger.info("Validation time for {:s}: {:.4f}s".format(emdb, validation_time))
        need_vcx_update = True

    # Ensure EMRinger is present in the same .vc log
    need_emringer = False
    if os.path.exists(log_path):
        try:
            with open(log_path, "r", errors="ignore") as f:
                need_emringer = "EMRinger Score:" not in f.read()
        except Exception:
            need_emringer = True
    if need_emringer:
        logger.info(f"Computing EMRinger via phenix.emringer for {emdb}...")
        # Reset bfactor before emringer to be consistent
        # reset_bfactor(pdb_path, BFACTOR_DEFAULT.strip())
        cmd3 = f"phenix.emringer {shlex.quote(pdb_path)} {shlex.quote(map_path)}"
        logger.info(cmd3)
        t_em = time.perf_counter()
        ret_em = _run_bash_with_env(cmd3, cwd=wkdir, log_path=log_path)
        dt_em = time.perf_counter() - t_em
        if ret_em != 0:
            logger.warning(f"phenix.emringer failed for {emdb} (exit={ret_em}, time={dt_em:.2f}s)")
            ret = ret_em
        else:
            logger.info(f"EMRinger finished for {emdb} (time={dt_em:.2f}s)")
        need_vcx_update = True

    # Ensure CaBLAM summary is present in the same .vc log
    need_cablam = False
    if os.path.exists(log_path):
        try:
            with open(log_path, "r", errors="ignore") as f:
                txt = f.read()
                need_cablam = (
                    "CaBLAM found" not in txt
                    or "have outlier conformations." not in txt
                )
        except Exception:
            need_cablam = True
    if need_cablam:
        logger.info(f"Computing CaBLAM via phenix.cablam for {emdb}...")
        cmd4 = f"phenix.cablam {shlex.quote(pdb_path)}"
        logger.info(cmd4)
        t_cb = time.perf_counter()
        ret_cb = _run_bash_with_env(cmd4, cwd=wkdir, log_path=log_path)
        dt_cb = time.perf_counter() - t_cb
        if ret_cb != 0:
            logger.warning(f"phenix.cablam failed for {emdb} (exit={ret_cb}, time={dt_cb:.2f}s)")
            ret = ret_cb
        else:
            logger.info(f"CaBLAM finished for {emdb} (time={dt_cb:.2f}s)")
        need_vcx_update = True
    # Ensure the dedicated phenix.rna_validate section is present in the same .vc log.
    # Do not key off "Sugar pucker" / "Backbone torsion suites": phenix.molprobity
    # may emit those too, but we want the standalone RNA validation output.
    need_rna_validation = False
    if os.path.exists(log_path):
        with open(log_path, "r", errors="ignore") as f:
            txt = f.read()
            need_rna_validation = PHENIX_RNA_VALIDATE_DONE_MARKER not in txt
    if need_rna_validation:
        logger.info(f"Computing RNA validation via phenix.rna_validate for {emdb}...")
        rna_validate_cmd = (
            f"printf '\\n{PHENIX_RNA_VALIDATE_START_MARKER}\\n' && "
            f"phenix.rna_validate model={shlex.quote(pdb_path)} && "
            f"printf '\\n{PHENIX_RNA_VALIDATE_DONE_MARKER}\\n'"
        )
        logger.info(rna_validate_cmd)
        t_rna = time.perf_counter()
        ret_rna = _run_bash_with_env(rna_validate_cmd, cwd=wkdir, log_path=log_path)
        dt_rna = time.perf_counter() - t_rna
        if ret_rna != 0:
            logger.warning(f"phenix.rna_validate failed for {emdb} (exit={ret_rna}, time={dt_rna:.2f}s)")
            ret = ret_rna
        else:
            logger.info(f"phenix.rna_validate finished for {emdb} (time={dt_rna:.2f}s)")
        need_vcx_update = True
    
    # Always (re)build vcx when requested, in THIS function only.
    if need_vcx_update and os.path.exists(log_path):
        metrics_dict = parse_vc(log_path, per_chain_cc=False)
        # Ensure required field is present even if parsing failed
        if metrics_dict.get("emringer_score", None) is None:
            metrics_dict["emringer_score"] = float("nan")
        if metrics_dict.get("cablam_outliers", None) is None:
            metrics_dict["cablam_outliers"] = float("nan")
        for k in RNA_VALIDATION_FIELDS:
            if metrics_dict.get(k, None) is None:
                metrics_dict[k] = float("nan")
        try:
            ems = float(metrics_dict.get("emringer_score"))
            if math.isfinite(ems):
                logger.info(f"EMRinger score for {emdb}: {ems:.6f}")
            else:
                logger.warning(f"EMRinger score for {emdb}: NaN (phenix.emringer unavailable or parse failed)")
        except Exception:
            logger.warning(f"EMRinger score for {emdb}: NaN (phenix.emringer unavailable or parse failed)")
        # QScore via ChimeraX (may be NaN if unavailable)
        q_t0 = time.perf_counter()
        logger.info(f"Computing QScore via ChimeraX for {emdb} (resolution={r}, sigma=0.4)...")
        q = compute_qscore_chimerax(pdb_path=pdb_path, map_path=map_path, resolution=r)
        q_dt = time.perf_counter() - q_t0
        if math.isfinite(float(q)):
            logger.info(f"QScore for {emdb}: {q:.4f} (time={q_dt:.2f}s)")
        else:
            logger.warning(f"QScore for {emdb}: NaN (ChimeraX/qscore unavailable or parse failed; time={q_dt:.2f}s)")
        metrics_dict["QScore"] = q
        # CSscore uses same goal set as cal_CS_score.py (includes QScore goal)
        cs_t0 = time.perf_counter()
        cs = compute_csscore(metrics_dict, r)
        cs_dt = time.perf_counter() - cs_t0
        logger.info(f"CSscore for {emdb}: {cs:.4f} (time={cs_dt:.3f}s)")
        metrics_dict["CSscore"] = cs
        metrics_dict.update(_author_chain_metrics(pdb_path, metrics_dict))
        _write_vcx_from_metrics(vcx_path, pdb_id=emdb, metrics_dict=metrics_dict)
        ret = 0
    elif not need_vcx_update:
        # Upgrade legacy reports without rerunning Phenix or ChimeraX.
        cached = load_vcx_metrics(vcx_path)
        if "author_chain_ids" not in cached:
            counts = _author_chain_metrics(pdb_path, cached)
            if counts:
                record_id = Path(vcx_path).read_text().split()[0]
                _write_vcx_from_metrics(vcx_path, record_id, {**cached, **counts})

    vcx2json(vcx_path, key=metrics_key)
    if ret == 0 and os.path.exists(log_path):
        return True, log_path
    else:
        return False, log_path

def run_validation_or_not(pdb_path):
    log_path = pdb_path.replace(".pdb", ".vc").replace(".cif", ".vc")
    vcx_path = pdb_path.replace(".vc", ".vcx")
    if (
        os.path.exists(log_path)
        and os.path.getsize(log_path) > 0
        and os.path.exists(vcx_path)
    ):
        comple = False
        with open(log_path, "r") as f:
            lines = f.readlines()
            for l in lines:
                if "All-atom Clashscore" in l:
                    comple = True
        if comple:
            return True
        else:
            return False
    else:
        return False


if __name__ == "__main__":
    args = parse_args()
    if args.phenix_env:
        phenix_env = args.phenix_env
    if args.chimerax_cmd:
        chimerax_cmd = args.chimerax_cmd
    pdb_path = args.pdb_file
    # Extract pdb-id (first four characters)
    filename = os.path.basename(pdb_path)  # e.g., "6cvm_te3_a.cif"
    # Extract the first four characters as pdb-id
    pdb_id = filename[:4]  # e.g., "6cvm"
    map_path = args.map_file
    r = args.resolution
    run_validation(map_path, pdb_path, r)
