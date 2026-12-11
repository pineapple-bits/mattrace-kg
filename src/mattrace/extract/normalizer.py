from __future__ import annotations
import re
from typing import Optional

ELEMENTS = {
    "H","He","Li","Be","B","C","N","O","F","Ne","Na","Mg","Al","Si","P","S","Cl","Ar",
    "K","Ca","Sc","Ti","V","Cr","Mn","Fe","Co","Ni","Cu","Zn","Ga","Ge","As","Se","Br","Kr",
    "Rb","Sr","Y","Zr","Nb","Mo","Tc","Ru","Rh","Pd","Ag","Cd","In","Sn","Sb","Te","I","Xe",
    "Cs","Ba","La","Ce","Pr","Nd","Pm","Sm","Eu","Gd","Tb","Dy","Ho","Er","Tm","Yb","Lu",
    "Hf","Ta","W","Re","Os","Ir","Pt","Au","Hg","Tl","Pb","Bi","Po","At","Rn","Fr","Ra",
    "Ac","Th","Pa","U","Np","Pu",
}

ELEM_TOKEN_RE = re.compile(r"([A-Z][a-z]?)(\d*(?:\.\d+)?)")
PAREN_RE = re.compile(r"\([^)]*\)")

EPISTEMIC_WEIGHTS = {
    "Experimental": 1.00,
    "DFT": 0.85,
    "CALPHAD": 0.80,
    "ML": 0.65,
    "Unknown": 0.70,
}


def strip_formula_noise(raw: str) -> str:
    cleaned = PAREN_RE.sub("", raw or "")
    cleaned = cleaned.replace("−", "-").replace(" ", "").strip()
    return cleaned


def canonicalize_formula(raw: str) -> tuple[str, str, list[str]]:
    """Return (canonical_atomic_fraction_formula, sorted_system_key, sorted_elements)."""
    cleaned = strip_formula_noise(raw)
    if not cleaned:
        return raw.strip(), "UNKNOWN", []

    counts: dict[str, float] = {}
    try:
        from pymatgen.core import Composition  # type: ignore
        comp = Composition(cleaned)
        for el, amt in comp.fractional_composition.get_el_amt_dict().items():
            counts[str(el)] = float(amt)
    except Exception:
        pos = 0
        for m in ELEM_TOKEN_RE.finditer(cleaned):
            if m.start() != pos:
                counts = {}
                break
            sym, num = m.group(1), m.group(2)
            if sym not in ELEMENTS:
                counts = {}
                break
            counts[sym] = counts.get(sym, 0.0) + (float(num) if num else 1.0)
            pos = m.end()
        if pos != len(cleaned) or not counts:
            return cleaned, "UNKNOWN", []

    total = sum(counts.values()) or 1.0
    elems = sorted(counts.keys())
    parts = [f"{el}{round(counts[el] / total, 4):g}" for el in elems]
    return "".join(parts), "-".join(elems), elems


def normalize_property_and_unit(prop_raw: str, value: float, unit_raw: str) -> tuple[str, float, str]:
    p_low = re.sub(r"[^a-z0-9]+", " ", (prop_raw or "").lower()).strip()
    u_clean = (unit_raw or "").strip()
    u_low = u_clean.lower().replace("°", "").replace("◦", "").strip()

    if any(k in p_low for k in ("curie", "tc", "t c")):
        prop = "curie_temperature"
    elif any(k in p_low for k in ("saturation", "ms", "moment")):
        prop = "saturation_magnetization"
    elif p_low in {"a", "lattice", "lattice parameter"} or "lattice" in p_low:
        prop = "lattice_parameter"
    elif "resistiv" in p_low or "res" in p_low or "rho" in p_low:
        prop = "residual_resistivity"
    elif "hardness" in p_low or "hv" in p_low:
        prop = "vickers_hardness"
    elif "yield" in p_low:
        prop = "yield_strength"
    elif "modulus" in p_low:
        prop = "elastic_modulus"
    else:
        prop = re.sub(r"\s+", "_", p_low) or "unknown_property"

    val_si, unit_si = float(value), u_clean
    if prop == "curie_temperature":
        if u_low in {"c", "celsius", "deg c", "degc"}:
            val_si, unit_si = round(value + 273.15, 3), "K"
        elif u_low in {"k", "kelvin", ""}:
            unit_si = "K"
    elif prop == "lattice_parameter":
        if u_low == "nm":
            val_si, unit_si = round(value * 10.0, 5), "Å"
        elif u_low in {"a", "å", "angstrom", "angstroms"}:
            unit_si = "Å"
    elif u_low == "mpa":
        val_si, unit_si = round(value / 1000.0, 5), "GPa"

    return prop, val_si, unit_si


def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").lower()).strip()


def verify_grounding(verbatim_quote: str, value: float, chunk_text: str) -> tuple[bool, float]:
    """Ensure the reported numeric value and quote actually exist in the source chunk."""
    c_norm = _norm_ws(chunk_text)
    q_norm = _norm_ws(verbatim_quote)
    if not c_norm or not q_norm:
        return False, 0.0

    # 1. Numeric grounding check (handles integer/decimal formatting like 947 vs 947.0)
    num_tokens = {f"{value:g}", str(value)}
    if float(value).is_integer():
        num_tokens.add(str(int(value)))
    has_num = any(tok in c_norm for tok in num_tokens)
    if not has_num:
        return False, 0.0

    # 2. Quote grounding check (exact substring or high token overlap)
    if q_norm in c_norm:
        return True, 1.0

    q_words = [w for w in re.findall(r"[a-z0-9.]+", q_norm) if len(w) >= 2]
    if not q_words:
        return False, 0.0
    hits = sum(1 for w in q_words if w in c_norm)
    score = round(hits / len(q_words), 3)
    return (score >= 0.75), score
