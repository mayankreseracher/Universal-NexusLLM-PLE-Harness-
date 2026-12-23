"""Pure-Python Scientific & Engineering Calculator Tools for PLE.

Zero external dependencies (Python 3.12 stdlib only) + safe AST expression
evaluation (no raw eval/exec). Designed to boost numerical accuracy while
reducing token usage and `exec` round-trips:

  1. sci_constants_lookup    — CODATA physical + civil/mech/elec constants
  2. sci_dimensional_check   — 7-SI-base [M,L,T,I,Theta,N,J] compound unit parser & converter
  3. sci_eval_expression     — Safe math eval, numeric derivative, Simpson integral, Brent root
  4. sci_solve_linear_system — Ax=b (partial-pivoted Gaussian), det, inverse, condition est.
  5. sci_solve_ode           — Adaptive RK45 / fixed RK4 ODE system solver dy/dt = f(t, y)
  6. sci_uncertainty_propagate — Partial-derivative + Monte Carlo CI & sig-fig rounding
"""

from __future__ import annotations

import ast
import math
import random
import re
import statistics
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    from ple_harness.mcp_tools import MCPToolRegistry
except ImportError:
    from mcp_tools import MCPToolRegistry  # type: ignore[no-redef]


# ---------------------------------------------------------------------------
# 1. CODATA 2022 & Engineering Constants Table
# ---------------------------------------------------------------------------

CONSTANTS_TABLE: Dict[str, Dict[str, Any]] = {
    "c": {"value": 299792458.0, "unit": "m/s", "uncertainty": 0.0, "desc": "Speed of light in vacuum (exact)"},
    "h": {"value": 6.62607015e-34, "unit": "J*s", "uncertainty": 0.0, "desc": "Planck constant (exact)"},
    "hbar": {"value": 1.0545718176461565e-34, "unit": "J*s", "uncertainty": 0.0, "desc": "Reduced Planck constant"},
    "e": {"value": 1.602176634e-19, "unit": "C", "uncertainty": 0.0, "desc": "Elementary charge (exact)"},
    "k_B": {"value": 1.380649e-23, "unit": "J/K", "uncertainty": 0.0, "desc": "Boltzmann constant (exact)"},
    "N_A": {"value": 6.02214076e23, "unit": "1/mol", "uncertainty": 0.0, "desc": "Avogadro constant (exact)"},
    "R": {"value": 8.31446261815324, "unit": "J/(mol*K)", "uncertainty": 0.0, "desc": "Molar gas constant (exact)"},
    "G": {"value": 6.67430e-11, "unit": "m^3/(kg*s^2)", "uncertainty": 1.5e-15, "desc": "Newtonian constant of gravitation"},
    "mu_0": {"value": 1.25663706127e-6, "unit": "N/A^2", "uncertainty": 2.0e-16, "desc": "Vacuum magnetic permeability"},
    "eps_0": {"value": 8.8541878188e-12, "unit": "F/m", "uncertainty": 1.4e-21, "desc": "Vacuum electric permittivity"},
    "sigma_sb": {"value": 5.670374419e-8, "unit": "W/(m^2*K^4)", "uncertainty": 0.0, "desc": "Stefan-Boltzmann constant (exact)"},
    "g_0": {"value": 9.80665, "unit": "m/s^2", "uncertainty": 0.0, "desc": "Standard gravity (exact)"},
    "atm": {"value": 101325.0, "unit": "Pa", "uncertainty": 0.0, "desc": "Standard atmosphere (exact)"},
    "m_e": {"value": 9.1093837139e-31, "unit": "kg", "uncertainty": 2.8e-40, "desc": "Electron mass"},
    "m_p": {"value": 1.67262192595e-27, "unit": "kg", "uncertainty": 5.2e-37, "desc": "Proton mass"},
    # Practical engineering defaults
    "water_density": {"value": 998.2, "unit": "kg/m^3", "uncertainty": 0.5, "desc": "Liquid water density at 20 C"},
    "water_cp": {"value": 4184.0, "unit": "J/(kg*K)", "uncertainty": 2.0, "desc": "Liquid water specific heat at 20 C"},
    "air_R": {"value": 287.058, "unit": "J/(kg*K)", "uncertainty": 0.05, "desc": "Specific gas constant for dry air"},
    "steel_E": {"value": 200.0e9, "unit": "Pa", "uncertainty": 5.0e9, "desc": "Structural steel Young's modulus (~200 GPa)"},
    "steel_density": {"value": 7850.0, "unit": "kg/m^3", "uncertainty": 20.0, "desc": "Structural steel density"},
    "concrete_unit_weight": {"value": 24.0, "unit": "kN/m^3", "uncertainty": 0.5, "desc": "Reinforced concrete unit weight"},
    "copper_rho": {"value": 1.68e-8, "unit": "ohm*m", "uncertainty": 0.02e-8, "desc": "Annealed copper electrical resistivity at 20 C"},
}


# ---------------------------------------------------------------------------
# 2. Safe AST Expression Evaluator
# ---------------------------------------------------------------------------

_SAFE_FUNCS: Dict[str, Any] = {
    "abs": abs,
    "min": min,
    "max": max,
    "round": round,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "atan2": math.atan2,
    "sinh": math.sinh,
    "cosh": math.cosh,
    "tanh": math.tanh,
    "exp": math.exp,
    "log": math.log,
    "ln": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "sqrt": math.sqrt,
    "cbrt": lambda x: math.copysign(abs(x) ** (1.0 / 3.0), x),
    "pow": pow,
    "hypot": math.hypot,
    "radians": math.radians,
    "degrees": math.degrees,
    "floor": math.floor,
    "ceil": math.ceil,
    "erf": math.erf,
}

_SAFE_CONSTS: Dict[str, float] = {
    "pi": math.pi,
    "tau": math.tau,
    "e_euler": math.e,
    **{k: float(v["value"]) for k, v in CONSTANTS_TABLE.items()},
}
_SAFE_CONSTS.setdefault("e_math", math.e)


def _eval_ast(node: ast.AST, env: Dict[str, float]) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body, env)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id in env:
            return float(env[node.id])
        if node.id in _SAFE_CONSTS:
            return _SAFE_CONSTS[node.id]
        raise ValueError(f"unknown symbol: {node.id!r}")
    if isinstance(node, ast.UnaryOp):
        v = _eval_ast(node.operand, env)
        if isinstance(node.op, ast.UAdd):
            return +v
        if isinstance(node.op, ast.USub):
            return -v
        raise ValueError(f"unsupported unary op: {type(node.op).__name__}")
    if isinstance(node, ast.BinOp):
        l = _eval_ast(node.left, env)
        r = _eval_ast(node.right, env)
        if isinstance(node.op, ast.Add):
            return l + r
        if isinstance(node.op, ast.Sub):
            return l - r
        if isinstance(node.op, ast.Mult):
            return l * r
        if isinstance(node.op, ast.Div):
            return l / r
        if isinstance(node.op, ast.FloorDiv):
            return l // r
        if isinstance(node.op, ast.Mod):
            return l % r
        if isinstance(node.op, ast.Pow):
            return l ** r
        raise ValueError(f"unsupported binary op: {type(node.op).__name__}")
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCS:
            fname = getattr(node.func, "id", type(node.func).__name__)
            raise ValueError(f"disallowed function: {fname!r}")
        if node.keywords:
            raise ValueError("keyword arguments are not supported in math expressions")
        args = [_eval_ast(a, env) for a in node.args]
        return float(_SAFE_FUNCS[node.func.id](*args))
    raise ValueError(f"unsupported expression syntax: {type(node).__name__}")


def safe_compile_expr(expr: str) -> Callable[[Dict[str, float]], float]:
    """Compile a safe mathematical expression into a fast callable."""
    cleaned = (expr or "").strip().replace("^", "**")
    if not cleaned or len(cleaned) > 2000:
        raise ValueError("expression must be 1..2000 characters")
    tree = ast.parse(cleaned, mode="eval")
    return lambda env: _eval_ast(tree, env)


def _round_sig(value: float, sig_figs: int) -> float:
    if value == 0.0 or not math.isfinite(value):
        return value
    k = max(1, min(int(sig_figs), 15))
    return float(f"{value:.{k}g}")


# ---------------------------------------------------------------------------
# 3. 7-Base-SI Dimensional Analysis & Compound Unit Engine
#    Vector: (M, L, T, I, Theta, N, J)
# ---------------------------------------------------------------------------

DimVec = Tuple[int, int, int, int, int, int, int]

_ZERO_DIM: DimVec = (0, 0, 0, 0, 0, 0, 0)

# Base & derived units -> (scale_to_SI, DimVec)
_BASE_UNITS: Dict[str, Tuple[float, DimVec]] = {
    "1": (1.0, _ZERO_DIM),
    "rad": (1.0, _ZERO_DIM),
    "deg": (math.pi / 180.0, _ZERO_DIM),
    "percent": (0.01, _ZERO_DIM),
    # Length (L)
    "m": (1.0, (0, 1, 0, 0, 0, 0, 0)),
    "in": (0.0254, (0, 1, 0, 0, 0, 0, 0)),
    "ft": (0.3048, (0, 1, 0, 0, 0, 0, 0)),
    "yd": (0.9144, (0, 1, 0, 0, 0, 0, 0)),
    "mi": (1609.344, (0, 1, 0, 0, 0, 0, 0)),
    "angstrom": (1e-10, (0, 1, 0, 0, 0, 0, 0)),
    "L": (1e-3, (0, 3, 0, 0, 0, 0, 0)),
    "l": (1e-3, (0, 3, 0, 0, 0, 0, 0)),
    "gal": (0.003785411784, (0, 3, 0, 0, 0, 0, 0)),
    # Mass (M)
    "g": (1e-3, (1, 0, 0, 0, 0, 0, 0)),
    "kg": (1.0, (1, 0, 0, 0, 0, 0, 0)),
    "t": (1e3, (1, 0, 0, 0, 0, 0, 0)),
    "tonne": (1e3, (1, 0, 0, 0, 0, 0, 0)),
    "lb": (0.45359237, (1, 0, 0, 0, 0, 0, 0)),
    "lbm": (0.45359237, (1, 0, 0, 0, 0, 0, 0)),
    "slug": (14.593902937, (1, 0, 0, 0, 0, 0, 0)),
    # Time (T)
    "s": (1.0, (0, 0, 1, 0, 0, 0, 0)),
    "min": (60.0, (0, 0, 1, 0, 0, 0, 0)),
    "h": (3600.0, (0, 0, 1, 0, 0, 0, 0)),
    "hr": (3600.0, (0, 0, 1, 0, 0, 0, 0)),
    "day": (86400.0, (0, 0, 1, 0, 0, 0, 0)),
    # Electric current (I), Temp (Theta), Amount (N), Luminous (J)
    "A": (1.0, (0, 0, 0, 1, 0, 0, 0)),
    "K": (1.0, (0, 0, 0, 0, 1, 0, 0)),
    "mol": (1.0, (0, 0, 0, 0, 0, 1, 0)),
    "cd": (1.0, (0, 0, 0, 0, 0, 0, 1)),
    # Derived mechanics & thermo & EM
    "Hz": (1.0, (0, 0, -1, 0, 0, 0, 0)),
    "N": (1.0, (1, 1, -2, 0, 0, 0, 0)),
    "lbf": (4.4482216152605, (1, 1, -2, 0, 0, 0, 0)),
    "kip": (4448.2216152605, (1, 1, -2, 0, 0, 0, 0)),
    "Pa": (1.0, (1, -1, -2, 0, 0, 0, 0)),
    "bar": (1e5, (1, -1, -2, 0, 0, 0, 0)),
    "atm": (101325.0, (1, -1, -2, 0, 0, 0, 0)),
    "psi": (6894.757293168361, (1, -1, -2, 0, 0, 0, 0)),
    "ksi": (6894757.293168361, (1, -1, -2, 0, 0, 0, 0)),
    "J": (1.0, (1, 2, -2, 0, 0, 0, 0)),
    "eV": (1.602176634e-19, (1, 2, -2, 0, 0, 0, 0)),
    "cal": (4.184, (1, 2, -2, 0, 0, 0, 0)),
    "BTU": (1055.05585262, (1, 2, -2, 0, 0, 0, 0)),
    "W": (1.0, (1, 2, -3, 0, 0, 0, 0)),
    "hp": (745.6998715822702, (1, 2, -3, 0, 0, 0, 0)),
    "C": (1.0, (0, 0, 1, 1, 0, 0, 0)),
    "V": (1.0, (1, 2, -3, -1, 0, 0, 0)),
    "ohm": (1.0, (1, 2, -3, -2, 0, 0, 0)),
    "F": (1.0, (-1, -2, 4, 2, 0, 0, 0)),
    "H": (1.0, (1, 2, -2, -2, 0, 0, 0)),
    "T": (1.0, (1, 0, -2, -1, 0, 0, 0)),
    "Wb": (1.0, (1, 2, -2, -1, 0, 0, 0)),
}

_PREFIXES: Dict[str, float] = {
    "p": 1e-12,
    "n": 1e-9,
    "u": 1e-6,
    "m": 1e-3,
    "c": 1e-2,
    "d": 1e-1,
    "k": 1e3,
    "M": 1e6,
    "G": 1e9,
    "T": 1e12,
}

_PREFIXABLE = {
    "m", "g", "s", "A", "K", "mol", "Hz", "N", "Pa", "bar", "J", "eV",
    "cal", "W", "C", "V", "ohm", "F", "H", "T", "Wb", "l", "L",
}


def _dim_add(a: DimVec, b: DimVec, sign: int = 1) -> DimVec:
    return tuple(a[i] + sign * b[i] for i in range(7))  # type: ignore[return-value]


def _dim_scale(a: DimVec, k: int) -> DimVec:
    return tuple(a[i] * k for i in range(7))  # type: ignore[return-value]


def _format_dim(d: DimVec) -> str:
    labels = ("M", "L", "T", "I", "Theta", "N", "J")
    parts = []
    for name, exp in zip(labels, d):
        if exp == 1:
            parts.append(name)
        elif exp != 0:
            parts.append(f"{name}^{exp}")
    return " * ".join(parts) if parts else "dimensionless"


def _resolve_single_unit(sym: str) -> Tuple[float, DimVec]:
    if sym in _BASE_UNITS:
        return _BASE_UNITS[sym]
    if len(sym) >= 2 and sym[0] in _PREFIXES and sym[1:] in _PREFIXABLE and sym[1:] in _BASE_UNITS:
        scale, dim = _BASE_UNITS[sym[1:]]
        return _PREFIXES[sym[0]] * scale, dim
    # Case-insensitive fallback for common lowercase inputs like mpa, kpa, kw, mwh
    low = sym.lower()
    for base_k, val in _BASE_UNITS.items():
        if base_k.lower() == low:
            return val
    if len(sym) >= 2 and sym[0] in _PREFIXES:
        for base_k in _PREFIXABLE:
            if base_k.lower() == sym[1:].lower() and base_k in _BASE_UNITS:
                scale, dim = _BASE_UNITS[base_k]
                return _PREFIXES[sym[0]] * scale, dim
    raise ValueError(f"unknown unit symbol: {sym!r}")


_UNIT_TOKEN_RE = re.compile(r"\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|[A-Za-z_][A-Za-z0-9_]*|\*\*|[*/^()-]")


def parse_unit_expr(expr: str) -> Tuple[float, DimVec]:
    """Parse a compound unit expression (e.g. 'kN * m', 'kg/(m*s^2)', '36 km/h') into (si_factor, DimVec)."""
    raw = (expr or "").strip()
    if not raw:
        return 1.0, _ZERO_DIM
    tokens = _UNIT_TOKEN_RE.findall(raw.replace("·", "*"))
    pos = 0

    def peek() -> Optional[str]:
        return tokens[pos] if pos < len(tokens) else None

    def consume() -> str:
        nonlocal pos
        tok = tokens[pos]
        pos += 1
        return tok

    def parse_expr() -> Tuple[float, DimVec]:
        val, dim = parse_term()
        while peek() in ("*", "/"):
            op = consume()
            rval, rdim = parse_term()
            if op == "*":
                val *= rval
                dim = _dim_add(dim, rdim, +1)
            else:
                val /= rval
                dim = _dim_add(dim, rdim, -1)
        return val, dim

    def parse_term() -> Tuple[float, DimVec]:
        val, dim = parse_atom()
        if peek() in ("^", "**"):
            consume()
            sign = 1
            if peek() == "-":
                consume()
                sign = -1
            exp_tok = consume()
            exp_int = int(exp_tok) * sign
            val = val ** exp_int
            dim = _dim_scale(dim, exp_int)
        return val, dim

    def parse_atom() -> Tuple[float, DimVec]:
        tok = peek()
        if tok is None:
            raise ValueError(f"unexpected end of unit expression: {expr!r}")
        if tok == "(":
            consume()
            val, dim = parse_expr()
            if peek() != ")":
                raise ValueError(f"missing ')' in unit expression: {expr!r}")
            consume()
            return val, dim
        consume()
        if re.fullmatch(r"\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", tok):
            return float(tok), _ZERO_DIM
        return _resolve_single_unit(tok)

    result = parse_expr()
    if pos != len(tokens):
        raise ValueError(f"unexpected token {tokens[pos]!r} in unit expression: {expr!r}")
    return result


# ---------------------------------------------------------------------------
# 4. Numerical Calculus, Linear Algebra, ODE (RK45), Uncertainty
# ---------------------------------------------------------------------------

def _adaptive_simpson(fn: Callable[[float], float], a: float, b: float, tol: float = 1e-9, max_depth: int = 16) -> float:
    def _simp(x0: float, x1: float, f0: float, fm: float, f1: float) -> float:
        return (x1 - x0) / 6.0 * (f0 + 4.0 * fm + f1)

    def _rec(x0: float, x1: float, f0: float, fm: float, f1: float, whole: float, eps: float, depth: int) -> float:
        xm = 0.5 * (x0 + x1)
        fl = fn(0.5 * (x0 + xm))
        fr = fn(0.5 * (xm + x1))
        left = _simp(x0, xm, f0, fl, fm)
        right = _simp(xm, x1, fm, fr, f1)
        delta = left + right - whole
        if depth <= 0 or abs(delta) <= 15.0 * eps:
            return left + right + delta / 15.0
        return _rec(x0, xm, f0, fl, fm, left, 0.5 * eps, depth - 1) + _rec(xm, x1, fm, fr, f1, right, 0.5 * eps, depth - 1)

    fa, fb = fn(a), fn(b)
    fm = fn(0.5 * (a + b))
    return _rec(a, b, fa, fm, fb, _simp(a, b, fa, fm, fb), tol, max_depth)


def _solve_root_brent_like(fn: Callable[[float], float], a: float, b: float, tol: float = 1e-10, max_iter: int = 100) -> Dict[str, Any]:
    fa, fb = fn(a), fn(b)
    if abs(fa) <= tol:
        return {"root": a, "f_at_root": fa, "iterations": 0, "method": "endpoint"}
    if abs(fb) <= tol:
        return {"root": b, "f_at_root": fb, "iterations": 0, "method": "endpoint"}
    if fa * fb > 0:
        raise ValueError(f"root bracket [{a}, {b}] does not straddle zero: f(a)={fa}, f(b)={fb}")

    lo, hi = a, b
    flo, fhi = fa, fb
    for it in range(1, max_iter + 1):
        # Try secant step inside bracket, else bisect
        mid = 0.5 * (lo + hi)
        if abs(fhi - flo) > 1e-15:
            sec = hi - fhi * (hi - lo) / (fhi - flo)
            if lo < sec < hi:
                x = 0.5 * (sec + mid) if it % 3 == 0 else sec
            else:
                x = mid
        else:
            x = mid
        fx = fn(x)
        if abs(fx) <= tol or abs(hi - lo) <= tol:
            return {"root": x, "f_at_root": fx, "iterations": it, "method": "hybrid_secant_bisect"}
        if flo * fx <= 0:
            hi, fhi = x, fx
        else:
            lo, flo = x, fx
    x = 0.5 * (lo + hi)
    return {"root": x, "f_at_root": fn(x), "iterations": max_iter, "method": "hybrid_secant_bisect"}


def _solve_linear(A: List[List[float]], b: Optional[List[float]] = None) -> Dict[str, Any]:
    n = len(A)
    if n == 0 or any(len(row) != n for row in A):
        raise ValueError("A must be a non-empty square n x n matrix")
    if b is not None and len(b) != n:
        raise ValueError(f"b length {len(b)} must match A dimension {n}")

    # Augmented [A | I | b]
    rhs_cols = n + (1 if b is not None else 0)
    M = [
        [float(A[i][j]) for j in range(n)]
        + [1.0 if i == j else 0.0 for j in range(n)]
        + ([float(b[i])] if b is not None else [])
        for i in range(n)
    ]

    det_sign = 1.0
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-14:
            raise ValueError("matrix is singular (zero pivot)")
        if piv != col:
            M[col], M[piv] = M[piv], M[col]
            det_sign = -det_sign
        div = M[col][col]
        for j in range(col, n + rhs_cols):
            M[col][j] /= div
        M[col][col] = div  # temporarily keep diagonal for determinant

        for r in range(n):
            if r == col:
                continue
            factor = M[r][col]
            if factor == 0.0:
                continue
            for j in range(col + 1, n + rhs_cols):
                M[r][j] -= factor * M[col][j]
            M[r][col] = 0.0

    det = det_sign
    for i in range(n):
        det *= M[i][i]
    inv = [[round(M[i][n + j], 10) for j in range(n)] for i in range(n)]

    # Inf-norm condition number ||A||_inf * ||A^-1||_inf
    norm_a = max(sum(abs(x) for x in row) for row in A)
    norm_inv = max(sum(abs(x) for x in row) for row in inv)
    cond_inf = norm_a * norm_inv

    out: Dict[str, Any] = {
        "dimension": n,
        "determinant": _round_sig(det, 10),
        "condition_number_inf": _round_sig(cond_inf, 6),
        "inverse": inv if n <= 6 else None,
    }
    if b is not None:
        x_sol = [M[i][2 * n] for i in range(n)]
        residual = [sum(A[i][j] * x_sol[j] for j in range(n)) - b[i] for i in range(n)]
        max_res = max(abs(r) for r in residual)
        out["solution_x"] = [_round_sig(v, 10) for v in x_sol]
        out["max_residual"] = max_res
    return out


# Dormand-Prince RK45 coefficients
_DP_A = [
    [],
    [1 / 5],
    [3 / 40, 9 / 40],
    [44 / 45, -56 / 15, 32 / 9],
    [19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729],
    [9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656],
    [35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84],
]
_DP_C = [0.0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1.0, 1.0]
_DP_E = [
    35 / 384 - 5179 / 57600,
    0.0,
    500 / 1113 - 7571 / 16695,
    125 / 192 - 393 / 640,
    -2187 / 6784 + 92097 / 339200,
    11 / 84 - 187 / 2100,
    -1 / 40,
]


def _solve_ode_rk45(
    rhs_exprs: List[str],
    state_names: List[str],
    y0: List[float],
    t_span: Tuple[float, float],
    params: Optional[Dict[str, float]] = None,
    tol: float = 1e-6,
    max_steps: int = 5000,
) -> Dict[str, Any]:
    dim = len(rhs_exprs)
    if dim == 0 or len(state_names) != dim or len(y0) != dim:
        raise ValueError("rhs_exprs, state_names, and y0 must have equal non-zero length")
    compiled = [safe_compile_expr(e) for e in rhs_exprs]
    base_env = dict(params or {})

    def f(t: float, y: List[float]) -> List[float]:
        env = dict(base_env)
        env["t"] = t
        for name, val in zip(state_names, y):
            env[name] = val
        return [fn(env) for fn in compiled]

    t, t_end = float(t_span[0]), float(t_span[1])
    if t_end == t:
        return {"t_final": t, "y_final": {n: v for n, v in zip(state_names, y0)}, "steps": 0}

    direction = 1.0 if t_end > t else -1.0
    h = direction * min(abs(t_end - t) / 20.0, 0.05)
    y = [float(v) for v in y0]
    steps = 0
    y_min = list(y)
    y_max = list(y)

    while (direction > 0 and t < t_end) or (direction < 0 and t > t_end):
        if steps >= max_steps:
            raise ValueError(f"RK45 exceeded max_steps={max_steps}")
        if abs(t_end - t) < abs(h):
            h = t_end - t

        ks: List[List[float]] = []
        for s in range(7):
            ts = t + _DP_C[s] * h
            ys = [
                y[i] + h * sum(_DP_A[s][j] * ks[j][i] for j in range(s))
                for i in range(dim)
            ]
            ks.append(f(ts, ys))

        y_next = [
            y[i] + h * sum(_DP_A[6][j] * ks[j][i] for j in range(6))
            for i in range(dim)
        ]
        err = max(
            abs(h * sum(_DP_E[j] * ks[j][i] for j in range(7)))
            / max(1.0, abs(y[i]), abs(y_next[i]))
            for i in range(dim)
        )

        if err <= tol or abs(h) <= 1e-12:
            t += h
            y = y_next
            steps += 1
            for i in range(dim):
                y_min[i] = min(y_min[i], y[i])
                y_max[i] = max(y_max[i], y[i])
            scale = 2.0 if err == 0.0 else min(2.0, 0.9 * (tol / err) ** 0.2)
            h *= max(0.2, scale)
        else:
            scale = max(0.1, 0.9 * (tol / err) ** 0.25)
            h *= scale

    return {
        "method": "Dormand-Prince RK45",
        "tol": tol,
        "steps": steps,
        "t_final": _round_sig(t, 10),
        "y_final": {n: _round_sig(v, 10) for n, v in zip(state_names, y)},
        "y_min": {n: _round_sig(v, 8) for n, v in zip(state_names, y_min)},
        "y_max": {n: _round_sig(v, 8) for n, v in zip(state_names, y_max)},
    }


# ---------------------------------------------------------------------------
# 5. Registry Registration
# ---------------------------------------------------------------------------

def register_scientific_tools(registry: MCPToolRegistry) -> None:
    """Register pure-Python scientific & computational physics calculator tools."""

    async def sci_constants_lookup(names: Optional[List[str]] = None) -> Dict[str, Any]:
        """Look up CODATA physical and engineering constants with units."""
        if not names:
            return {"constants": CONSTANTS_TABLE}
        found: Dict[str, Any] = {}
        missing: List[str] = []
        for n in names:
            if n in CONSTANTS_TABLE:
                found[n] = CONSTANTS_TABLE[n]
            else:
                matches = {k: v for k, v in CONSTANTS_TABLE.items() if k.lower() == str(n).lower()}
                if matches:
                    found.update(matches)
                else:
                    missing.append(str(n))
        out: Dict[str, Any] = {"constants": found}
        if missing:
            out["missing"] = missing
        return out

    async def sci_dimensional_check(
        value: float = 1.0,
        from_unit: str = "1",
        to_unit: Optional[str] = None,
        check_equals_unit: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Parse compound SI/Imperial units, convert values, and verify dimensional consistency."""
        try:
            f_scale, f_dim = parse_unit_expr(from_unit)
        except ValueError as exc:
            return {"error": str(exc)}

        out: Dict[str, Any] = {
            "input": value,
            "from_unit": from_unit,
            "si_dimensions": _format_dim(f_dim),
            "si_value": _round_sig(float(value) * f_scale, 10),
        }

        if to_unit is not None:
            try:
                t_scale, t_dim = parse_unit_expr(to_unit)
            except ValueError as exc:
                return {"error": str(exc)}
            if f_dim != t_dim:
                return {
                    "ok": False,
                    "dimensional_consistent": False,
                    "error": f"dimensional mismatch: {from_unit} [{_format_dim(f_dim)}] != {to_unit} [{_format_dim(t_dim)}]",
                }
            out["to_unit"] = to_unit
            out["converted"] = _round_sig(float(value) * f_scale / t_scale, 10)
            out["dimensional_consistent"] = True

        if check_equals_unit is not None:
            try:
                _, c_dim = parse_unit_expr(check_equals_unit)
            except ValueError as exc:
                return {"error": str(exc)}
            out["check_equals_unit"] = check_equals_unit
            out["dimensional_consistent"] = f_dim == c_dim
            if f_dim != c_dim:
                out["mismatch_detail"] = f"[{_format_dim(f_dim)}] != [{_format_dim(c_dim)}]"

        return out

    async def sci_eval_expression(
        expression: str,
        variables: Optional[Dict[str, float]] = None,
        mode: str = "eval",
        var_name: str = "x",
        a: Optional[float] = None,
        b: Optional[float] = None,
        at_point: Optional[float] = None,
        sig_figs: int = 8,
    ) -> Dict[str, Any]:
        """Evaluate safe math expression, numeric derivative, Simpson integral, or Brent root."""
        try:
            fn = safe_compile_expr(expression)
        except Exception as exc:  # noqa: BLE001
            return {"error": f"invalid expression: {exc}"}

        base_env = {str(k): float(v) for k, v in (variables or {}).items()}
        m = (mode or "eval").strip().lower()

        try:
            if m == "eval":
                val = fn(base_env)
                return {"mode": "eval", "result": _round_sig(val, sig_figs), "exact_float": val}

            if m == "derivative":
                x0 = float(at_point if at_point is not None else base_env.get(var_name, 0.0))
                h = max(1e-6, abs(x0) * 1e-6)
                ep, em = dict(base_env), dict(base_env)
                ep[var_name] = x0 + h
                em[var_name] = x0 - h
                deriv = (fn(ep) - fn(em)) / (2.0 * h)
                return {"mode": "derivative", "var": var_name, "at": x0, "result": _round_sig(deriv, sig_figs)}

            if m == "integral":
                if a is None or b is None:
                    return {"error": "integral mode requires bounds a and b"}
                def _f1(x: float) -> float:
                    env = dict(base_env)
                    env[var_name] = x
                    return fn(env)
                val = _adaptive_simpson(_f1, float(a), float(b))
                return {"mode": "integral", "var": var_name, "a": a, "b": b, "result": _round_sig(val, sig_figs)}

            if m == "root":
                if a is None or b is None:
                    return {"error": "root mode requires bracket [a, b]"}
                def _f2(x: float) -> float:
                    env = dict(base_env)
                    env[var_name] = x
                    return fn(env)
                res = _solve_root_brent_like(_f2, float(a), float(b))
                res["mode"] = "root"
                res["root"] = _round_sig(res["root"], sig_figs)
                return res

            return {"error": f"unsupported mode: {mode!r} (use eval, derivative, integral, root)"}
        except Exception as exc:  # noqa: BLE001
            return {"error": f"evaluation failed: {exc}"}

    async def sci_solve_linear_system(
        matrix_A: List[List[float]],
        vector_b: Optional[List[float]] = None,
    ) -> Dict[str, Any]:
        """Solve Ax=b, determinant, condition number, and inverse (for n<=6)."""
        try:
            return _solve_linear(matrix_A, vector_b)
        except Exception as exc:  # noqa: BLE001
            return {"error": str(exc)}

    async def sci_solve_ode(
        rhs_expressions: List[str],
        state_names: List[str],
        y0: List[float],
        t_start: float,
        t_end: float,
        params: Optional[Dict[str, float]] = None,
        tol: float = 1e-6,
    ) -> Dict[str, Any]:
        """Solve an ODE system dy/dt = f(t, y) via adaptive Dormand-Prince RK45."""
        try:
            return _solve_ode_rk45(
                rhs_exprs=rhs_expressions,
                state_names=state_names,
                y0=y0,
                t_span=(t_start, t_end),
                params=params,
                tol=tol,
            )
        except Exception as exc:  # noqa: BLE001
            return {"error": str(exc)}

    async def sci_uncertainty_propagate(
        expression: str,
        nominal_values: Dict[str, float],
        uncertainties: Dict[str, float],
        monte_carlo_samples: int = 2000,
        seed: int = 42,
        sig_figs: int = 6,
    ) -> Dict[str, Any]:
        """Propagate input uncertainties via first-order partial derivatives + Monte Carlo."""
        try:
            fn = safe_compile_expr(expression)
        except Exception as exc:  # noqa: BLE001
            return {"error": f"invalid expression: {exc}"}

        nom = {str(k): float(v) for k, v in nominal_values.items()}
        uncs = {str(k): abs(float(v)) for k, v in uncertainties.items()}

        try:
            y_nom = fn(nom)
            var_sum = 0.0
            sensitivities: Dict[str, float] = {}
            for k, u in uncs.items():
                if k not in nom or u == 0.0:
                    continue
                h = max(1e-7, abs(nom[k]) * 1e-6, u * 1e-3)
                ep, em = dict(nom), dict(nom)
                ep[k] = nom[k] + h
                em[k] = nom[k] - h
                df_dx = (fn(ep) - fn(em)) / (2.0 * h)
                sensitivities[k] = _round_sig(df_dx, sig_figs)
                var_sum += (df_dx * u) ** 2
            sigma_linear = math.sqrt(var_sum)

            n_mc = max(100, min(int(monte_carlo_samples), 20000))
            rng = random.Random(seed)
            samples: List[float] = []
            for _ in range(n_mc):
                draw = {
                    k: (rng.gauss(v, uncs[k]) if uncs.get(k, 0.0) > 0 else v)
                    for k, v in nom.items()
                }
                samples.append(fn(draw))
            samples.sort()
            mc_mean = statistics.fmean(samples)
            mc_std = statistics.stdev(samples)
            lo_95 = samples[int(0.025 * (n_mc - 1))]
            hi_95 = samples[int(0.975 * (n_mc - 1))]

            return {
                "nominal": _round_sig(y_nom, sig_figs),
                "linear_uncertainty": _round_sig(sigma_linear, sig_figs),
                "mc_samples": n_mc,
                "mc_mean": _round_sig(mc_mean, sig_figs),
                "mc_std": _round_sig(mc_std, sig_figs),
                "ci_95": [_round_sig(lo_95, sig_figs), _round_sig(hi_95, sig_figs)],
                "sensitivities": sensitivities,
            }
        except Exception as exc:  # noqa: BLE001
            return {"error": f"uncertainty propagation failed: {exc}"}

    registry.register(
        "sci_constants_lookup",
        sci_constants_lookup,
        {
            "type": "object",
            "properties": {"names": {"type": "array", "items": {"type": "string"}}},
        },
    )
    registry.register(
        "sci_dimensional_check",
        sci_dimensional_check,
        {
            "type": "object",
            "properties": {
                "value": {"type": "number", "default": 1.0},
                "from_unit": {"type": "string"},
                "to_unit": {"type": "string"},
                "check_equals_unit": {"type": "string"},
            },
            "required": ["from_unit"],
        },
    )
    registry.register(
        "sci_eval_expression",
        sci_eval_expression,
        {
            "type": "object",
            "properties": {
                "expression": {"type": "string"},
                "variables": {"type": "object"},
                "mode": {"type": "string", "default": "eval"},
                "var_name": {"type": "string", "default": "x"},
                "a": {"type": "number"},
                "b": {"type": "number"},
                "at_point": {"type": "number"},
                "sig_figs": {"type": "integer", "default": 8},
            },
            "required": ["expression"],
        },
    )
    registry.register(
        "sci_solve_linear_system",
        sci_solve_linear_system,
        {
            "type": "object",
            "properties": {
                "matrix_A": {"type": "array"},
                "vector_b": {"type": "array"},
            },
            "required": ["matrix_A"],
        },
    )
    registry.register(
        "sci_solve_ode",
        sci_solve_ode,
        {
            "type": "object",
            "properties": {
                "rhs_expressions": {"type": "array", "items": {"type": "string"}},
                "state_names": {"type": "array", "items": {"type": "string"}},
                "y0": {"type": "array", "items": {"type": "number"}},
                "t_start": {"type": "number"},
                "t_end": {"type": "number"},
                "params": {"type": "object"},
                "tol": {"type": "number", "default": 1e-6},
            },
            "required": ["rhs_expressions", "state_names", "y0", "t_start", "t_end"],
        },
    )
    registry.register(
        "sci_uncertainty_propagate",
        sci_uncertainty_propagate,
        {
            "type": "object",
            "properties": {
                "expression": {"type": "string"},
                "nominal_values": {"type": "object"},
                "uncertainties": {"type": "object"},
                "monte_carlo_samples": {"type": "integer", "default": 2000},
                "sig_figs": {"type": "integer", "default": 6},
            },
            "required": ["expression", "nominal_values", "uncertainties"],
        },
    )
