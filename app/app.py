# -*- coding: utf-8 -*-
# ================================================================
# Simulador Interactivo de p-valor y Pruebas de Hipótesis
# Autor: Preparado para Diego (Shiny para Python + Shinylive)
# Requisitos locales: python>=3.10, shiny, numpy, pandas, scipy, matplotlib
# Compatible con Shinylive (GitHub Pages) sin servidor.
# ================================================================

from __future__ import annotations

import io
import math
import base64
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, Any

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")  # backend no interactivo para servidor/pyodide
import matplotlib.pyplot as plt

from shiny import App, reactive, render, ui, Inputs, Outputs, Session

# ------------------------------------------------
# Utilitarios estadísticos
# ------------------------------------------------

def clean_numeric(series: pd.Series) -> pd.Series:
    """Intenta convertir a numérico, descartando no-numéricos."""
    if series.dtype.kind in "biufc":
        return pd.to_numeric(series, errors="coerce")
    return pd.to_numeric(series.astype(str).str.replace(",", ".", regex=False), errors="coerce")

def tails_to_pvalue(p_raw: float, tails: str, stat: float) -> float:
    """
    Adapta p-valor según el tipo de colas:
      - bilateral: p = 2 * min(Pr(T<=t), Pr(T>=t))
      - derecha:  p = Pr(T >= t_obs)
      - izquierda:p = Pr(T <= t_obs)
    p_raw debe ser bilateral por defecto si se provee desde funciones *_ppf/pmf.
    Aquí trabajaremos con CDF de la distribución correspondiente.
    """
    # Esta función solo controla la combinación, la CDF dependerá de la prueba específica.
    # Se implementa ad hoc en compute_test_* para evitar confusión.
    return p_raw  # no se usa genéricamente

def ci_for_mean_t(x: np.ndarray, mu0: float, alpha: float) -> Tuple[float, float]:
    """Intervalo de confianza t de Student para la media de una muestra."""
    x = x[~np.isnan(x)]
    n = x.size
    if n < 2:
        return (np.nan, np.nan)
    mean = x.mean()
    s = x.std(ddof=1)
    tcrit = stats.t.ppf(1 - alpha / 2, df=n - 1)
    half = tcrit * s / math.sqrt(n)
    return (mean - half, mean + half)

def safe_var(x: np.ndarray, ddof: int = 1) -> float:
    x = x[~np.isnan(x)]
    if x.size <= ddof:
        return np.nan
    return float(np.var(x, ddof=ddof))

# ------------------------------------------------
# Pruebas de hipótesis (cálculo del estadístico y p-valor)
# ------------------------------------------------

@dataclass
class TestResult:
    metodo: str
    H0: str
    H1: str
    estadistico: float
    pvalor: float
    gl: Optional[float]
    alpha: float
    decision: str
    extra: Dict[str, Any]

def compute_one_mean(
    x: np.ndarray,
    mu0: float,
    alpha: float,
    tails: str,
    usar_z: bool = False,
    sigma_conocida: Optional[float] = None
) -> TestResult:
    """Prueba para una media (una muestra): z o t según corresponda."""
    x = x[~np.isnan(x)]
    n = x.size
    if n < 2:
        return TestResult(
            metodo="Media (una muestra)",
            H0=f"μ = {mu0}",
            H1={"bilateral": f"μ ≠ {mu0}", "derecha": f"μ > {mu0}", "izquierda": f"μ < {mu0}"}[tails],
            estadistico=np.nan,
            pvalor=np.nan,
            gl=None,
            alpha=alpha,
            decision="Muestra insuficiente",
            extra={"n": n},
        )

    mean = float(np.mean(x))
    s = float(np.std(x, ddof=1))
    se = (sigma_conocida / math.sqrt(n)) if (usar_z and sigma_conocida is not None) else (s / math.sqrt(n))
    if se == 0:
        stat = np.nan
    else:
        stat = (mean - mu0) / se

    if usar_z and sigma_conocida is not None:
        # Distribución normal estándar
        if tails == "bilateral":
            p = 2 * min(stats.norm.cdf(stat), 1 - stats.norm.cdf(stat))
        elif tails == "derecha":
            p = 1 - stats.norm.cdf(stat)
        else:  # izquierda
            p = stats.norm.cdf(stat)
        metodo = "Prueba z para μ (σ conocida)"
        gl = None
    else:
        # t de Student con n-1 g.l.
        df = n - 1
        if tails == "bilateral":
            p = 2 * min(stats.t.cdf(stat, df), 1 - stats.t.cdf(stat, df))
        elif tails == "derecha":
            p = 1 - stats.t.cdf(stat, df)
        else:
            p = stats.t.cdf(stat, df)
        metodo = "Prueba t para μ (σ desconocida)"
        gl = df

    decision = "Rechazar H0" if (p <= alpha) else "No rechazar H0"
    ci_lo, ci_hi = ci_for_mean_t(x, mu0, alpha) if not (usar_z and sigma_conocida) else (np.nan, np.nan)
    return TestResult(
        metodo=metodo,
        H0=f"μ = {mu0}",
        H1={"bilateral": f"μ ≠ {mu0}", "derecha": f"μ > {mu0}", "izquierda": f"μ < {mu0}"}[tails],
        estadistico=float(stat),
        pvalor=float(p),
        gl=gl,
        alpha=alpha,
        decision=decision,
        extra={"n": n, "media_muestral": mean, "desvio": s, "IC_lo": ci_lo, "IC_hi": ci_hi},
    )

def compute_two_means_indep(
    x: np.ndarray,
    y: np.ndarray,
    alpha: float,
    tails: str,
    delta0: float = 0.0,
    welch: bool = True
) -> TestResult:
    """Prueba t dos muestras independientes: Welch (default) o varianzas iguales."""
    x = x[~np.isnan(x)]
    y = y[~np.isnan(y)]
    nx, ny = x.size, y.size
    if nx < 2 or ny < 2:
        return TestResult(
            metodo="t dos muestras independientes",
            H0=f"(μ₁ - μ₂) = {delta0}",
            H1={"bilateral": f"(μ₁ - μ₂) ≠ {delta0}", "derecha": f"(μ₁ - μ₂) > {delta0}", "izquierda": f"(μ₁ - μ₂) < {delta0}"}[tails],
            estadistico=np.nan, pvalor=np.nan, gl=None, alpha=alpha,
            decision="Muestra insuficiente", extra={"n1": nx, "n2": ny}
        )

    mean1, mean2 = x.mean(), y.mean()
    s1, s2 = x.std(ddof=1), y.std(ddof=1)

    if welch:
        se2 = s1**2 / nx + s2**2 / ny
        stat = ((mean1 - mean2) - delta0) / math.sqrt(se2)
        df = (se2**2) / ((s1**2 / nx)**2 / (nx - 1) + (s2**2 / ny)**2 / (ny - 1))
    else:
        sp2 = ((nx - 1) * s1**2 + (ny - 1) * s2**2) / (nx + ny - 2)
        se = math.sqrt(sp2 * (1/nx + 1/ny))
        stat = ((mean1 - mean2) - delta0) / se
        df = nx + ny - 2

    if tails == "bilateral":
        p = 2 * min(stats.t.cdf(stat, df), 1 - stats.t.cdf(stat, df))
    elif tails == "derecha":
        p = 1 - stats.t.cdf(stat, df)
    else:
        p = stats.t.cdf(stat, df)

    decision = "Rechazar H0" if (p <= alpha) else "No rechazar H0"
    return TestResult(
        metodo="t dos muestras (Welch)" if welch else "t dos muestras (varianzas iguales)",
        H0=f"(μ₁ - μ₂) = {delta0}",
        H1={"bilateral": f"(μ₁ - μ₂) ≠ {delta0}", "derecha": f"(μ₁ - μ₂) > {delta0}", "izquierda": f"(μ₁ - μ₂) < {delta0}"}[tails],
        estadistico=float(stat),
        pvalor=float(p),
        gl=float(df),
        alpha=alpha,
        decision=decision,
        extra={"n1": nx, "n2": ny, "media1": float(mean1), "media2": float(mean2), "sd1": float(s1), "sd2": float(s2)},
    )

def compute_paired_t(
    x: np.ndarray,
    y: np.ndarray,
    alpha: float,
    tails: str,
    mu_d0: float = 0.0
) -> TestResult:
    """Prueba t pareada sobre las diferencias D = X - Y."""
    d = x - y
    d = d[~np.isnan(d)]
    n = d.size
    if n < 2:
        return TestResult("t pareada", f"μ_D = {mu_d0}", {"bilateral": f"μ_D ≠ {mu_d0}", "derecha": f"μ_D > {mu_d0}", "izquierda": f"μ_D < {mu_d0}"}[tails],
                          np.nan, np.nan, None, alpha, "Muestra insuficiente", {"n": n})
    md = d.mean()
    sd = d.std(ddof=1)
    stat = (md - mu_d0) / (sd / math.sqrt(n))
    df = n - 1
    if tails == "bilateral":
        p = 2 * min(stats.t.cdf(stat, df), 1 - stats.t.cdf(stat, df))
    elif tails == "derecha":
        p = 1 - stats.t.cdf(stat, df)
    else:
        p = stats.t.cdf(stat, df)
    decision = "Rechazar H0" if (p <= alpha) else "No rechazar H0"
    return TestResult("t pareada", f"μ_D = {mu_d0}",
                      {"bilateral": f"μ_D ≠ {mu_d0}", "derecha": f"μ_D > {mu_d0}", "izquierda": f"μ_D < {mu_d0}"}[tails],
                      float(stat), float(p), float(df), alpha, decision,
                      {"n": n, "media_D": float(md), "sd_D": float(sd)})

def compute_one_prop(
    x: np.ndarray,
    p0: float,
    alpha: float,
    tails: str,
    metodo: str = "normal"  # "normal" (aprox z) o "exacta" (binomial Clopper-Pearson para p-valor exacto bilateral)
) -> TestResult:
    """Prueba de una proporción."""
    x = x[~np.isnan(x)]
    # x debe contener 0/1
    x = np.where(x > 0.5, 1, 0)
    n = x.size
    k = int(x.sum())
    phat = k / n if n > 0 else np.nan

    if n == 0:
        return TestResult("Proporción (1 muestra)", f"p = {p0}",
                          {"bilateral": f"p ≠ {p0}", "derecha": f"p > {p0}", "izquierda": f"p < {p0}"}[tails],
                          np.nan, np.nan, None, alpha, "Muestra insuficiente",
                          {"n": n, "éxitos": k})

    if metodo == "normal":
        se = math.sqrt(p0 * (1 - p0) / n)
        stat = (phat - p0) / se if se > 0 else np.nan
        if tails == "bilateral":
            p = 2 * min(stats.norm.cdf(stat), 1 - stats.norm.cdf(stat))
        elif tails == "derecha":
            p = 1 - stats.norm.cdf(stat)
        else:
            p = stats.norm.cdf(stat)
        met = "z para proporción (aprox. normal)"
    else:
        # p-valor exacto usando binomial (bilateral con la regla de prob. <= a la observada en ambos lados)
        # Implementación simple: sumar probabilidades de resultados con prob <= P(X=k)
        # y con misma dirección según colas.
        rv = stats.binom(n, p0)
        pk = rv.pmf(k)
        if tails == "bilateral":
            probs = rv.pmf(range(0, n+1))
            mask = probs <= pk + 1e-15
            p = probs[mask].sum()
        elif tails == "derecha":
            p = 1 - rv.cdf(k - 1)
        else:
            p = rv.cdf(k)
        stat = np.nan
        met = "Binomial exacta (Clopper-Pearson p bilateral)"

    decision = "Rechazar H0" if (p <= alpha) else "No rechazar H0"
    return TestResult(
        metodo=met,
        H0=f"p = {p0}",
        H1={"bilateral": f"p ≠ {p0}", "derecha": f"p > {p0}", "izquierda": f"p < {p0}"}[tails],
        estadistico=float(stat) if not np.isnan(stat) else np.nan,
        pvalor=float(p),
        gl=None,
        alpha=alpha,
        decision=decision,
        extra={"n": n, "éxitos": k, "p_hat": float(phat)}
    )

def compute_two_props(
    x: np.ndarray,
    y: np.ndarray,
    alpha: float,
    tails: str,
    delta0: float = 0.0
) -> TestResult:
    """Prueba z dos proporciones (independientes)."""
    x = np.where(x > 0.5, 1, 0)
    y = np.where(y > 0.5, 1, 0)
    n1, n2 = x.size, y.size
    k1, k2 = int(x.sum()), int(y.sum())
    p1, p2 = k1 / n1 if n1 > 0 else np.nan, k2 / n2 if n2 > 0 else np.nan
    p_pool = (k1 + k2) / (n1 + n2) if (n1 + n2) > 0 else np.nan
    se = math.sqrt(p_pool * (1 - p_pool) * (1/n1 + 1/n2)) if p_pool == p_pool else np.nan
    stat = ((p1 - p2) - delta0) / se if se and se > 0 else np.nan
    if tails == "bilateral":
        p = 2 * min(stats.norm.cdf(stat), 1 - stats.norm.cdf(stat))
    elif tails == "derecha":
        p = 1 - stats.norm.cdf(stat)
    else:
        p = stats.norm.cdf(stat)
    decision = "Rechazar H0" if (p <= alpha) else "No rechazar H0"
    return TestResult("z para dos proporciones", f"(p₁ - p₂) = {delta0}",
                      {"bilateral": f"(p₁ - p₂) ≠ {delta0}", "derecha": f"(p₁ - p₂) > {delta0}", "izquierda": f"(p₁ - p₂) < {delta0}"}[tails],
                      float(stat), float(p), None, alpha, decision,
                      {"n1": n1, "n2": n2, "p1": float(p1), "p2": float(p2)})

def compute_one_variance(
    x: np.ndarray,
    sigma2_0: float,
    alpha: float,
    tails: str
) -> TestResult:
    """Prueba chi-cuadrado para una varianza."""
    x = x[~np.isnan(x)]
    n = x.size
    if n < 2:
        return TestResult("Varianza (1 muestra) χ²", f"σ² = {sigma2_0}",
                          {"bilateral": f"σ² ≠ {sigma2_0}", "derecha": f"σ² > {sigma2_0}", "izquierda": f"σ² < {sigma2_0}"}[tails],
                          np.nan, np.nan, None, alpha, "Muestra insuficiente", {"n": n})
    s2 = np.var(x, ddof=1)
    df = n - 1
    stat = df * s2 / sigma2_0
    if tails == "bilateral":
        lo = stats.chi2.ppf(alpha/2, df)
        hi = stats.chi2.ppf(1 - alpha/2, df)
        p = 2 * min(stats.chi2.cdf(stat, df), 1 - stats.chi2.cdf(stat, df))
    elif tails == "derecha":
        p = 1 - stats.chi2.cdf(stat, df)
    else:
        p = stats.chi2.cdf(stat, df)
    decision = "Rechazar H0" if (p <= alpha) else "No rechazar H0"
    return TestResult("Varianza (1 muestra) χ²", f"σ² = {sigma2_0}",
                      {"bilateral": f"σ² ≠ {sigma2_0}", "derecha": f"σ² > {sigma2_0}", "izquierda": f"σ² < {sigma2_0}"}[tails],
                      float(stat), float(p), float(df), alpha, decision,
                      {"n": n, "s2": float(s2)})

def compute_oneway_anova(groups: Dict[str, np.ndarray], alpha: float) -> TestResult:
    """ANOVA de un factor (k grupos). H0: todas las medias iguales."""
    clean = {g: v[~np.isnan(v)] for g, v in groups.items() if v.size > 1}
    if len(clean) < 2:
        return TestResult("ANOVA 1 factor (F de Fisher)", "Todas las μ son iguales",
                          "Al menos una μ difiere", np.nan, np.nan, None, alpha,
                          "Muestra insuficiente", {"k": len(clean)})
    # SciPy one-way ANOVA asume varianzas iguales (clásico)
    stat, p = stats.f_oneway(*clean.values())
    df1 = len(clean) - 1
    n_total = sum(len(v) for v in clean.values())
    df2 = n_total - len(clean)
    decision = "Rechazar H0" if (p <= alpha) else "No rechazar H0"
    return TestResult("ANOVA 1 factor (F de Fisher)", "Todas las μ son iguales",
                      "Al menos una μ difiere", float(stat), float(p), (df1, df2), alpha, decision,
                      {"k": len(clean), "n_total": n_total})

# ------------------------------------------------
# Gráficos de distribución nula con regiones críticas y t_obs
# ------------------------------------------------

def fig_null_distribution(test_name: str, stat: float, alpha: float, tails: str, df: Optional[float] = None):
    """
    Dibuja la distribución nula apropiada:
      - z: Normal(0,1)
      - t: t(df)
      - χ²: chi²(df)
      - F: F(df1, df2)
    Sombrea regiones críticas según α y colas, y marca el estadístico observado.
    """
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=120)

    if test_name.startswith("Prueba z") or test_name.startswith("z "):
        xs = np.linspace(-4.5, 4.5, 1200)
        ys = stats.norm.pdf(xs)
        ax.plot(xs, ys, lw=2)
        if tails == "bilateral":
            c = stats.norm.ppf(1 - alpha/2)
            ax.fill_between(xs, ys, where=(xs <= -c), alpha=0.2)
            ax.fill_between(xs, ys, where=(xs >= c),  alpha=0.2)
            ax.axvline(-c, ls="--")
            ax.axvline(c,  ls="--")
        elif tails == "derecha":
            c = stats.norm.ppf(1 - alpha)
            ax.fill_between(xs, ys, where=(xs >= c), alpha=0.2)
            ax.axvline(c, ls="--")
        else:
            c = stats.norm.ppf(alpha)
            ax.fill_between(xs, ys, where=(xs <= c), alpha=0.2)
            ax.axvline(c, ls="--")
        if stat == stat:
            ax.axvline(stat, color="black", lw=2)
        ax.set_title("Distribución nula: Z ~ N(0,1)")
        ax.set_xlabel("z")
        ax.set_ylabel("densidad")

    elif test_name.startswith("Prueba t") or test_name.startswith("t "):
        if df is None or df != df:
            df = 10.0
        xs = np.linspace(-5, 5, 1200)
        ys = stats.t.pdf(xs, df)
        ax.plot(xs, ys, lw=2)
        if tails == "bilateral":
            c = stats.t.ppf(1 - alpha/2, df)
            ax.fill_between(xs, ys, where=(xs <= -c), alpha=0.2)
            ax.fill_between(xs, ys, where=(xs >= c),  alpha=0.2)
            ax.axvline(-c, ls="--")
            ax.axvline(c,  ls="--")
        elif tails == "derecha":
            c = stats.t.ppf(1 - alpha, df)
            ax.fill_between(xs, ys, where=(xs >= c), alpha=0.2)
            ax.axvline(c, ls="--")
        else:
            c = stats.t.ppf(alpha, df)
            ax.fill_between(xs, ys, where=(xs <= c), alpha=0.2)
            ax.axvline(c, ls="--")
        if stat == stat:
            ax.axvline(stat, color="black", lw=2)
        ax.set_title(f"Distribución nula: t(df={int(round(df))})")
        ax.set_xlabel("t")
        ax.set_ylabel("densidad")

    elif "χ²" in test_name or "chi" in test_name.lower():
        if df is None or df != df:
            df = 10.0
        xs = np.linspace(max(0.001, stats.chi2.ppf(1e-4, df)), stats.chi2.ppf(0.9999, df), 1200)
        ys = stats.chi2.pdf(xs, df)
        ax.plot(xs, ys, lw=2)
        if tails == "bilateral":
            c_lo = stats.chi2.ppf(alpha/2, df)
            c_hi = stats.chi2.ppf(1 - alpha/2, df)
            ax.fill_between(xs, ys, where=(xs <= c_lo), alpha=0.2)
            ax.fill_between(xs, ys, where=(xs >= c_hi), alpha=0.2)
            ax.axvline(c_lo, ls="--")
            ax.axvline(c_hi, ls="--")
        elif tails == "derecha":
            c = stats.chi2.ppf(1 - alpha, df)
            ax.fill_between(xs, ys, where=(xs >= c), alpha=0.2)
            ax.axvline(c, ls="--")
        else:
            c = stats.chi2.ppf(alpha, df)
            ax.fill_between(xs, ys, where=(xs <= c), alpha=0.2)
            ax.axvline(c, ls="--")
        if stat == stat:
            ax.axvline(stat, color="black", lw=2)
        ax.set_title(f"Distribución nula: χ²(df={int(round(df))})")
        ax.set_xlabel("χ²")
        ax.set_ylabel("densidad")

    elif test_name.startswith("ANOVA") or test_name.startswith("F "):
        # Mostrar F con df1, df2 en extra
        # Aquí solo pintamos un F genérico si no están los df
        df1, df2 = (3.0, 20.0)
        xs = np.linspace(0.001, stats.f.ppf(0.999, df1, df2), 1200)
        ys = stats.f.pdf(xs, df1, df2)
        ax.plot(xs, ys, lw=2)
        c = stats.f.ppf(1 - alpha, df1, df2)
        ax.fill_between(xs, ys, where=(xs >= c), alpha=0.2)
        ax.axvline(c, ls="--")
        if stat == stat:
            ax.axvline(stat, color="black", lw=2)
        ax.set_title("Distribución nula: F(df1, df2)")
        ax.set_xlabel("F")
        ax.set_ylabel("densidad")

    ax.grid(alpha=0.15)
    fig.tight_layout()
    return fig

def fig_to_base64_png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode("ascii")
    plt.close(fig)
    return f"data:image/png;base64,{b64}"

# ------------------------------------------------
# Datos de ejemplo y generador
# ------------------------------------------------

def sample_normal(n=30, mean=0.0, sd=1.0, seed=123):
    rng = np.random.default_rng(seed)
    return rng.normal(mean, sd, n)

def sample_binomial(n=100, p=0.3, seed=123):
    rng = np.random.default_rng(seed)
    return rng.binomial(1, p, n)

def sample_poisson(n=80, lam=3.0, seed=123):
    rng = np.random.default_rng(seed)
    return rng.poisson(lam, n)

EJEMPLOS = {
    "Normal (una muestra)": sample_normal(40, 5.0, 2.0, seed=100),
    "Dos grupos (Normal)": (sample_normal(30, 5.0, 2.0, seed=101), sample_normal(28, 4.4, 2.2, seed=202)),
    "Binomial (éxito=1)": sample_binomial(120, 0.35, seed=103),
    "Poisson (conteos)": sample_poisson(100, 2.0, seed=104),
    "ANOVA simple (k=3)": {
        "A": sample_normal(20, 5.0, 1.0, seed=111),
        "B": sample_normal(22, 4.0, 1.2, seed=222),
        "C": sample_normal(18, 6.2, 1.1, seed=333),
    }
}

# ------------------------------------------------
# Interfaz de usuario (UI)
# ------------------------------------------------

SIDEBAR = ui.sidebar(
    ui.h3("Control del experimento"),
    ui.input_select(
        "source", "Fuente de datos",
        choices={
            "ejemplo": "Ejemplos precargados",
            "csv": "Subir CSV (propios)",
            "sim": "Generador simulado"
        },
        selected="ejemplo"
    ),
    ui.panel_conditional(
        "input.source == 'ejemplo'",
        ui.input_select("ejemplo", "Elegir ejemplo", choices=list(EJEMPLOS.keys()))
    ),
    ui.panel_conditional(
        "input.source == 'csv'",
        ui.input_file("file", "Archivo CSV", accept=[".csv"]),
        ui.input_select("columna", "Variable numérica / binaria (1 muestra)", choices=[]),
        ui.input_select("grupo", "Columna de grupo (opcional, 2 muestras / ANOVA)", choices=[]),
        ui.input_select("grupoA", "Grupo A", choices=[]),
        ui.input_select("grupoB", "Grupo B", choices=[])
    ),
    ui.panel_conditional(
        "input.source == 'sim'",
        ui.input_select(
            "sim_tipo", "Tipo de datos simulados",
            choices={
                "normal": "Normal (una muestra)",
                "dos_normales": "Dos normales (independientes)",
                "binomial": "Bernoulli/Binomial (0/1)",
                "anova": "ANOVA simple (k grupos)"
            }
        ),
        ui.input_slider("n", "n (por grupo)", 5, 500, 60, step=1),
        ui.input_slider("media1", "Media grupo/único", -10.0, 10.0, 0.5, step=0.1),
        ui.input_slider("sd1", "Desvío estándar grupo/único", 0.1, 10.0, 2.0, step=0.1),
        ui.input_slider("media2", "Media grupo B", -10.0, 10.0, 0.0, step=0.1),
        ui.input_slider("sd2", "Desvío estándar grupo B", 0.1, 10.0, 2.5, step=0.1),
        ui.input_slider("p_bin", "p (Bernoulli)", 0.01, 0.99, 0.35, step=0.01),
        ui.input_slider("k_grupos", "k (ANOVA)", 2, 6, 3, step=1),
        ui.input_action_button("simular", "Simular nueva muestra")
    ),
    ui.hr(),
    ui.input_select(
        "prueba", "Prueba de hipótesis",
        choices={
            "mean_1_t": "Media (1 muestra) t (σ desconocida)",
            "mean_1_z": "Media (1 muestra) z (σ conocida)",
            "mean_2_ind": "Medias (2 independientes) t",
            "mean_pareada": "Media (pareada) t",
            "prop_1": "Proporción (1 muestra)",
            "prop_2": "Proporciones (2 independientes) z",
            "var_1": "Varianza (1 muestra) χ²",
            "anova_1": "ANOVA 1 factor (F)"
        },
        selected="mean_1_t"
    ),
    ui.input_select("colas", "Colas de la prueba", choices={"bilateral":"Bilateral", "derecha":"Cola derecha", "izquierda":"Cola izquierda"}, selected="bilateral"),
    ui.input_numeric("alpha", "Nivel de significancia α", 0.05, min=1e-4, max=0.2, step=0.005),
    ui.panel_conditional(
        "input.prueba == 'mean_1_t' || input.prueba == 'mean_1_z'",
        ui.input_numeric("mu0", "Valor hipotético μ₀", 0.0),
    ),
    ui.panel_conditional(
        "input.prueba == 'mean_1_z'",
        ui.input_numeric("sigma_conocida", "σ conocida", 1.0, min=1e-6)
    ),
    ui.panel_conditional(
        "input.prueba == 'mean_2_ind'",
        ui.input_numeric("delta0", "Δ₀ = μ₁ − μ₂ bajo H₀", 0.0),
        ui.input_checkbox("welch", "Usar Welch (varianzas desiguales)", True)
    ),
    ui.panel_conditional(
        "input.prueba == 'mean_pareada'",
        ui.input_numeric("mu_d0", "μ_D,0 (media de diferencias bajo H₀)", 0.0)
    ),
    ui.panel_conditional(
        "input.prueba == 'prop_1'",
        ui.input_numeric("p0", "p₀ bajo H₀", 0.5, min=0.0, max=1.0, step=0.01),
        ui.input_select("prop1_metodo", "Método", choices={"normal":"Aprox. normal (z)","exacta":"Exacta binomial"}, selected="normal")
    ),
    ui.panel_conditional(
        "input.prueba == 'prop_2'",
        ui.input_numeric("deltap0", "Δ₀ = p₁ − p₂ bajo H₀", 0.0, min=-1.0, max=1.0, step=0.01)
    ),
    ui.panel_conditional(
        "input.prueba == 'var_1'",
        ui.input_numeric("sigma2_0", "σ²₀ bajo H₀", 1.0, min=1e-8)
    ),
    ui.hr(),
    ui.h4("Potencia (opcional)"),
    ui.input_checkbox("calc_power", "Estimar potencia puntual", False),
    ui.input_numeric("efecto", "Tamaño de efecto (δ)", 0.5, step=0.1),
    ui.input_numeric("n_power", "n (por grupo / muestra)", 30, min=2, step=1),
    ui.help_text("Potencia aproximada usable en pruebas de medias y proporciones."),
)

MAIN = ui.layout_columns(
    ui.value_box(
        "Ayuda", "¿Qué es un p-valor?",
        "Es la probabilidad, bajo H0, de obtener un estadístico tan extremo como el observado (o más) en la dirección de H1. Un p-valor pequeño sugiere evidencia contra H0.",
        showcase=ui.markdown("**Interpretación:** si p ≤ α ⇒ *rechazar H0*; si p > α ⇒ *no rechazar H0*."),
        theme="bg-gradient"
    ),
    ui.card(
        ui.card_header("Resultados de la prueba"),
        ui.output_text_verbatim("resumen"),
        ui.input_action_button("recalcular", "Recalcular"),
    ),
    ui.card(
        ui.card_header("Distribución nula y región crítica"),
        ui.output_image("figura", inline=True, height="auto"),
    ),
    ui.card(
        ui.card_header("Potencia (si se solicita)"),
        ui.output_text_verbatim("power_out")
    ),
    ui.card(
        ui.card_header("Vista de datos"),
        ui.output_table("head_table")
    ),
    col_widths=(4,4,4,4,12)
)

app_ui = ui.page_sidebar(
    SIDEBAR,
    ui.h2("Simulador Interactivo del p-valor y Pruebas de Hipótesis (Shiny · Python)"),
    MAIN,
    title="Simulador p-valor · Diego",
)

# ------------------------------------------------
# Server
# ------------------------------------------------

def server(input: Inputs, output: Outputs, session: Session):

    # Estado reactivo con datos
    @reactive.calc
    def datos() -> Dict[str, Any]:
        # Retorna un diccionario estandarizado:
        # { "univar": np.ndarray, "grupoA": np.ndarray, "grupoB": np.ndarray, "groups": dict(nombre->np.ndarray) }
        src = input.source()
        if src == "ejemplo":
            name = input.ejemplo()
            ej = EJEMPLOS.get(name)
            if name == "Dos grupos (Normal)":
                x, y = ej
                return {"univar": x.astype(float), "grupoA": x.astype(float), "grupoB": y.astype(float), "groups": None}
            elif name == "ANOVA simple (k=3)":
                return {"univar": np.concatenate(list(ej.values())).astype(float),
                        "grupoA": None, "grupoB": None, "groups": ej}
            else:
                arr = ej
                # Para binomial, convertir a 0/1 float por compatibilidad
                return {"univar": np.array(arr, dtype=float), "grupoA": None, "grupoB": None, "groups": None}

        elif src == "csv":
            f = input.file()
            if f is None:
                return {"univar": np.array([], dtype=float), "grupoA": None, "grupoB": None, "groups": None}
            df = pd.read_csv(f[0]["datapath"])
            # Intentar poblar selectores de columnas/grupos dinámicamente
            session.send_input_message("columna", {"choices": df.columns.tolist()})
            session.send_input_message("grupo",   {"choices": [""] + df.columns.tolist()})
            # Si hay columna de grupo seleccionada, también poblamos niveles
            gcol = input.grupo()
            if gcol and gcol in df.columns:
                lvls = sorted([str(v) for v in pd.unique(df[gcol]) if pd.notna(v)])
                session.send_input_message("grupoA", {"choices": lvls})
                session.send_input_message("grupoB", {"choices": lvls})
                # extraemos arrays
                col = input.columna()
                if col and col in df.columns:
                    x = clean_numeric(df[col].copy())
                    # dos muestras
                    a, b = input.grupoA(), input.grupoB()
                    if a and b and a != b:
                        xa = clean_numeric(df.loc[df[gcol].astype(str)==str(a), col])
                        xb = clean_numeric(df.loc[df[gcol].astype(str)==str(b), col])
                        # Para ANOVA, generar dict por nivel
                        groups = {str(k): clean_numeric(df.loc[df[gcol].astype(str)==str(k), col]).dropna().to_numpy(dtype=float) for k in lvls}
                        return {"univar": x.dropna().to_numpy(dtype=float),
                                "grupoA": xa.dropna().to_numpy(dtype=float),
                                "grupoB": xb.dropna().to_numpy(dtype=float),
                                "groups": groups}
                    else:
                        groups = None
                        if gcol:
                            groups = {str(k): clean_numeric(df.loc[df[gcol].astype(str)==str(k), col]).dropna().to_numpy(dtype=float) for k in lvls}
                        return {"univar": x.dropna().to_numpy(dtype=float), "grupoA": None, "grupoB": None, "groups": groups}
                else:
                    return {"univar": np.array([], dtype=float), "grupoA": None, "grupoB": None, "groups": None}
            else:
                # sólo columna numérica
                col = input.columna()
                if col and col in df.columns:
                    x = clean_numeric(df[col])
                    return {"univar": x.dropna().to_numpy(dtype=float), "grupoA": None, "grupoB": None, "groups": None}
                return {"univar": np.array([], dtype=float), "grupoA": None, "grupoB": None, "groups": None}

        else:  # sim
            rng = np.random.default_rng()
            n = int(input.n())
            st = input.sim_tipo()
            if st == "normal":
                x = rng.normal(float(input.media1()), float(input.sd1()), n).astype(float)
                return {"univar": x, "grupoA": None, "grupoB": None, "groups": None}
            elif st == "dos_normales":
                x = rng.normal(float(input.media1()), float(input.sd1()), n).astype(float)
                y = rng.normal(float(input.media2()), float(input.sd2()), n).astype(float)
                return {"univar": np.concatenate([x, y]), "grupoA": x, "grupoB": y, "groups": None}
            elif st == "binomial":
                x = rng.binomial(1, float(input.p_bin()), n).astype(float)
                return {"univar": x, "grupoA": None, "grupoB": None, "groups": None}
            else:  # anova
                k = int(input.k_grupos())
                groups = {f"G{i+1}": rng.normal(float(input.media1()) + i*0.5, float(input.sd1()), n).astype(float)
                          for i in range(k)}
                allv = np.concatenate(list(groups.values()))
                return {"univar": allv, "grupoA": None, "grupoB": None, "groups": groups}

    # trigger de "Simular nueva muestra"
    @reactive.effect
    @reactive.event(input.simular)
    def _():
        # Forzamos invalidación
        datos.invalidate()

    # Cálculo de la prueba seleccionada
    @reactive.calc
    def resultado() -> TestResult:
        Z = datos()
        tipo = input.prueba()
        alpha = float(input.alpha())
        tails = input.colas()

        if tipo == "mean_1_t":
            return compute_one_mean(Z["univar"], float(input.mu0()), alpha, tails, usar_z=False)
        elif tipo == "mean_1_z":
            return compute_one_mean(Z["univar"], float(input.mu0()), alpha, tails, usar_z=True, sigma_conocida=float(input.sigma_conocida()))
        elif tipo == "mean_2_ind":
            return compute_two_means_indep(Z["grupoA"] if Z["grupoA"] is not None else np.array([]),
                                           Z["grupoB"] if Z["grupoB"] is not None else np.array([]),
                                           alpha, tails, float(input.delta0()), bool(input.welch()))
        elif tipo == "mean_pareada":
            if Z["grupoA"] is None or Z["grupoB"] is None:
                return TestResult("t pareada", f"μ_D = {float(input.mu_d0())}",
                                  {"bilateral": f"μ_D ≠ {float(input.mu_d0())}", "derecha": f"μ_D > {float(input.mu_d0())}", "izquierda": f"μ_D < {float(input.mu_d0())}"}[tails],
                                  np.nan, np.nan, None, alpha, "Se requieren dos vectores del mismo largo", {})
            nmin = min(Z["grupoA"].size, Z["grupoB"].size)
            return compute_paired_t(Z["grupoA"][:nmin], Z["grupoB"][:nmin], alpha, tails, float(input.mu_d0()))
        elif tipo == "prop_1":
            return compute_one_prop(Z["univar"], float(input.p0()), alpha, tails, input.prop1_metodo())
        elif tipo == "prop_2":
            if Z["grupoA"] is None or Z["grupoB"] is None:
                return TestResult("z para dos proporciones", f"(p₁ - p₂) = {float(input.deltap0())}",
                                  {"bilateral": f"(p₁ - p₂) ≠ {float(input.deltap0())}", "derecha": f"(p₁ - p₂) > {float(input.deltap0())}", "izquierda": f"(p₁ - p₂) < {float(input.deltap0())}"}[tails],
                                  np.nan, np.nan, None, alpha, "Se requieren dos vectores binarios", {})
            # Fuerza a 0/1
            x = np.where(Z["grupoA"] > 0.5, 1, 0)
            y = np.where(Z["grupoB"] > 0.5, 1, 0)
            return compute_two_props(x, y, alpha, tails, float(input.deltap0()))
        elif tipo == "var_1":
            return compute_one_variance(Z["univar"], float(input.sigma2_0()), alpha, tails)
        else:  # anova_1
            if Z["groups"] is None:
                return TestResult("ANOVA 1 factor (F)", "Todas las μ son iguales", "Al menos una μ difiere",
                                  np.nan, np.nan, None, alpha, "Se requieren ≥2 grupos", {})
            return compute_oneway_anova(Z["groups"], alpha)

    # Salida: resumen textual técnico
    @output
    @render.text
    def resumen():
        R = resultado()
        lineas = []
        lineas.append(f"Método: {R.metodo}")
        lineas.append(f"H0: {R.H0}")
        lineas.append(f"H1: {R.H1}")
        if R.gl is None:
            gls = "—"
        elif isinstance(R.gl, tuple):
            gls = f"({R.gl[0]:.0f}, {R.gl[1]:.0f})"
        else:
            gls = f"{R.gl:.0f}"
        lineas.append(f"Estadístico: {R.estadistico:.4f}" if R.estadistico == R.estadistico else "Estadístico: NA")
        lineas.append(f"gl: {gls}")
        lineas.append(f"p-valor: {R.pvalor:.6f}" if R.pvalor == R.pvalor else "p-valor: NA")
        lineas.append(f"α: {R.alpha}")
        lineas.append(f"Decisión: {R.decision}")
        # extras útiles
        if "IC_lo" in R.extra and "IC_hi" in R.extra and R.extra["IC_lo"] == R.extra["IC_lo"]:
            lineas.append(f"IC {(1-R.alpha)*100:.1f}% para μ: [{R.extra['IC_lo']:.4f}, {R.extra['IC_hi']:.4f}]")
        return "\n".join(lineas)

    # Gráfico de distribución nula
    @output
    @render.image
    def figura():
        R = resultado()
        # Inferir familia para la figura
        name = R.metodo
        df = None
        if "t " in name or name.startswith("Prueba t") or name.startswith("t "):
            df = R.gl if isinstance(R.gl, (int, float)) else (R.gl[1] if isinstance(R.gl, tuple) else None)
        fig = fig_null_distribution(name, R.estadistico, R.alpha, input.colas(), df=df)
        return {"src": fig_to_base64_png(fig), "alt": "Distribución nula con regiones críticas y estadístico observado."}

    # Vista de datos (primeras filas)
    @output
    @render.table
    def head_table():
        Z = datos()
        frames = []
        if Z["univar"] is not None and Z["univar"].size > 0:
            frames.append(pd.DataFrame({"valor": Z["univar"]}).head(10))
        if Z["grupoA"] is not None:
            frames.append(pd.DataFrame({"grupoA": Z["grupoA"]}).head(10))
        if Z["grupoB"] is not None:
            frames.append(pd.DataFrame({"grupoB": Z["grupoB"]}).head(10))
        if Z["groups"] is not None:
            # Mostrar tamaños por grupo
            sizes = {k: int(v.size) for k, v in Z["groups"].items()}
            frames.append(pd.DataFrame({"grupo": list(sizes.keys()), "n": list(sizes.values())}))
        if frames:
            return pd.concat(frames, axis=1)
        return pd.DataFrame()

    # Potencia puntual (aprox) para medias/proporciones
    @output
    @render.text
    def power_out():
        if not input.calc_power():
            return "Potencia: desactivada. Active el check para estimarla."
        tipo = input.prueba()
        alpha = float(input.alpha())
        delta = float(input.efecto())
        n = int(input.n_power())
        tails = input.colas()

        # Aproximaciones clásicas:
        # - Media 1 muestra (t ~ z) con σ ≈ 1: potencia usando NCP = δ * sqrt(n) (si δ es (μ1-μ0)/σ)
        # - Dos medias indep (Welch) con σ ≈ 1 igual en ambos: NCP = δ * sqrt(n/2)
        # - Proporción 1 muestra: δ interpretado como |p1 - p0|, usa z con var p0(1-p0)
        # Nota: Aproximaciones pedagógicas, no sustituyen un cálculo formal con no centrales exactas.

        def power_z_right(ncp: float, a: float):
            c = stats.norm.ppf(1 - a)
            return 1 - stats.norm.cdf(c - ncp)

        def power_z_left(ncp: float, a: float):
            c = stats.norm.ppf(a)
            return stats.norm.cdf(c - ncp)

        def power_z_two(ncp: float, a: float):
            c = stats.norm.ppf(1 - a/2)
            # bilateral: potencia = Pr(Z>c - ncp) + Pr(Z<-c - ncp)
            return (1 - stats.norm.cdf(c - ncp)) + stats.norm.cdf(-c - ncp)

        if tipo in ("mean_1_t", "mean_1_z"):
            ncp = delta * math.sqrt(n)  # σ≈1
            if tails == "derecha":
                pw = power_z_right(ncp, alpha)
            elif tails == "izquierda":
                pw = power_z_left(ncp, alpha)
            else:
                pw = power_z_two(ncp, alpha)
            return f"Potencia aprox. (Pr rechazar H0 | δ={delta}, n={n}): {pw:.3f} (modelo z con σ≈1)"

        if tipo == "mean_2_ind":
            ncp = delta * math.sqrt(n/2)  # σ≈1 por grupo
            if tails == "derecha":
                pw = power_z_right(ncp, alpha)
            elif tails == "izquierda":
                pw = power_z_left(ncp, alpha)
            else:
                pw = power_z_two(ncp, alpha)
            return f"Potencia aprox. (dos medias indep., δ={delta}, n={n} por grupo): {pw:.3f}"

        if tipo == "prop_1":
            p0 = float(input.p0())
            # Interpretar δ como (p1 - p0); var bajo H0 = p0(1-p0)
            se = math.sqrt(p0*(1-p0)/n) if 0 < p0 < 1 else np.nan
            ncp = (delta) / se if se and se > 0 else np.nan
            if ncp == ncp:
                if tails == "derecha":
                    pw = power_z_right(ncp, alpha)
                elif tails == "izquierda":
                    pw = power_z_left(ncp, alpha)
                else:
                    pw = power_z_two(ncp, alpha)
                return f"Potencia aprox. (proporción 1 muestra, δ={delta}, n={n}): {pw:.3f}"
            return "Potencia: no calculable (revise p0 y n)."

        if tipo == "prop_2":
            # δ ≈ (p1 - p2) y se_pool ≈ sqrt(p(1-p)*(1/n + 1/n)), p≈0.5 para worst-case
            p_pool = 0.5
            se = math.sqrt(p_pool*(1-p_pool)*(2/n))
            ncp = delta / se if se > 0 else np.nan
            if ncp == ncp:
                if tails == "derecha":
                    pw = power_z_right(ncp, alpha)
                elif tails == "izquierda":
                    pw = power_z_left(ncp, alpha)
                else:
                    pw = power_z_two(ncp, alpha)
                return f"Potencia aprox. (dos proporciones, δ={delta}, n={n} por grupo): {pw:.3f}"
            return "Potencia: no calculable (revise parámetros)."

        return "Potencia: no implementada para esta prueba."

    # Botón recalcular para invalidar cómputos
    @reactive.effect
    @reactive.event(input.recalcular)
    def _recalc():
        resultado.invalidate()

app = App(app_ui, server)
