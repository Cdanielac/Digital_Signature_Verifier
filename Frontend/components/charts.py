"""Constructores puros de gráficos (Altair) para la página de verificación.

No llaman a Streamlit: reciben listas de similitudes (Exp 8, escala 0-1) y devuelven
objetos Altair, de modo que se pueden probar con `chart.to_dict()`.

El dominio de los ejes sale de los datos de referencia (redondeado hacia afuera a múltiplos
de 0.05) ampliado para contener umbral y resultado.

Decisiones de diseño (guía dataviz):
- Una entidad, un color: "genuina" = verde azulado (acento Siamesa) y "falsificación
  hábil" = naranja quemado en ambos gráficos; par con buena separación para daltonismo
  (además la identidad va rotulada, no depende solo del color).
- Marcas finas: curva de 2 px sobre un área translúcida; las dos clases se solapan, por
  eso el área es transparente en lugar de apilada.
- Umbral y resultado en tinta neutra (gris medio legible en tema claro y oscuro), con
  etiqueta directa y distinto trazo (umbral discontinuo, resultado continuo), de modo que
  la identidad no depende solo del color.
- Etiquetas directas en las marcas + leyenda; la identidad nunca va solo en color.
"""

import math

import altair as alt
import numpy as np
import pandas as pd

# Paleta de la identidad Siamesa (acento y naranja quemado), sobre fondo claro.
COLOR_GENUINA = "#0E8C7F"
COLOR_FALSIFICADA = "#C2410C"
# Tinta para umbral/resultado/etiquetas: gris azulado, contraste 7:1 sobre #F5F6F8.
COLOR_TINTA = "#4A5568"
# Zona de duda: ámbar translúcido; además va rotulada ("Zona de duda"), no depende del color.
COLOR_DUDA = "#e0a800"
NOMBRE_ZONA = "Zona de duda"

NOMBRE_GENUINA = "Firmas genuinas"
NOMBRE_FALSIFICADA = "Falsificaciones hábiles"
TITULO_EJE = "Similitud (más alto = más compatible)"


def is_genuine(similitud: float, threshold: float) -> bool:
    """Veredicto para un umbral dado: similitud >= umbral => genuina."""
    return similitud >= threshold


def error_rates(genuine, skilled, threshold):
    """Devuelve (FAR, FRR) para un umbral de similitud.

    FAR: fracción de falsificaciones hábiles con similitud >= umbral (se aceptarían).
    FRR: fracción de firmas genuinas con similitud < umbral (se rechazarían).
    """
    if len(genuine) == 0 or len(skilled) == 0:
        raise ValueError("Se necesitan similituds genuinos y de falsificaciones hábiles")
    far = sum(1 for s in skilled if s >= threshold) / len(skilled)
    frr = sum(1 for g in genuine if g < threshold) / len(genuine)
    return far, frr


def format_es(value, decimals=3):
    """Formatea un número con coma decimal (convención en español)."""
    return f"{value:.{decimals}f}".replace(".", ",")


PASO_DOMINIO = 0.05


def _afuera(lo, hi):
    """Redondea hacia afuera a múltiplos de 0.05, garantizando un rango no degenerado."""
    lo = round(math.floor(lo / PASO_DOMINIO + 1e-9) * PASO_DOMINIO, 2)
    hi = round(math.ceil(hi / PASO_DOMINIO - 1e-9) * PASO_DOMINIO, 2)
    return (lo, hi) if hi > lo else (lo, round(lo + PASO_DOMINIO, 2))


def score_domain(genuine, skilled, extra=()):
    """Dominio (mín, máx) de los ejes: datos + valores extra (umbral, resultado), a múltiplos de 0.05."""
    values = [float(v) for v in list(genuine) + list(skilled) + list(extra) if v is not None]
    if not values:
        raise ValueError("No hay valores para calcular el dominio")
    return _afuera(min(values), max(values))


def _lados(valor, otro, domain):
    """Alineación de dos etiquetas vecinas para que no se superpongan.

    Devuelve ((align, dx) para `valor`, (align, dx) para `otro`): la etiqueta de `valor`
    va hacia el lado libre (y hacia dentro si está cerca del borde del gráfico).
    """
    lo, hi = domain
    frac = (valor - lo) / (hi - lo)
    derecha = valor >= otro
    if frac > 0.85:
        derecha = False
    elif frac < 0.15:
        derecha = True
    if derecha:
        return ("left", 5), ("right", -5)
    return ("right", -5), ("left", 5)


def _escala_colores():
    return alt.Scale(
        domain=[NOMBRE_GENUINA, NOMBRE_FALSIFICADA],
        range=[COLOR_GENUINA, COLOR_FALSIFICADA],
    )


def _capas_zona(zone, dominio, y_etiqueta, y0=None, y1=None):
    """Banda ámbar de la zona de duda con su rótulo centrado (y bordes discontinuos)."""
    lo, hi = float(zone[0]), float(zone[1])
    df = pd.DataFrame(
        {"x0": [lo], "x1": [hi], "centro": [(lo + hi) / 2], "etiqueta": [NOMBRE_ZONA],
         "rango": [f"[{format_es(lo, 3)}; {format_es(hi, 3)})"]}
    )
    eje = alt.Scale(domain=dominio, nice=False)
    kw = {} if y0 is None else {"y": alt.value(y0), "y2": alt.value(y1)}
    banda = (
        alt.Chart(df)
        .mark_rect(color=COLOR_DUDA, opacity=0.25)
        .encode(
            x=alt.X("x0:Q", scale=eje), x2="x1:Q",
            tooltip=[alt.Tooltip("etiqueta:N", title="Zona"), alt.Tooltip("rango:N", title="Similitud")],
            **kw,
        )
    )
    rotulo = (
        alt.Chart(df)
        .mark_text(color=COLOR_TINTA, fontSize=12, fontWeight="bold", baseline="top")
        .encode(x=alt.X("centro:Q", scale=eje), y=alt.value(y_etiqueta), text="etiqueta:N")
    )
    return [banda, rotulo]


def _bandwidth(values):
    """Ancho de banda de Scott/Silverman (la misma regla que usa Vega)."""
    n = len(values)
    sd = float(np.std(values, ddof=1)) if n > 1 else 0.0
    q1, q3 = np.percentile(values, [25, 75])
    spread = min(sd, (q3 - q1) / 1.34) or sd or abs(float(values[0])) or 1.0
    return 1.06 * spread * n ** -0.2


def density_curves(genuine, skilled, domain, steps=200):
    """Densidad gaussiana (KDE) de cada clase evaluada en `steps` puntos de `domain`.

    Se calcula en Python para que el navegador solo dibuje: con transform_density de Vega
    las curvas a veces quedaban en blanco al relanzar la página.
    """
    xs = np.linspace(float(domain[0]), float(domain[1]), steps)
    filas = []
    for nombre, valores in ((NOMBRE_GENUINA, genuine), (NOMBRE_FALSIFICADA, skilled)):
        v = np.asarray(valores, dtype=float)
        if v.size == 0:
            raise ValueError("Se necesitan similitudes de ambas clases para la densidad")
        h = _bandwidth(v)
        z = (xs[:, None] - v[None, :]) / h
        dens = np.exp(-0.5 * z**2).sum(axis=1) / (v.size * h * math.sqrt(2 * math.pi))
        filas.append(pd.DataFrame({"Clase": nombre, "similitud": xs, "densidad": dens}))
    return pd.concat(filas, ignore_index=True)


def distribution_chart(genuine, skilled, threshold, result=None, height=280, zone=None, legend=True):
    """Distribuciones de similitud (densidad) de genuinas vs falsificaciones hábiles.

    Marca el umbral elegido (línea discontinua) y, si se indica, el resultado actual
    (línea continua). El eje X toma su dominio de los datos. Con `zone` = (lo, hi) se
    sombrea la zona de duda (rotulada) y se omite la línea de umbral, que ya no decide.
    Con `legend=False` se omite la leyenda del gráfico (la página la dibuja en HTML).
    """
    dominio = list(score_domain(genuine, skilled, extra=(threshold, result)))
    x = alt.X("similitud:Q", title=TITULO_EJE, scale=alt.Scale(domain=dominio, nice=False))
    color = alt.Color(
        "Clase:N",
        scale=_escala_colores(),
        legend=alt.Legend(title=None, orient="top") if legend else None,
    )
    y = alt.Y(
        "densidad:Q",
        title="Densidad de pares",
        axis=alt.Axis(labels=False, ticks=False, grid=False),
        # Sin apilar: cada área muestra solo su clase (apilada, la de arriba sumaba ambas).
        stack=None,
    )
    base = alt.Chart(density_curves(genuine, skilled, dominio))
    area = base.mark_area(opacity=0.3).encode(x=x, y=y, color=color)
    linea = base.mark_line(strokeWidth=2).encode(
        x=x,
        y=y,
        color=color,
        tooltip=[
            alt.Tooltip("Clase:N"),
            alt.Tooltip("similitud:Q", title="Similitud", format=".3f"),
        ],
    )

    umbral = pd.DataFrame({"x": [threshold], "etiqueta": [f"Umbral {format_es(threshold, 3)}"]})
    if result is not None:
        (al_res, dx_res), (al_umb, dx_umb) = _lados(result, threshold, dominio)
    else:
        frac = (threshold - dominio[0]) / (dominio[1] - dominio[0])
        al_umb, dx_umb = ("left", 5) if frac <= 0.85 else ("right", -5)

    xr = alt.X("x:Q", scale=alt.Scale(domain=dominio, nice=False))
    capas = [area, linea]
    if zone is not None:
        capas = _capas_zona(zone, dominio, y_etiqueta=4) + capas
    else:
        capas += [
            alt.Chart(umbral)
            .mark_rule(color=COLOR_TINTA, strokeWidth=2, strokeDash=[6, 4])
            .encode(x=xr),
            alt.Chart(umbral)
            .mark_text(align=al_umb, dx=dx_umb, baseline="top", color=COLOR_TINTA, fontSize=12)
            .encode(x=xr, y=alt.value(4), text="etiqueta:N"),
        ]
    if result is not None:
        resultado = pd.DataFrame(
            {"x": [result], "etiqueta": [f"Resultado {format_es(result, 3)}"]}
        )
        capas.append(
            alt.Chart(resultado).mark_rule(color=COLOR_TINTA, strokeWidth=3).encode(x=xr)
        )
        capas.append(
            alt.Chart(resultado)
            .mark_text(
                align=al_res, dx=dx_res, baseline="top", color=COLOR_TINTA, fontSize=12,
                fontWeight="bold",
            )
            .encode(x=xr, y=alt.value(22), text="etiqueta:N")
        )
    return alt.layer(*capas).properties(height=height)


def gauge_chart(similitud, threshold, domain=None, height=90, zone=None):
    """Barra horizontal con dos zonas de decisión, marca de umbral y de resultado.

    `domain` es el rango del eje en unidades de similitud; si no se indica, abarca umbral y
    resultado con un margen. Con `zone` = (lo, hi) la barra tiene tres tramos (falsificada,
    zona de duda rotulada, genuina) y se omite la marca de umbral, que ya no decide.
    """
    if domain is None:
        domain = score_domain([], [], extra=(similitud, threshold, threshold - 0.2, threshold + 0.2))
    lo, hi = float(domain[0]), float(domain[1])
    dominio = [lo, hi]
    corte = min(max(float(threshold), lo), hi)
    if zone is not None:
        zlo = min(max(float(zone[0]), lo), hi)
        zhi = min(max(float(zone[1]), lo), hi)
        zonas = pd.DataFrame(
            [
                {"x0": lo, "x1": zlo, "zona": "Falsificada"},
                {"x0": zlo, "x1": zhi, "zona": NOMBRE_ZONA},
                {"x0": zhi, "x1": hi, "zona": "Genuina"},
            ]
        )
        escala = alt.Scale(
            domain=["Falsificada", NOMBRE_ZONA, "Genuina"],
            range=[COLOR_FALSIFICADA, COLOR_DUDA, COLOR_GENUINA],
        )
    else:
        zonas = pd.DataFrame(
            [
                {"x0": lo, "x1": corte, "zona": "Falsificada"},
                {"x0": corte, "x1": hi, "zona": "Genuina"},
            ]
        )
        escala = alt.Scale(domain=["Falsificada", "Genuina"], range=[COLOR_FALSIFICADA, COLOR_GENUINA])
    zonas["centro"] = (zonas["x0"] + zonas["x1"]) / 2
    eje_x = alt.Scale(domain=dominio, nice=False)
    y0, y1 = 34, height - 30  # banda de la barra (px); arriba quedan las etiquetas

    barra = (
        alt.Chart(zonas)
        .mark_rect(opacity=0.35)
        .encode(
            x=alt.X("x0:Q", scale=eje_x, title="Similitud"),
            x2="x1:Q",
            y=alt.value(y0),
            y2=alt.value(y1),
            color=alt.Color("zona:N", scale=escala, legend=None),
            tooltip=[alt.Tooltip("zona:N", title="Zona")],
        )
    )
    capas = [barra]
    # Etiqueta de zona solo si la zona es lo bastante ancha para contenerla.
    zonas_texto = zonas[(zonas["x1"] - zonas["x0"]) >= 0.14 * (hi - lo)]
    if zone is not None:  # la zona se rotula siempre, arriba de la barra
        zonas_texto = zonas_texto[zonas_texto["zona"] != NOMBRE_ZONA]
        capas += _capas_zona(zone, dominio, y_etiqueta=2)[1:]
    if len(zonas_texto):
        capas.append(
            alt.Chart(zonas_texto)
            .mark_text(color=COLOR_TINTA, fontSize=12, fontWeight="bold", baseline="middle")
            .encode(
                x=alt.X("centro:Q", scale=eje_x),
                y=alt.value((y0 + y1) / 2),
                text="zona:N",
            )
        )

    (al_res, dx_res), (al_umb, dx_umb) = _lados(similitud, threshold, dominio)
    umbral = pd.DataFrame({"x": [threshold], "etiqueta": [f"Umbral {format_es(threshold, 3)}"]})
    resultado = pd.DataFrame(
        {"x": [similitud], "etiqueta": [f"Resultado {format_es(similitud, 3)}"]}
    )
    xr = alt.X("x:Q", scale=eje_x)
    if zone is None:
        capas += [
            alt.Chart(umbral)
            .mark_rule(color=COLOR_TINTA, strokeWidth=2, strokeDash=[5, 3])
            .encode(x=xr, y=alt.value(y0 - 4), y2=alt.value(y1)),
            alt.Chart(umbral)
            .mark_text(align=al_umb, dx=dx_umb, baseline="top", color=COLOR_TINTA, fontSize=12)
            .encode(x=xr, y=alt.value(2), text="etiqueta:N"),
        ]
    capas += [
        alt.Chart(resultado)
        .mark_point(shape="triangle-down", filled=True, size=150, color=COLOR_TINTA)
        .encode(x=xr, y=alt.value(y0 - 7)),
        alt.Chart(resultado)
        .mark_text(
            align=al_res, dx=dx_res, baseline="top", color=COLOR_TINTA, fontSize=12,
            fontWeight="bold",
        )
        .encode(x=xr, y=alt.value(16), text="etiqueta:N"),
    ]
    return alt.layer(*capas).properties(height=height)


def error_rates_text(far, frr, threshold):
    """Frase con FAR/FRR (en %) para el umbral elegido, con su origen."""
    return (
        f"Con umbral {format_es(threshold, 3)}: se aceptarían el {format_es(far * 100, 1)} % "
        f"de las falsificaciones hábiles y se rechazarían el {format_es(frr * 100, 1)} % "
        "de las firmas genuinas (validación cruzada del Exp 8)."
    )
