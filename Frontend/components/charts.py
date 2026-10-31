"""Constructores puros de gráficos (Altair) para la página de verificación.

No llaman a Streamlit: reciben listas de similitudes y devuelven objetos Altair, de modo
que se pueden probar con `chart.to_dict()`.

Decisiones de diseño (guía dataviz):
- Una entidad, un color: "genuina" = azul y "falsificación hábil" = naranja en ambos
  gráficos (primeras dos ranuras categóricas de la paleta validada; par adyacente con
  buena separación para daltonismo).
- Marcas finas: curva de 2 px sobre un área translúcida; las dos clases se solapan, por
  eso el área es transparente en lugar de apilada.
- Umbral y resultado en tinta neutra (gris medio legible en tema claro y oscuro), con
  etiqueta directa y distinto trazo (umbral discontinuo, resultado continuo), de modo que
  la identidad no depende solo del color.
- Etiquetas directas en las marcas + leyenda; la identidad nunca va solo en color.
"""

import altair as alt
import pandas as pd

# Paleta de referencia (ranuras 1 y 2, modo claro).
COLOR_GENUINA = "#2a78d6"
COLOR_FALSIFICADA = "#eb6834"
# Tinta neutra para umbral/resultado/etiquetas: contraste ~4:1 sobre fondo claro y oscuro.
COLOR_TINTA = "#7d7c78"

NOMBRE_GENUINA = "Firmas genuinas"
NOMBRE_FALSIFICADA = "Falsificaciones hábiles"


def is_genuine(similitud: float, threshold: float) -> bool:
    """Veredicto para un umbral dado: similitud >= umbral => genuina."""
    return similitud >= threshold


def error_rates(genuine, skilled, threshold):
    """Devuelve (FAR, FRR) para un umbral de similitud.

    FAR: fracción de falsificaciones hábiles con similitud >= umbral (se aceptarían).
    FRR: fracción de firmas genuinas con similitud < umbral (se rechazarían).
    """
    if len(genuine) == 0 or len(skilled) == 0:
        raise ValueError("Se necesitan puntajes genuinos y de falsificaciones hábiles")
    far = sum(1 for s in skilled if s >= threshold) / len(skilled)
    frr = sum(1 for g in genuine if g < threshold) / len(genuine)
    return far, frr


def format_es(value, decimals=3):
    """Formatea un número con coma decimal (convención en español)."""
    return f"{value:.{decimals}f}".replace(".", ",")


def _lados(valor, otro):
    """Alineación de dos etiquetas vecinas para que no se superpongan.

    Devuelve ((align, dx) para `valor`, (align, dx) para `otro`): la etiqueta de `valor`
    va hacia el lado libre (y hacia dentro si está cerca del borde del gráfico).
    """
    derecha = valor >= otro
    if valor > 0.85:
        derecha = False
    elif valor < 0.15:
        derecha = True
    if derecha:
        return ("left", 5), ("right", -5)
    return ("right", -5), ("left", 5)


def _escala_colores():
    return alt.Scale(
        domain=[NOMBRE_GENUINA, NOMBRE_FALSIFICADA],
        range=[COLOR_GENUINA, COLOR_FALSIFICADA],
    )


def distribution_chart(genuine, skilled, threshold, result=None, height=280):
    """Distribuciones de similitud (densidad) de genuinas vs falsificaciones hábiles.

    Marca el umbral elegido (línea discontinua) y, si se indica, el resultado actual
    (línea continua). Eje X fijo en [0, 1].
    """
    df = pd.DataFrame(
        [{"Clase": NOMBRE_GENUINA, "similitud": float(s)} for s in genuine]
        + [{"Clase": NOMBRE_FALSIFICADA, "similitud": float(s)} for s in skilled]
    )
    x = alt.X(
        "similitud:Q",
        title="Similitud (0 = distintas, 1 = idénticas)",
        scale=alt.Scale(domain=[0, 1]),
    )
    color = alt.Color(
        "Clase:N",
        scale=_escala_colores(),
        legend=alt.Legend(title=None, orient="top"),
    )
    y = alt.Y(
        "densidad:Q",
        title="Densidad de pares",
        axis=alt.Axis(labels=False, ticks=False, grid=False),
    )
    base = alt.Chart(df).transform_density(
        "similitud",
        groupby=["Clase"],
        as_=["similitud", "densidad"],
        extent=[0, 1],
        steps=200,
    )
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

    umbral = pd.DataFrame({"x": [threshold], "etiqueta": [f"Umbral {format_es(threshold)}"]})
    if result is not None:
        (al_res, dx_res), (al_umb, dx_umb) = _lados(result, threshold)
    else:
        al_umb, dx_umb = ("left", 5) if threshold <= 0.85 else ("right", -5)

    xr = alt.X("x:Q", scale=alt.Scale(domain=[0, 1]))
    capas = [
        area,
        linea,
        alt.Chart(umbral)
        .mark_rule(color=COLOR_TINTA, strokeWidth=2, strokeDash=[6, 4])
        .encode(x=xr),
        alt.Chart(umbral)
        .mark_text(align=al_umb, dx=dx_umb, baseline="top", color=COLOR_TINTA, fontSize=12)
        .encode(x=xr, y=alt.value(4), text="etiqueta:N"),
    ]
    if result is not None:
        resultado = pd.DataFrame(
            {"x": [result], "etiqueta": [f"Resultado {format_es(result)}"]}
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


def gauge_chart(similarity, threshold, height=90):
    """Barra horizontal 0..1 con dos zonas de decisión, marca de umbral y de resultado."""
    zonas = pd.DataFrame(
        [
            {"x0": 0.0, "x1": float(threshold), "zona": "Falsificada"},
            {"x0": float(threshold), "x1": 1.0, "zona": "Genuina"},
        ]
    )
    zonas["centro"] = (zonas["x0"] + zonas["x1"]) / 2
    escala = alt.Scale(domain=["Falsificada", "Genuina"], range=[COLOR_FALSIFICADA, COLOR_GENUINA])
    eje_x = alt.Scale(domain=[0, 1], nice=False)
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
    zonas_texto = zonas[(zonas["x1"] - zonas["x0"]) >= 0.14]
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

    (al_res, dx_res), (al_umb, dx_umb) = _lados(similarity, threshold)
    umbral = pd.DataFrame({"x": [threshold], "etiqueta": [f"Umbral {format_es(threshold)}"]})
    resultado = pd.DataFrame(
        {"x": [similarity], "etiqueta": [f"Resultado {format_es(similarity)}"]}
    )
    xr = alt.X("x:Q", scale=eje_x)
    capas += [
        alt.Chart(umbral)
        .mark_rule(color=COLOR_TINTA, strokeWidth=2, strokeDash=[5, 3])
        .encode(x=xr, y=alt.value(y0 - 4), y2=alt.value(y1)),
        alt.Chart(umbral)
        .mark_text(align=al_umb, dx=dx_umb, baseline="top", color=COLOR_TINTA, fontSize=12)
        .encode(x=xr, y=alt.value(2), text="etiqueta:N"),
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
        f"Con umbral {format_es(threshold)}: se aceptarían el {format_es(far * 100, 1)} % "
        f"de las falsificaciones hábiles y se rechazarían el {format_es(frr * 100, 1)} % "
        "de las firmas genuinas (validación cruzada del Exp 9a)."
    )
