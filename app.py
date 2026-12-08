# =====================================================================
# PROYECTO INTEGRADOR U4 - Análisis y Exploración de Datos (INC-2505)
# Optimización Inferencial del Rendimiento Agrícola y Control de Riego
# =====================================================================
import duckdb
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

st.set_page_config(page_title="PI-U4 Rendimiento Agrícola", layout="wide")


# =====================================================================
# HITO 1: CARGA Y PREPARACIÓN DE TELEMETRÍA AGROINDUSTRIAL (DuckDB)
# =====================================================================
@st.cache_data
def generar_datos():
    con = duckdb.connect(database=":memory:")

    # Paso 1.1: semilla fija para que los datos salgan iguales en todas las PCs
    con.execute("SELECT setseed(0.42);")

    # Paso 1.2: tabla de N = 100 parcelas.
    # Primero se generan las variables (subconsulta "base") y DESPUÉS se
    # calcula el rendimiento con esas MISMAS columnas. Si se volviera a
    # llamar random() dentro de la fórmula, el rendimiento no dependería
    # de los datos de la tabla.
    con.execute("""
    CREATE TABLE parcelas AS
    WITH base AS (
        SELECT
            parcela_id,
            ROUND(100.0 + random() * 200.0, 2) AS volumen_riego,     -- 100 a 300 m³/ha
            ROUND(50.0 + random() * 100.0, 2)  AS fertilizante_kg,   -- 50 a 150 kg/ha
            CASE WHEN random() < 0.50
                 THEN 'Tratamiento_A' ELSE 'Tratamiento_B'
            END                                AS tipo_tratamiento,
            ROUND(18.0 + random() * 14.0, 2)   AS temperatura_c      -- 18 a 32 °C (solo para el heatmap)
        FROM generate_series(1, 100) AS t(parcela_id)
    )
    SELECT
        *,
        -- Rendimiento = 5.0 + 0.035*riego + 0.020*fertilizante + efecto + ruido
        ROUND(
            5.0
            + 0.035 * volumen_riego
            + 0.020 * fertilizante_kg
            + CASE WHEN tipo_tratamiento = 'Tratamiento_B' THEN 1.8 ELSE 0.0 END
            + (random() * 1.6 - 0.8), 2
        ) AS rendimiento_ton
    FROM base;
    """)

    # Paso 1.3: limpieza y extracción SQL antes de pasar a Python
    df = con.execute("""
        SELECT parcela_id, volumen_riego, fertilizante_kg, temperatura_c,
               tipo_tratamiento, rendimiento_ton
        FROM parcelas
        WHERE volumen_riego IS NOT NULL
          AND fertilizante_kg IS NOT NULL
          AND rendimiento_ton IS NOT NULL
        ORDER BY parcela_id
    """).df()
    con.close()
    return df


df_total = generar_datos()

# =====================================================================
# CONTROLES INTERACTIVOS (barra lateral)
# =====================================================================
st.sidebar.header("Filtros")
tratamientos = st.sidebar.multiselect(
    "Tipo de tratamiento",
    options=["Tratamiento_A", "Tratamiento_B"],
    default=["Tratamiento_A", "Tratamiento_B"],
)
rango_riego = st.sidebar.slider(
    "Volumen de riego (m³/ha)",
    min_value=100.0, max_value=300.0, value=(100.0, 300.0), step=5.0,
)

df = df_total[
    df_total["tipo_tratamiento"].isin(tratamientos)
    & df_total["volumen_riego"].between(*rango_riego)
]

st.title("🌱 Optimización Inferencial del Rendimiento Agrícola")
st.caption("PI-U4 · Análisis y Exploración de Datos (INC-2505) · Subtemas 4.2, 4.3 y Unidad 6")

if len(df) < 10:
    st.warning("Con estos filtros quedan menos de 10 parcelas. Amplía los filtros para poder ajustar el modelo.")
    st.stop()

# =====================================================================
# HITO 2: REGRESIÓN LINEAL Y CORRELACIÓN (Subtema 4.2)
# =====================================================================
# Paso 2.1: correlación de Pearson
variables = ["volumen_riego", "fertilizante_kg", "temperatura_c", "rendimiento_ton"]
matriz_corr = df[variables].corr(method="pearson")

# Paso 2.2: modelo OLS  Rendimiento = B0 + B1*Riego + B2*Fertilizante + e
X = sm.add_constant(df[["volumen_riego", "fertilizante_kg"]])
Y = df["rendimiento_ton"]
modelo = sm.OLS(Y, X).fit()

# Paso 2.3: métricas
r2_ajustado = modelo.rsquared_adj
rmse = np.sqrt(mean_squared_error(Y, modelo.fittedvalues))
residuos = modelo.resid

# =====================================================================
# HITO 3: INFERENCIA ESTADÍSTICA DE TRATAMIENTOS (Subtema 4.3)
# =====================================================================
# H0: μB - μA = 0   vs   H1: μB - μA > 0
grupo_a = df.loc[df["tipo_tratamiento"] == "Tratamiento_A", "rendimiento_ton"]
grupo_b = df.loc[df["tipo_tratamiento"] == "Tratamiento_B", "rendimiento_ton"]
alfa = 0.05
hay_prueba = len(grupo_a) >= 2 and len(grupo_b) >= 2

if hay_prueba:
    # Paso 3.2: t-Student de dos muestras independientes (cola derecha)
    t_stat, p_valor = stats.ttest_ind(grupo_b, grupo_a, equal_var=True, alternative="greater")

    # Intervalo de confianza al 95% para la diferencia de medias (varianza combinada)
    n_a, n_b = len(grupo_a), len(grupo_b)
    diferencia = grupo_b.mean() - grupo_a.mean()
    var_comb = ((n_a - 1) * grupo_a.var() + (n_b - 1) * grupo_b.var()) / (n_a + n_b - 2)
    error_est = np.sqrt(var_comb * (1 / n_a + 1 / n_b))
    t_critico = stats.t.ppf(0.975, n_a + n_b - 2)
    ic_inf = diferencia - t_critico * error_est
    ic_sup = diferencia + t_critico * error_est

# =====================================================================
# FASE 5: TARJETAS KPI
# =====================================================================
k1, k2, k3 = st.columns(3)
k1.metric("Rendimiento promedio global", f"{df['rendimiento_ton'].mean():.2f} t/ha")
k2.metric("R² ajustado del modelo", f"{r2_ajustado * 100:.2f} %")
k3.metric("P-valor prueba t (B > A)", f"{p_valor:.2e}" if hay_prueba else "N/D")

# =====================================================================
# FASE 4: LAS 4 GRÁFICAS EN CUADRÍCULA 2x2
# =====================================================================
fila1 = st.columns(2)
fila2 = st.columns(2)

# Gráfica 1: Heatmap de correlación de Pearson
with fila1[0]:
    fig, ax = plt.subplots(figsize=(6, 4.5))
    sns.heatmap(matriz_corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
    ax.set_title("1. Mapa de calor de correlación (Pearson)")
    st.pyplot(fig)
    plt.close(fig)

# Gráfica 2: Dispersión Riego vs Rendimiento con recta OLS y banda de confianza
with fila1[1]:
    fig, ax = plt.subplots(figsize=(6, 4.5))
    sns.regplot(data=df, x="volumen_riego", y="rendimiento_ton", ci=95,
                scatter_kws={"alpha": 0.7}, line_kws={"color": "red"}, ax=ax)
    ax.set_title("2. Riego vs rendimiento con ajuste OLS (IC 95%)")
    ax.set_xlabel("Volumen de riego (m³/ha)")
    ax.set_ylabel("Rendimiento (t/ha)")
    st.pyplot(fig)
    plt.close(fig)

# Gráfica 3: Boxplot comparativo de tratamientos con media
with fila2[0]:
    fig, ax = plt.subplots(figsize=(6, 4.5))
    sns.boxplot(data=df, x="tipo_tratamiento", y="rendimiento_ton",
                order=[t for t in ["Tratamiento_A", "Tratamiento_B"] if t in tratamientos],
                showmeans=True,
                meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "black"},
                ax=ax)
    ax.set_title("3. Rendimiento por tratamiento (◆ = media)")
    ax.set_xlabel("Tipo de tratamiento")
    ax.set_ylabel("Rendimiento (t/ha)")
    st.pyplot(fig)
    plt.close(fig)

# Gráfica 4: Histograma de residuos con curva normal
with fila2[1]:
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.hist(residuos, bins=15, density=True, alpha=0.7, edgecolor="black", label="Residuos")
    x = np.linspace(residuos.min(), residuos.max(), 200)
    ax.plot(x, stats.norm.pdf(x, residuos.mean(), residuos.std()), "r-", lw=2, label="Curva normal")
    ax.set_title("4. Histograma de residuos del modelo")
    ax.set_xlabel("Residuo (y − ŷ)")
    ax.set_ylabel("Densidad")
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)

# =====================================================================
# RESULTADOS E INTERPRETACIÓN
# =====================================================================
st.header("Resultados")

st.subheader("Hito 2 · Regresión lineal múltiple (OLS)")
b0, b1, b2 = modelo.params
st.latex(rf"\hat{{Rendimiento}} = {b0:.3f} + {b1:.4f}\,(Riego) + {b2:.4f}\,(Fertilizante)")
col_a, col_b = st.columns(2)
with col_a:
    st.write("**Correlación con el rendimiento (r):**")
    st.dataframe(matriz_corr["rendimiento_ton"].drop("rendimiento_ton").round(4))
with col_b:
    st.write("**Coeficientes y p-valores:**")
    st.dataframe(pd.DataFrame({"coeficiente": modelo.params, "p-valor": modelo.pvalues}).round(4))
st.write(
    f"El modelo explica el **{r2_ajustado * 100:.2f} %** de la variabilidad del rendimiento "
    f"(R² ajustado) con un RMSE de **{rmse:.3f} t/ha**."
)
with st.expander("Ver resumen completo de statsmodels"):
    st.text(modelo.summary().as_text())

st.subheader("Hito 3 · Prueba t de Student (Tratamiento B vs A)")
if hay_prueba:
    st.write(f"Media A = **{grupo_a.mean():.2f} t/ha** (n = {n_a}) · Media B = **{grupo_b.mean():.2f} t/ha** (n = {n_b})")
    st.write(f"Diferencia μB − μA = **{diferencia:.2f} t/ha**, IC 95%: [{ic_inf:.2f}, {ic_sup:.2f}]")
    st.write(f"t = {t_stat:.3f}, p-valor = {p_valor:.2e}, α = {alfa}")
    if p_valor < alfa:
        st.success("Se rechaza H₀: el Tratamiento B incrementa significativamente el rendimiento. Conviene adoptarlo.")
    else:
        st.info("No se rechaza H₀: no hay evidencia suficiente de que el Tratamiento B incremente el rendimiento.")
else:
    st.info("Selecciona ambos tratamientos para ejecutar la prueba de hipótesis.")

with st.expander("Ver datos de las parcelas"):
    st.dataframe(df, width="stretch")
