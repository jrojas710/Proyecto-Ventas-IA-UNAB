# app.py
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns

# Configuración de página
st.set_page_config(page_title="Predicción de Ventas", layout="wide")

# Título
st.title("📊 Pipeline de Inteligencia Artificial - Predicción de Ventas")
st.markdown("**Proyecto 2do Corte - Ingeniería de Sistemas UNAB**")
st.markdown("---")

# Sidebar
st.sidebar.header("1. Carga de Datos")

uploaded_file = st.sidebar.file_uploader(
    "Sube tu archivo CSV de ventas",
    type=["csv"]
)

# Si se sube archivo
if uploaded_file is not None:

    # Leer dataset
    df = pd.read_csv(uploaded_file)

    st.subheader("📁 Vista Previa del Dataset Original")
    st.write(df.head())

    # Mostrar información básica
    st.subheader("📌 Información General")
    st.write("Dimensiones del dataset:", df.shape)

    # Mostrar nulos
    st.subheader("⚠️ Valores Nulos por Columna")
    st.write(df.isna().sum())

    # ==========================
    # PREPROCESAMIENTO
    # ==========================

    st.sidebar.header("2. Preprocesamiento")

    if st.sidebar.button("Limpiar Datos"):

        with st.spinner("Limpiando datos y codificando variables..."):

            # Copia del dataframe
            df_clean = df.copy()

            # --------------------------
            # LIMPIEZA DE NULOS
            # --------------------------

            # Variables numéricas
            num_cols = df_clean.select_dtypes(include=['number']).columns

            for col in num_cols:
                df_clean[col] = df_clean[col].fillna(
                    df_clean[col].mean()
                )

            # Variables categóricas
            cat_cols = df_clean.select_dtypes(include=['object']).columns

            for col in cat_cols:
                df_clean[col] = df_clean[col].fillna(
                    df_clean[col].mode()[0]
                )

            # --------------------------
            # LABEL ENCODING
            # --------------------------

            le = LabelEncoder()

            for col in cat_cols:
                df_clean[col] = le.fit_transform(
                    df_clean[col].astype(str)
                )

            # Guardar en sesión
            st.session_state['df_clean'] = df_clean

            st.success("✅ Datos limpiados y codificados correctamente")

            st.subheader("📋 Dataset Limpio")
            st.write(df_clean.head())

            st.subheader("✅ Verificación Final de Nulos")
            st.write(df_clean.isna().sum())

    # ==========================
    # MODELADO
    # ==========================

    if 'df_clean' in st.session_state:

        df_clean = st.session_state['df_clean']

        st.sidebar.header("3. Modelo Predictivo")

        # Verificar target
        if 'Item_Outlet_Sales' in df_clean.columns:

            # Variables
            X = df_clean.drop('Item_Outlet_Sales', axis=1)
            y = df_clean['Item_Outlet_Sales']

            # --------------------------
            # ESCALADO
            # --------------------------

            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)

            # --------------------------
            # PCA
            # --------------------------

            pca = PCA(n_components=0.90)

            X_pca = pca.fit_transform(X_scaled)

            st.subheader("📉 Reducción de Dimensionalidad (PCA)")

            st.write(
                f"Número de componentes seleccionados: {pca.n_components_}"
            )

            st.write(
                f"Varianza explicada total: {round(sum(pca.explained_variance_ratio_) * 100, 2)}%"
            )

            # --------------------------
            # ENTRENAMIENTO
            # --------------------------

            if st.sidebar.button("Entrenar Modelo Random Forest"):

                with st.spinner("Entrenando modelo..."):

                    # Modelo
                    model = RandomForestRegressor(
                        n_estimators=50,
                        random_state=42
                    )

                    # Entrenar
                    model.fit(X_pca, y)

                    # Predicción
                    predicciones = model.predict(X_pca)

                    # Guardar predicciones
                    df_clean['Ventas_Predichas'] = predicciones

                    # ==========================
                    # RESULTADOS
                    # ==========================

                    st.success("✅ Modelo entrenado exitosamente")

                    st.subheader("📊 Resultados del Modelo")

                    resultados = df_clean[
                        ['Item_Outlet_Sales', 'Ventas_Predichas']
                    ].head(10)

                    st.write(resultados)

                    # ==========================
                    # VISUALIZACIÓN
                    # ==========================

                    st.subheader("📈 Comparación: Ventas Reales vs Predichas")

                    fig, ax = plt.subplots(figsize=(10, 6))

                    sns.scatterplot(
                        x=y,
                        y=predicciones,
                        color='blue',
                        alpha=0.6,
                        ax=ax
                    )

                    ax.set_xlabel("Ventas Reales")
                    ax.set_ylabel("Ventas Predichas")
                    ax.set_title("Rendimiento del Modelo")

                    st.pyplot(fig)

                    # ==========================
                    # ERROR PROMEDIO
                    # ==========================

                    error = np.mean(
                        np.abs(y - predicciones)
                    )

                    st.subheader("📌 Error Promedio Absoluto")

                    st.write(round(error, 2))

        else:
            st.error(
                "❌ No se encontró la columna objetivo "
                "'Item_Outlet_Sales' en el CSV."
            )

else:
    st.info(
        "⬅️ Por favor, sube un archivo CSV desde el menú lateral."
    )