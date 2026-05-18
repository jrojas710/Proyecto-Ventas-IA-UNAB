# Juan: Código para app.py (Streamlit)
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Predicción de Ventas", layout="wide")

st.title("📊 Pipeline de Inteligencia Artificial - Predicción de Ventas")
st.markdown("**Proyecto 2do Corte - Ingeniería de Sistemas UNAB**")
st.markdown("---")

# Juan: Sidebar para subir el archivo
st.sidebar.header("1. Carga de Datos")
uploaded_file = st.sidebar.file_uploader("Sube tu archivo CSV de ventas", type=["csv"])

if uploaded_file is not None:
    # Juan: Cargar datos
    df = pd.read_csv(uploaded_file)
    st.subheader("Vista Previa del Dataset Original")
    st.write(df.head())
    
    # Juan: Preprocesamiento en vivo
    st.sidebar.header("2. Preprocesamiento")
    if st.sidebar.button("Limpiar Datos"):
        with st.spinner("Limpiando valores nulos y codificando..."):
            # Llenar nulos
            if 'Item_Weight' in df.columns:
                df['Item_Weight'].fillna(df['Item_Weight'].mean(), inplace=True)
            if 'Outlet_Size' in df.columns:
                df['Outlet_Size'].fillna(df['Outlet_Size'].mode()[0], inplace=True)
            
            # Encoding y Separación de variables
            cat_cols = df.select_dtypes(include=['object']).columns
            le = LabelEncoder()
            for col in cat_cols:
                df[col] = le.fit_transform(df[col].astype(str))
            
            st.session_state['df_clean'] = df
            st.success("¡Datos limpiados y codificados exitosamente!")
            st.write(df.head())

    # Juan: Modelado y Predicción
    if 'df_clean' in st.session_state:
        df_clean = st.session_state['df_clean']
        
        # Asumiendo que el Target es Item_Outlet_Sales
        if 'Item_Outlet_Sales' in df_clean.columns:
            X = df_clean.drop('Item_Outlet_Sales', axis=1)
            y = df_clean['Item_Outlet_Sales']
            
            # Escalado y PCA
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            pca = PCA(n_components=0.90)
            X_pca = pca.fit_transform(X_scaled)
            
            st.sidebar.header("3. Ejecución del Modelo")
            if st.sidebar.button("Entrenar Modelo (Random Forest)"):
                # Entrenar el mejor modelo elegido en el Colab
                model = RandomForestRegressor(n_estimators=50, random_state=42)
                model.fit(X_pca, y)
                
                # Predicciones
                predicciones = model.predict(X_pca)
                df_clean['Ventas_Predichas'] = predicciones
                
                st.subheader("📈 Resultados del Modelo Predictivo")
                st.write(df_clean[['Item_Outlet_Sales', 'Ventas_Predichas']].head(10))
                
                # Visualización
                st.subheader("Comparación: Ventas Reales vs Predichas")
                fig, ax = plt.subplots(figsize=(10, 5))
                sns.scatterplot(x=y, y=predicciones, ax=ax, color='blue', alpha=0.5)
                ax.set_xlabel("Ventas Reales")
                ax.set_ylabel("Ventas Predichas")
                ax.set_title("Rendimiento del Modelo de Regresión")
                st.pyplot(fig)
        else:
            st.error("No se encontró la columna objetivo 'Item_Outlet_Sales'. Verifica tu CSV.")
else:
    st.info("Por favor, sube un archivo CSV en el menú lateral izquierdo para comenzar.")