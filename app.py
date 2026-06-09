import streamlit as st
import pandas as pd
import os
import hashlib
import cv2
import tempfile
import time
from io import BytesIO
from PIL import Image, ImageDraw
import plotly.express as px
from datetime import datetime

from database import (
    criar_tabelas,
    salvar_analise,
    buscar_historico,
    salvar_registro_midia,
    buscar_registros_midia,
    buscar_midia_por_hash
)

from detector import analisar_imagem_roboflow, calcular_risco, obter_modelo_usado


os.makedirs("uploads", exist_ok=True)
os.makedirs("uploads/videos", exist_ok=True)
os.makedirs("data", exist_ok=True)

criar_tabelas()


st.set_page_config(
    page_title="OrbitGuard Vision",
    page_icon="🛰️",
    layout="wide"
)


st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    .hero-card {
        background: linear-gradient(135deg, #111827 0%, #1e293b 50%, #0f172a 100%);
        padding: 28px;
        border-radius: 20px;
        border: 1px solid #334155;
        margin-bottom: 20px;
    }

    .hero-title {
        font-size: 38px;
        font-weight: 800;
        color: #f8fafc;
        margin-bottom: 6px;
    }

    .hero-subtitle {
        font-size: 18px;
        color: #cbd5e1;
        margin-bottom: 8px;
    }

    .model-badge {
        display: inline-block;
        background-color: #1d4ed8;
        color: white;
        padding: 8px 14px;
        border-radius: 999px;
        font-size: 14px;
        font-weight: 600;
        margin-top: 10px;
    }

    .metric-card {
        background: #111827;
        border: 1px solid #334155;
        padding: 20px;
        border-radius: 18px;
        text-align: center;
        box-shadow: 0 8px 24px rgba(0,0,0,0.18);
    }

    .metric-label {
        color: #94a3b8;
        font-size: 14px;
        margin-bottom: 8px;
    }

    .metric-value {
        color: #f8fafc;
        font-size: 32px;
        font-weight: 800;
    }

    .risk-safe {
        background: #064e3b;
        color: #d1fae5;
        padding: 14px;
        border-radius: 14px;
        font-size: 20px;
        font-weight: 700;
        text-align: center;
    }

    .risk-warning {
        background: #78350f;
        color: #fef3c7;
        padding: 14px;
        border-radius: 14px;
        font-size: 20px;
        font-weight: 700;
        text-align: center;
    }

    .risk-critical {
        background: #7f1d1d;
        color: #fee2e2;
        padding: 14px;
        border-radius: 14px;
        font-size: 20px;
        font-weight: 700;
        text-align: center;
    }

    .risk-none {
        background: #334155;
        color: #f8fafc;
        padding: 14px;
        border-radius: 14px;
        font-size: 20px;
        font-weight: 700;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)


def gerar_hash_bytes(bytes_arquivo):
    return hashlib.md5(bytes_arquivo).hexdigest()


def preparar_historico():
    df = buscar_historico()

    if df.empty:
        return df

    colunas_necessarias = {
        "image_hash": None,
        "origem_midia_hash": None,
        "nome_original": None,
        "x": None,
        "y": None,
        "width": None,
        "height": None
    }

    for coluna, valor_padrao in colunas_necessarias.items():
        if coluna not in df.columns:
            df[coluna] = valor_padrao

    df["data_hora"] = pd.to_datetime(df["data_hora"], errors="coerce")
    df["data"] = df["data_hora"].dt.date
    df["hora"] = df["data_hora"].dt.time

    return df


def buscar_imagem_repetida_por_hash(image_hash):
    df = preparar_historico()

    if df.empty:
        return pd.DataFrame()

    if "image_hash" not in df.columns:
        return pd.DataFrame()

    return df[df["image_hash"] == image_hash].copy()


def desenhar_deteccoes(imagem, deteccoes):
    imagem_com_caixas = imagem.copy().convert("RGB")
    draw = ImageDraw.Draw(imagem_com_caixas)

    for detecao in deteccoes:
        x = detecao.get("x")
        y = detecao.get("y")
        width = detecao.get("width")
        height = detecao.get("height")

        if x is None or y is None or width is None or height is None:
            continue

        if pd.isna(x) or pd.isna(y) or pd.isna(width) or pd.isna(height):
            continue

        esquerda = x - width / 2
        topo = y - height / 2
        direita = x + width / 2
        baixo = y + height / 2

        classe = detecao.get("classe", detecao.get("classe_detectada", "objeto"))
        confianca = detecao.get("confianca", 0)

        texto = f"{classe} {confianca:.2f}"

        draw.rectangle(
            [esquerda, topo, direita, baixo],
            outline="red",
            width=4
        )

        draw.text(
            (esquerda, max(0, topo - 18)),
            texto,
            fill="red"
        )

    return imagem_com_caixas


def mostrar_badge_risco(nivel_risco):
    if nivel_risco == "Seguro":
        st.markdown(f"<div class='risk-safe'>Nível de risco: {nivel_risco}</div>", unsafe_allow_html=True)
    elif nivel_risco == "Atenção":
        st.markdown(f"<div class='risk-warning'>Nível de risco: {nivel_risco}</div>", unsafe_allow_html=True)
    elif nivel_risco == "Crítico":
        st.markdown(f"<div class='risk-critical'>Nível de risco: {nivel_risco}</div>", unsafe_allow_html=True)
    else:
        st.markdown(f"<div class='risk-none'>Nível de risco: {nivel_risco}</div>", unsafe_allow_html=True)


def card_metrica(label, valor):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{valor}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def converter_df_para_deteccoes(df):
    deteccoes = []

    for _, row in df.iterrows():
        if row["classe_detectada"] == "nenhum_objeto":
            continue

        deteccoes.append({
            "classe": row["classe_detectada"],
            "confianca": float(row["confianca"]),
            "x": row["x"],
            "y": row["y"],
            "width": row["width"],
            "height": row["height"]
        })

    return deteccoes


def mostrar_resultado_analise(imagem, deteccoes, nivel_risco, df_resultado=None):
    mostrar_badge_risco(nivel_risco)

    st.write("")

    total_deteccoes = len(deteccoes)
    classes_detectadas = sorted(list(set([d["classe"] for d in deteccoes])))

    col_status1, col_status2, col_status3 = st.columns(3)

    col_status1.metric("Status da análise", "Concluída")
    col_status2.metric("Detecções retornadas", total_deteccoes)
    col_status3.metric("Classes encontradas", len(classes_detectadas))

    if classes_detectadas:
        st.info(f"Classes detectadas: **{', '.join(classes_detectadas)}**")
    else:
        st.info("A imagem foi analisada, mas nenhum objeto foi detectado pelo modelo.")

    if total_deteccoes > 0:
        imagem_resultado = desenhar_deteccoes(imagem, deteccoes)

        col_img, col_tab = st.columns([1.2, 1])

        with col_img:
            st.image(
                imagem_resultado,
                caption="Imagem com caixas de detecção",
                use_container_width=True
            )

        with col_tab:
            st.markdown("### Retorno do modelo")

            if df_resultado is None:
                df_resultado = pd.DataFrame(deteccoes)
                df_resultado["nivel_risco"] = nivel_risco

            st.dataframe(df_resultado, use_container_width=True)

            csv = df_resultado.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Baixar resultado em CSV",
                data=csv,
                file_name="resultado_analise.csv",
                mime="text/csv",
                use_container_width=True
            )
    else:
        st.warning("Nenhuma caixa foi retornada pelo modelo para esta imagem.")


st.markdown(
    f"""
    <div class="hero-card">
        <div class="hero-title">🛰️ OrbitGuard Vision</div>
        <div class="hero-subtitle">
            Dashboard de visão computacional para análise de imagens espaciais,
            detecção de objetos orbitais e classificação de risco.
        </div>
        <div class="model-badge">Modelo Roboflow: {obter_modelo_usado()}</div>
    </div>
    """,
    unsafe_allow_html=True
)


df_historico = preparar_historico()

if df_historico.empty:
    total_imagens = 0
    total_deteccoes = 0
    total_criticos = 0
    confianca_media = 0
else:
    if "image_hash" in df_historico.columns:
        total_imagens = df_historico["image_hash"].dropna().nunique()

        if total_imagens == 0:
            total_imagens = df_historico["nome_imagem"].nunique()
    else:
        total_imagens = df_historico["nome_imagem"].nunique()

    total_deteccoes = len(df_historico[df_historico["classe_detectada"] != "nenhum_objeto"])
    total_criticos = len(df_historico[df_historico["nivel_risco"] == "Crítico"])

    if len(df_historico) > 0:
        confianca_media = round(df_historico["confianca"].mean(), 2)
    else:
        confianca_media = 0


col_m1, col_m2, col_m3, col_m4 = st.columns(4)

with col_m1:
    card_metrica("Imagens analisadas", total_imagens)

with col_m2:
    card_metrica("Total de detecções", total_deteccoes)

with col_m3:
    card_metrica("Alertas críticos", total_criticos)

with col_m4:
    card_metrica("Confiança média", confianca_media)


st.write("")

aba_analise, aba_historico, aba_registro, aba_graficos, aba_video = st.tabs([
    "📸 Analisar imagem",
    "📋 Histórico",
    "🗂️ Registro de mídias",
    "📊 Gráficos",
    "🎥 Simulação em vídeo"
])


with aba_analise:
    st.markdown("## 📸 Enviar imagem para análise")

    st.markdown("""
    Envie uma imagem espacial para que o modelo treinado no Roboflow identifique objetos
    como satélites, foguetes e detritos espaciais.
    """)

    imagem_enviada = st.file_uploader(
        "Escolha uma imagem espacial",
        type=["jpg", "jpeg", "png"]
    )

    if imagem_enviada is not None:
        bytes_imagem = imagem_enviada.getvalue()
        image_hash = gerar_hash_bytes(bytes_imagem)
        imagem = Image.open(BytesIO(bytes_imagem)).convert("RGB")

        col1, col2 = st.columns([1.2, 0.8])

        with col1:
            st.image(imagem, caption="Imagem enviada", use_container_width=True)

        with col2:
            st.markdown("### Informações do arquivo")
            st.write(f"**Nome:** {imagem_enviada.name}")
            st.write(f"**Tipo:** {imagem_enviada.type}")
            st.write(f"**Tamanho:** {round(len(bytes_imagem) / 1024, 2)} KB")
            st.write(f"**Hash:** `{image_hash[:12]}...`")
            st.write(f"**Modelo:** {obter_modelo_usado()}")

            analisar = st.button("🚀 Analisar imagem com Roboflow", use_container_width=True)

        if analisar:
            df_existente = buscar_imagem_repetida_por_hash(image_hash)

            if not df_existente.empty:
                st.warning("Esta imagem já foi analisada anteriormente. O sistema não salvou uma duplicata.")
                st.markdown("## Resultado recuperado do histórico")

                caminho_existente = df_existente.iloc[0]["caminho_imagem"]

                if os.path.exists(caminho_existente):
                    imagem_existente = Image.open(caminho_existente).convert("RGB")
                else:
                    imagem_existente = imagem

                deteccoes_existentes = converter_df_para_deteccoes(df_existente)
                nivel_risco_existente = df_existente.iloc[0]["nivel_risco"]

                mostrar_resultado_analise(
                    imagem_existente,
                    deteccoes_existentes,
                    nivel_risco_existente,
                    df_existente
                )

            else:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                nome_arquivo = f"{timestamp}_{imagem_enviada.name}"
                caminho_imagem = os.path.join("uploads", nome_arquivo)

                imagem.save(caminho_imagem)

                midia_existente = buscar_midia_por_hash(image_hash)

                if midia_existente.empty:
                    salvar_registro_midia(
                        tipo_midia="imagem",
                        nome_original=imagem_enviada.name,
                        nome_arquivo=nome_arquivo,
                        caminho_arquivo=caminho_imagem,
                        media_hash=image_hash,
                        observacao="Imagem enviada para análise individual."
                    )

                try:
                    with st.spinner("Analisando imagem com o modelo Roboflow..."):
                        deteccoes = analisar_imagem_roboflow(caminho_imagem)
                        nivel_risco = calcular_risco(deteccoes)

                    if len(deteccoes) > 0:
                        for detecao in deteccoes:
                            salvar_analise(
                                nome_imagem=nome_arquivo,
                                nome_original=imagem_enviada.name,
                                caminho_imagem=caminho_imagem,
                                image_hash=image_hash,
                                origem_midia_hash=image_hash,
                                classe_detectada=detecao["classe"],
                                confianca=detecao["confianca"],
                                nivel_risco=nivel_risco,
                                x=detecao.get("x"),
                                y=detecao.get("y"),
                                width=detecao.get("width"),
                                height=detecao.get("height")
                            )
                    else:
                        salvar_analise(
                            nome_imagem=nome_arquivo,
                            nome_original=imagem_enviada.name,
                            caminho_imagem=caminho_imagem,
                            image_hash=image_hash,
                            origem_midia_hash=image_hash,
                            classe_detectada="nenhum_objeto",
                            confianca=0,
                            nivel_risco=nivel_risco,
                            x=None,
                            y=None,
                            width=None,
                            height=None
                        )

                    st.success("Imagem analisada e registrada com sucesso!")
                    st.markdown("## Resultado da análise")

                    df_resultado = pd.DataFrame(deteccoes)

                    if not df_resultado.empty:
                        df_resultado["nivel_risco"] = nivel_risco

                    mostrar_resultado_analise(
                        imagem,
                        deteccoes,
                        nivel_risco,
                        df_resultado
                    )

                except Exception as erro:
                    st.error("Ocorreu um erro ao analisar a imagem.")
                    st.exception(erro)


with aba_historico:
    st.markdown("## 📋 Histórico de análises")

    df_historico = preparar_historico()

    if df_historico.empty:
        st.info("Nenhuma análise registrada ainda.")
    else:
        col_f1, col_f2, col_f3 = st.columns(3)

        with col_f1:
            classes_disponiveis = sorted(df_historico["classe_detectada"].dropna().unique())
            classes_filtro = st.multiselect(
                "Filtrar por classe",
                options=classes_disponiveis,
                default=classes_disponiveis
            )

        with col_f2:
            riscos_disponiveis = sorted(df_historico["nivel_risco"].dropna().unique())
            riscos_filtro = st.multiselect(
                "Filtrar por risco",
                options=riscos_disponiveis,
                default=riscos_disponiveis
            )

        with col_f3:
            confianca_min = st.slider(
                "Confiança mínima",
                min_value=0.0,
                max_value=1.0,
                value=0.0,
                step=0.05
            )

        df_filtrado = df_historico[
            (df_historico["classe_detectada"].isin(classes_filtro)) &
            (df_historico["nivel_risco"].isin(riscos_filtro)) &
            (df_historico["confianca"] >= confianca_min)
        ]

        st.markdown("### Dados filtrados")
        st.dataframe(df_filtrado, use_container_width=True)

        csv_historico = df_filtrado.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Baixar histórico filtrado em CSV",
            data=csv_historico,
            file_name="historico_orbitguard.csv",
            mime="text/csv"
        )


with aba_registro:
    st.markdown("## 🗂️ Registro de mídias enviadas")

    df_midias = buscar_registros_midia()
    df_historico = preparar_historico()

    if df_midias.empty:
        st.info("Nenhuma mídia registrada ainda.")
    else:
        df_midias["data_hora"] = pd.to_datetime(df_midias["data_hora"], errors="coerce")

        col_reg1, col_reg2, col_reg3 = st.columns(3)

        col_reg1.metric("Mídias registradas", len(df_midias))
        col_reg2.metric("Imagens enviadas", len(df_midias[df_midias["tipo_midia"] == "imagem"]))
        col_reg3.metric("Vídeos enviados", len(df_midias[df_midias["tipo_midia"] == "video"]))

        tipo_filtro = st.multiselect(
            "Filtrar por tipo de mídia",
            options=sorted(df_midias["tipo_midia"].dropna().unique()),
            default=sorted(df_midias["tipo_midia"].dropna().unique())
        )

        df_midias_filtrado = df_midias[df_midias["tipo_midia"].isin(tipo_filtro)]

        modo_visualizacao = st.radio(
            "Modo de visualização",
            ["Cards", "Tabela"],
            horizontal=True
        )

        if modo_visualizacao == "Tabela":
            st.dataframe(df_midias_filtrado, use_container_width=True)

            csv_midias = df_midias_filtrado.to_csv(index=False).encode("utf-8")

            st.download_button(
                "Baixar registro de mídias em CSV",
                data=csv_midias,
                file_name="registro_midias_orbitguard.csv",
                mime="text/csv"
            )

        else:
            for _, midia in df_midias_filtrado.iterrows():
                tipo = midia["tipo_midia"]
                nome_original = midia["nome_original"]
                caminho = midia["caminho_arquivo"]
                media_hash = midia["media_hash"]

                titulo = f"{'🖼️' if tipo == 'imagem' else '🎥'} {nome_original}"

                with st.expander(titulo):
                    col_preview, col_info = st.columns([1, 1])

                    with col_preview:
                        if os.path.exists(caminho):
                            if tipo == "imagem":
                                imagem_registro = Image.open(caminho).convert("RGB")

                                df_img = df_historico[df_historico["origem_midia_hash"] == media_hash]

                                if not df_img.empty:
                                    dets_img = converter_df_para_deteccoes(df_img)
                                    imagem_com_caixas = desenhar_deteccoes(imagem_registro, dets_img)
                                    st.image(imagem_com_caixas, use_container_width=True)
                                else:
                                    st.image(imagem_registro, use_container_width=True)

                            elif tipo == "video":
                                st.video(caminho)
                        else:
                            st.warning("Arquivo não encontrado no caminho salvo.")

                    with col_info:
                        st.write(f"**Tipo:** {tipo}")
                        st.write(f"**Nome original:** {nome_original}")
                        st.write(f"**Nome salvo:** {midia['nome_arquivo']}")
                        st.write(f"**Data/Hora:** {midia['data_hora']}")
                        st.write(f"**Caminho:** {caminho}")
                        st.write(f"**Hash:** `{media_hash}`")

                        if tipo == "video":
                            st.write(f"**FPS:** {midia['fps']}")
                            st.write(f"**Total de frames:** {midia['total_frames']}")
                            st.write(f"**Frames previstos para análise:** {midia['frames_analisados']}")

                        if pd.notna(midia["observacao"]):
                            st.write(f"**Observação:** {midia['observacao']}")

                        if not df_historico.empty:
                            df_relacionado = df_historico[df_historico["origem_midia_hash"] == media_hash]

                            st.write("### Análises relacionadas")

                            if df_relacionado.empty:
                                st.info("Nenhuma análise relacionada encontrada.")
                            else:
                                st.dataframe(df_relacionado, use_container_width=True)


with aba_graficos:
    st.markdown("## 📊 Gráficos e indicadores")

    df_historico = preparar_historico()

    if df_historico.empty:
        st.info("Nenhum dado disponível para gerar gráficos.")
    else:
        df_graficos = df_historico[df_historico["classe_detectada"] != "nenhum_objeto"]

        col_g1, col_g2 = st.columns([0.35, 0.65])

        with col_g1:
            tipo_grafico = st.selectbox(
                "Escolha o tipo de visualização",
                [
                    "Detecções por classe",
                    "Distribuição de risco",
                    "Confiança média por classe",
                    "Análises ao longo do tempo",
                    "Quantidade por imagem/frame",
                    "Dispersão das posições detectadas"
                ]
            )

            st.markdown("### Resumo")

            if "image_hash" in df_historico.columns:
                imagens_unicas_total = df_historico["image_hash"].dropna().nunique()

                if imagens_unicas_total == 0:
                    imagens_unicas_total = df_historico["nome_imagem"].nunique()
            else:
                imagens_unicas_total = df_historico["nome_imagem"].nunique()

            st.write(f"**Imagens/frames únicos analisados:** {imagens_unicas_total}")
            st.write(f"**Detecções registradas:** {len(df_graficos)}")
            st.write(f"**Classes detectadas:** {df_graficos['classe_detectada'].nunique()}")
            st.write(f"**Riscos diferentes:** {df_historico['nivel_risco'].nunique()}")

        with col_g2:
            if df_graficos.empty and tipo_grafico != "Distribuição de risco":
                st.info("Ainda não existem detecções suficientes para este gráfico.")

            elif tipo_grafico == "Detecções por classe":
                df_plot = (
                    df_graficos["classe_detectada"]
                    .value_counts()
                    .reset_index()
                )
                df_plot.columns = ["Classe", "Quantidade"]

                fig = px.bar(
                    df_plot,
                    x="Classe",
                    y="Quantidade",
                    text="Quantidade",
                    title="Quantidade de detecções por classe"
                )

                fig.update_layout(template="plotly_dark", title_x=0.02, height=500)
                st.plotly_chart(fig, use_container_width=True)

            elif tipo_grafico == "Distribuição de risco":
                if "image_hash" in df_historico.columns and df_historico["image_hash"].notna().any():
                    df_risco_base = df_historico.drop_duplicates(subset=["image_hash"])
                else:
                    df_risco_base = df_historico.drop_duplicates(subset=["nome_imagem"])

                df_plot = (
                    df_risco_base["nivel_risco"]
                    .value_counts()
                    .reset_index()
                )

                df_plot.columns = ["Nível de risco", "Quantidade"]

                fig = px.pie(
                    df_plot,
                    names="Nível de risco",
                    values="Quantidade",
                    title="Distribuição dos níveis de risco por imagem/frame analisado",
                    hole=0.45
                )

                fig.update_layout(template="plotly_dark", title_x=0.02, height=500)
                st.plotly_chart(fig, use_container_width=True)

            elif tipo_grafico == "Confiança média por classe":
                df_plot = (
                    df_graficos
                    .groupby("classe_detectada", as_index=False)["confianca"]
                    .mean()
                )
                df_plot["confianca"] = df_plot["confianca"].round(2)

                fig = px.bar(
                    df_plot,
                    x="classe_detectada",
                    y="confianca",
                    text="confianca",
                    title="Confiança média por classe detectada"
                )

                fig.update_layout(
                    template="plotly_dark",
                    title_x=0.02,
                    height=500,
                    yaxis_range=[0, 1]
                )

                st.plotly_chart(fig, use_container_width=True)

            elif tipo_grafico == "Análises ao longo do tempo":
                if "image_hash" in df_historico.columns:
                    df_base = df_historico.drop_duplicates(subset=["image_hash"])
                else:
                    df_base = df_historico.drop_duplicates(subset=["nome_imagem"])

                df_plot = (
                    df_base
                    .groupby("data", as_index=False)
                    .size()
                )

                df_plot.columns = ["Data", "Quantidade"]

                fig = px.line(
                    df_plot,
                    x="Data",
                    y="Quantidade",
                    markers=True,
                    title="Quantidade de imagens/frames analisados ao longo do tempo"
                )

                fig.update_layout(template="plotly_dark", title_x=0.02, height=500)
                st.plotly_chart(fig, use_container_width=True)

            elif tipo_grafico == "Quantidade por imagem/frame":
                df_plot = (
                    df_graficos
                    .groupby("nome_imagem", as_index=False)
                    .size()
                    .sort_values("size", ascending=False)
                )

                df_plot.columns = ["Imagem/Frame", "Quantidade"]

                fig = px.bar(
                    df_plot,
                    x="Quantidade",
                    y="Imagem/Frame",
                    orientation="h",
                    text="Quantidade",
                    title="Quantidade de detecções por imagem/frame"
                )

                fig.update_layout(template="plotly_dark", title_x=0.02, height=600)
                st.plotly_chart(fig, use_container_width=True)

            elif tipo_grafico == "Dispersão das posições detectadas":
                df_plot = df_graficos.dropna(subset=["x", "y"])

                if df_plot.empty:
                    st.info("Não há coordenadas suficientes para gerar este gráfico.")
                else:
                    fig = px.scatter(
                        df_plot,
                        x="x",
                        y="y",
                        color="classe_detectada",
                        size="confianca",
                        hover_data=["nome_imagem", "nivel_risco"],
                        title="Distribuição espacial das detecções nas imagens"
                    )

                    fig.update_layout(template="plotly_dark", title_x=0.02, height=500)
                    st.plotly_chart(fig, use_container_width=True)


with aba_video:
    st.markdown("## 🎥 Simulação em tempo real com vídeo local")

    st.markdown("""
    Este modo simula um sistema de monitoramento orbital em tempo real.
    Um vídeo local é lido frame por frame, e alguns frames são enviados ao modelo Roboflow
    para detecção de satélites, foguetes e detritos espaciais.

    O vídeo original é registrado na aba **Registro de mídias**.
    Os frames analisados são registrados no histórico e relacionados ao vídeo original.
    """)

    st.info(f"Modelo Roboflow utilizado: **{obter_modelo_usado()}**")

    video_enviado = st.file_uploader(
        "Envie um vídeo local para simulação",
        type=["mp4", "avi", "mov", "mkv"],
        key="video_simulacao"
    )

    col_config1, col_config2, col_config3 = st.columns(3)

    with col_config1:
        intervalo_frames = st.slider(
            "Analisar a cada quantos frames?",
            min_value=5,
            max_value=120,
            value=30,
            step=5
        )

    with col_config2:
        limite_frames = st.slider(
            "Limite máximo de frames processados",
            min_value=30,
            max_value=600,
            value=180,
            step=30
        )

    with col_config3:
        delay_visual = st.slider(
            "Delay visual entre frames",
            min_value=0.00,
            max_value=0.20,
            value=0.03,
            step=0.01
        )

    st.warning("""
    Para evitar muitas chamadas na API do Roboflow, o sistema não analisa todos os frames.
    Por padrão, ele analisa um frame a cada 30 frames.
    """)

    if video_enviado is not None:
        bytes_video = video_enviado.getvalue()
        hash_video = gerar_hash_bytes(bytes_video)

        extensao_video = os.path.splitext(video_enviado.name)[1]
        timestamp_video = datetime.now().strftime("%Y%m%d_%H%M%S")
        nome_video = f"{timestamp_video}_{video_enviado.name}"
        caminho_video = os.path.join("uploads", "videos", nome_video)

        if not os.path.exists(caminho_video):
            with open(caminho_video, "wb") as arquivo_video:
                arquivo_video.write(bytes_video)

        st.success("Vídeo carregado com sucesso.")

        with st.expander("Visualizar vídeo original"):
            st.video(caminho_video)

        iniciar_video = st.button(
            "🚀 Iniciar simulação com Roboflow",
            use_container_width=True
        )

        if iniciar_video:
            cap = cv2.VideoCapture(caminho_video)

            if not cap.isOpened():
                st.error("Não foi possível abrir o vídeo.")
            else:
                fps = cap.get(cv2.CAP_PROP_FPS)
                total_frames_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

                if total_frames_video <= 0:
                    frames_previstos = 0
                else:
                    frames_previstos = max(1, min(limite_frames, total_frames_video) // intervalo_frames)

                midia_video_existente = buscar_midia_por_hash(hash_video)

                if midia_video_existente.empty:
                    salvar_registro_midia(
                        tipo_midia="video",
                        nome_original=video_enviado.name,
                        nome_arquivo=nome_video,
                        caminho_arquivo=caminho_video,
                        media_hash=hash_video,
                        fps=float(fps),
                        total_frames=int(total_frames_video),
                        frames_analisados=int(frames_previstos),
                        observacao="Vídeo enviado para simulação de monitoramento em tempo real."
                    )

                col_info1, col_info2, col_info3 = st.columns(3)

                col_info1.metric("FPS do vídeo", round(fps, 2))
                col_info2.metric("Frames totais", total_frames_video)
                col_info3.metric("Frames analisados", f"1 a cada {intervalo_frames}")

                placeholder_video = st.empty()
                placeholder_status = st.empty()
                placeholder_tabela = st.empty()
                placeholder_risco = st.empty()

                todas_deteccoes = []

                frame_atual = 0
                ultima_imagem_com_deteccao = None

                progresso = st.progress(0)

                while True:
                    sucesso, frame = cap.read()

                    if not sucesso:
                        break

                    if frame_atual >= limite_frames:
                        break

                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    imagem_pil = Image.fromarray(frame_rgb)

                    if frame_atual % intervalo_frames == 0:
                        caminho_frame = os.path.join(
                            tempfile.gettempdir(),
                            f"frame_orbitguard_{frame_atual}.jpg"
                        )

                        imagem_pil.save(caminho_frame)

                        try:
                            deteccoes = analisar_imagem_roboflow(caminho_frame)
                            nivel_risco = calcular_risco(deteccoes)

                            ultima_imagem_com_deteccao = desenhar_deteccoes(
                                imagem_pil,
                                deteccoes
                            )

                            with open(caminho_frame, "rb") as arquivo_frame:
                                bytes_frame = arquivo_frame.read()

                            hash_frame = gerar_hash_bytes(bytes_frame)

                            nome_frame = f"video_frame_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{frame_atual}.jpg"
                            caminho_frame_upload = os.path.join("uploads", nome_frame)

                            imagem_pil.save(caminho_frame_upload)

                            df_frame_existente = buscar_imagem_repetida_por_hash(hash_frame)

                            if df_frame_existente.empty:
                                if len(deteccoes) > 0:
                                    for d in deteccoes:
                                        todas_deteccoes.append({
                                            "frame": frame_atual,
                                            "classe": d.get("classe"),
                                            "confianca": d.get("confianca"),
                                            "x": d.get("x"),
                                            "y": d.get("y"),
                                            "width": d.get("width"),
                                            "height": d.get("height"),
                                            "nivel_risco": nivel_risco
                                        })

                                        salvar_analise(
                                            nome_imagem=nome_frame,
                                            nome_original=f"frame_{frame_atual}_video",
                                            caminho_imagem=caminho_frame_upload,
                                            image_hash=hash_frame,
                                            origem_midia_hash=hash_video,
                                            classe_detectada=d.get("classe"),
                                            confianca=d.get("confianca"),
                                            nivel_risco=nivel_risco,
                                            x=d.get("x"),
                                            y=d.get("y"),
                                            width=d.get("width"),
                                            height=d.get("height")
                                        )
                                else:
                                    salvar_analise(
                                        nome_imagem=nome_frame,
                                        nome_original=f"frame_{frame_atual}_video",
                                        caminho_imagem=caminho_frame_upload,
                                        image_hash=hash_frame,
                                        origem_midia_hash=hash_video,
                                        classe_detectada="nenhum_objeto",
                                        confianca=0,
                                        nivel_risco=nivel_risco,
                                        x=None,
                                        y=None,
                                        width=None,
                                        height=None
                                    )
                            else:
                                for _, row in df_frame_existente.iterrows():
                                    if row["classe_detectada"] != "nenhum_objeto":
                                        todas_deteccoes.append({
                                            "frame": frame_atual,
                                            "classe": row["classe_detectada"],
                                            "confianca": row["confianca"],
                                            "x": row["x"],
                                            "y": row["y"],
                                            "width": row["width"],
                                            "height": row["height"],
                                            "nivel_risco": row["nivel_risco"]
                                        })

                            placeholder_status.info(
                                f"Frame {frame_atual} analisado | "
                                f"Detecções: {len(deteccoes)} | "
                                f"Risco: {nivel_risco}"
                            )

                            if nivel_risco == "Seguro":
                                placeholder_risco.success(f"Nível de risco atual: {nivel_risco}")
                            elif nivel_risco == "Atenção":
                                placeholder_risco.warning(f"Nível de risco atual: {nivel_risco}")
                            elif nivel_risco == "Crítico":
                                placeholder_risco.error(f"Nível de risco atual: {nivel_risco}")
                            else:
                                placeholder_risco.info(f"Nível de risco atual: {nivel_risco}")

                        except Exception as erro:
                            placeholder_status.error(
                                f"Erro ao analisar frame {frame_atual}: {erro}"
                            )

                    if ultima_imagem_com_deteccao is not None:
                        placeholder_video.image(
                            ultima_imagem_com_deteccao,
                            caption=f"Simulação em tempo real — frame {frame_atual}",
                            use_container_width=True
                        )
                    else:
                        placeholder_video.image(
                            imagem_pil,
                            caption=f"Simulação em tempo real — frame {frame_atual}",
                            use_container_width=True
                        )

                    if len(todas_deteccoes) > 0:
                        df_deteccoes_video = pd.DataFrame(todas_deteccoes)
                        placeholder_tabela.dataframe(
                            df_deteccoes_video,
                            use_container_width=True
                        )

                    frame_atual += 1
                    progresso.progress(min(frame_atual / limite_frames, 1.0))

                    time.sleep(delay_visual)

                cap.release()

                st.success("Simulação finalizada. O vídeo foi registrado e os frames analisados foram salvos no histórico.")

                if len(todas_deteccoes) > 0:
                    df_final_video = pd.DataFrame(todas_deteccoes)

                    st.markdown("## Resultado final da simulação")
                    st.dataframe(df_final_video, use_container_width=True)

                    col_res1, col_res2, col_res3 = st.columns(3)

                    col_res1.metric(
                        "Frames com detecções",
                        df_final_video["frame"].nunique()
                    )

                    col_res2.metric(
                        "Total de detecções",
                        len(df_final_video)
                    )

                    col_res3.metric(
                        "Classes encontradas",
                        df_final_video["classe"].nunique()
                    )

                    st.markdown("### Resumo por classe")

                    resumo_classes_video = (
                        df_final_video["classe"]
                        .value_counts()
                        .reset_index()
                    )

                    resumo_classes_video.columns = ["Classe", "Quantidade"]

                    fig_video = px.bar(
                        resumo_classes_video,
                        x="Classe",
                        y="Quantidade",
                        text="Quantidade",
                        title="Detecções por classe durante a simulação"
                    )

                    fig_video.update_layout(
                        template="plotly_dark",
                        title_x=0.02,
                        height=450
                    )

                    st.plotly_chart(fig_video, use_container_width=True)

                    csv_video = df_final_video.to_csv(index=False).encode("utf-8")

                    st.download_button(
                        "Baixar detecções do vídeo em CSV",
                        data=csv_video,
                        file_name="deteccoes_video_orbitguard.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

                else:
                    st.warning("Nenhuma detecção foi registrada durante a simulação.")
