import streamlit as st
import pandas as pd
import os
import hashlib
from io import BytesIO
from PIL import Image, ImageDraw
import plotly.express as px
from datetime import datetime

from database import criar_tabelas, salvar_analise, buscar_historico
from detector import analisar_imagem_roboflow, calcular_risco, obter_modelo_usado


os.makedirs("uploads", exist_ok=True)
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


def gerar_hash_imagem(bytes_imagem):
    return hashlib.md5(bytes_imagem).hexdigest()


def preparar_historico():
    df = buscar_historico()

    if df.empty:
        return df

    colunas_necessarias = {
        "image_hash": None,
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

    df_existente = df[df["image_hash"] == image_hash].copy()

    return df_existente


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

aba_analise, aba_historico, aba_imagens, aba_graficos = st.tabs([
    "📸 Analisar imagem",
    "📋 Histórico",
    "🖼️ Registro de imagens",
    "📊 Gráficos"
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
        image_hash = gerar_hash_imagem(bytes_imagem)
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


with aba_imagens:
    st.markdown("## 🖼️ Registro de imagens analisadas")

    df_historico = preparar_historico()

    if df_historico.empty:
        st.info("Nenhuma imagem registrada ainda.")
    else:
        if "image_hash" in df_historico.columns:
            imagens_unicas = (
                df_historico
                .sort_values("data_hora", ascending=False)
                .drop_duplicates(subset=["image_hash"])
            )
        else:
            imagens_unicas = (
                df_historico
                .sort_values("data_hora", ascending=False)
                .drop_duplicates(subset=["nome_imagem"])
            )

        st.write(f"Total de imagens únicas registradas: **{len(imagens_unicas)}**")

        modo_visualizacao = st.radio(
            "Modo de visualização",
            ["Galeria", "Lista detalhada"],
            horizontal=True
        )

        if modo_visualizacao == "Galeria":
            colunas_por_linha = st.slider(
                "Quantidade de imagens por linha",
                min_value=2,
                max_value=5,
                value=3
            )

            linhas = [
                imagens_unicas.iloc[i:i + colunas_por_linha]
                for i in range(0, len(imagens_unicas), colunas_por_linha)
            ]

            for linha in linhas:
                cols = st.columns(colunas_por_linha)

                for idx, (_, row) in enumerate(linha.iterrows()):
                    with cols[idx]:
                        caminho = row["caminho_imagem"]

                        if os.path.exists(caminho):
                            imagem_galeria = Image.open(caminho).convert("RGB")

                            if "image_hash" in df_historico.columns:
                                df_img = df_historico[df_historico["image_hash"] == row["image_hash"]]
                            else:
                                df_img = df_historico[df_historico["nome_imagem"] == row["nome_imagem"]]

                            dets_img = converter_df_para_deteccoes(df_img)
                            imagem_com_caixas = desenhar_deteccoes(imagem_galeria, dets_img)

                            st.image(imagem_com_caixas, use_container_width=True)

                        nome_exibicao = row["nome_original"] if pd.notna(row["nome_original"]) else row["nome_imagem"]

                        st.caption(f"**{nome_exibicao}**")
                        st.caption(f"Risco: {row['nivel_risco']}")
                        st.caption(f"Data: {row['data_hora']}")

        else:
            for _, row in imagens_unicas.iterrows():
                nome_exibicao = row["nome_original"] if pd.notna(row["nome_original"]) else row["nome_imagem"]

                with st.expander(f"{nome_exibicao} — {row['nivel_risco']}"):
                    col_img, col_info = st.columns([1, 1])

                    with col_img:
                        caminho = row["caminho_imagem"]

                        if os.path.exists(caminho):
                            imagem_lista = Image.open(caminho).convert("RGB")

                            if "image_hash" in df_historico.columns:
                                df_img = df_historico[df_historico["image_hash"] == row["image_hash"]]
                            else:
                                df_img = df_historico[df_historico["nome_imagem"] == row["nome_imagem"]]

                            dets_img = converter_df_para_deteccoes(df_img)
                            imagem_com_caixas = desenhar_deteccoes(imagem_lista, dets_img)

                            st.image(imagem_com_caixas, use_container_width=True)
                        else:
                            st.warning("Imagem não encontrada na pasta uploads.")

                    with col_info:
                        st.write(f"**Data/Hora:** {row['data_hora']}")
                        st.write(f"**Caminho:** {row['caminho_imagem']}")
                        st.write(f"**Nível de risco:** {row['nivel_risco']}")

                        if "image_hash" in row and pd.notna(row["image_hash"]):
                            st.write(f"**Hash:** `{row['image_hash']}`")

                        st.write("**Detecções da imagem:**")
                        st.dataframe(df_img, use_container_width=True)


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
                    "Quantidade por imagem",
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

            st.write(f"**Imagens únicas analisadas:** {imagens_unicas_total}")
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
                df_plot = (
                    df_historico["nivel_risco"]
                    .value_counts()
                    .reset_index()
                )
                df_plot.columns = ["Nível de risco", "Quantidade"]

                fig = px.pie(
                    df_plot,
                    names="Nível de risco",
                    values="Quantidade",
                    title="Distribuição dos níveis de risco",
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
                    title="Quantidade de imagens únicas analisadas ao longo do tempo"
                )

                fig.update_layout(template="plotly_dark", title_x=0.02, height=500)
                st.plotly_chart(fig, use_container_width=True)

            elif tipo_grafico == "Quantidade por imagem":
                df_plot = (
                    df_graficos
                    .groupby("nome_imagem", as_index=False)
                    .size()
                    .sort_values("size", ascending=False)
                )

                df_plot.columns = ["Imagem", "Quantidade"]

                fig = px.bar(
                    df_plot,
                    x="Quantidade",
                    y="Imagem",
                    orientation="h",
                    text="Quantidade",
                    title="Quantidade de detecções por imagem"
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