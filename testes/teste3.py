import streamlit as st
import cv2
import tempfile
import os
import time
import pandas as pd
from PIL import Image, ImageDraw

from detector import analisar_imagem_roboflow, calcular_risco, obter_modelo_usado


st.set_page_config(
    page_title="Teste Vídeo - OrbitGuard Vision",
    page_icon="🎥",
    layout="wide"
)


st.title("🎥 Teste de Simulação em Tempo Real")
st.subheader("Processamento de vídeo local com Roboflow")

st.info(f"Modelo Roboflow utilizado: **{obter_modelo_usado()}**")

st.write("""
Este teste simula uma análise em tempo real lendo um vídeo local frame por frame.
Alguns frames são enviados para o modelo do Roboflow, e o resultado é exibido na tela com caixas de detecção.
""")


def desenhar_deteccoes_pil(imagem_pil, deteccoes):
    imagem_com_caixas = imagem_pil.copy().convert("RGB")
    draw = ImageDraw.Draw(imagem_com_caixas)

    for detecao in deteccoes:
        x = detecao.get("x")
        y = detecao.get("y")
        width = detecao.get("width")
        height = detecao.get("height")

        if x is None or y is None or width is None or height is None:
            continue

        esquerda = x - width / 2
        topo = y - height / 2
        direita = x + width / 2
        baixo = y + height / 2

        classe = detecao.get("classe", "objeto")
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


video_enviado = st.file_uploader(
    "Envie um vídeo local para simulação",
    type=["mp4", "avi", "mov", "mkv"]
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


if video_enviado is not None:
    st.success("Vídeo carregado com sucesso.")

    arquivo_temporario = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    arquivo_temporario.write(video_enviado.read())
    caminho_video = arquivo_temporario.name
    arquivo_temporario.close()

    st.video(caminho_video)

    iniciar = st.button("🚀 Iniciar simulação com Roboflow", use_container_width=True)

    if iniciar:
        cap = cv2.VideoCapture(caminho_video)

        if not cap.isOpened():
            st.error("Não foi possível abrir o vídeo.")
        else:
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            st.write(f"**FPS do vídeo:** {round(fps, 2)}")
            st.write(f"**Total de frames do vídeo:** {total_frames_video}")

            placeholder_video = st.empty()
            placeholder_status = st.empty()
            placeholder_tabela = st.empty()
            placeholder_risco = st.empty()

            todas_deteccoes = []

            frame_atual = 0
            ultima_imagem_com_deteccao = None
            ultimas_deteccoes = []

            progresso = st.progress(0)

            while True:
                sucesso, frame = cap.read()

                if not sucesso:
                    break

                if frame_atual >= limite_frames:
                    break

                # Converte OpenCV BGR para RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                imagem_pil = Image.fromarray(frame_rgb)

                # Só envia alguns frames para o Roboflow para não ficar pesado
                if frame_atual % intervalo_frames == 0:
                    caminho_frame = os.path.join(
                        tempfile.gettempdir(),
                        f"frame_orbitguard_{frame_atual}.jpg"
                    )

                    imagem_pil.save(caminho_frame)

                    try:
                        deteccoes = analisar_imagem_roboflow(caminho_frame)
                        nivel_risco = calcular_risco(deteccoes)

                        ultimas_deteccoes = deteccoes
                        ultima_imagem_com_deteccao = desenhar_deteccoes_pil(
                            imagem_pil,
                            deteccoes
                        )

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
                        placeholder_status.error(f"Erro ao analisar frame {frame_atual}: {erro}")

                # Mostra a última imagem com detecção, se existir.
                # Caso contrário, mostra o frame atual sem caixas.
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
                    df_deteccoes = pd.DataFrame(todas_deteccoes)
                    placeholder_tabela.dataframe(df_deteccoes, use_container_width=True)

                frame_atual += 1
                progresso.progress(min(frame_atual / limite_frames, 1.0))

                time.sleep(delay_visual)

            cap.release()

            st.success("Simulação finalizada.")

            if len(todas_deteccoes) > 0:
                df_final = pd.DataFrame(todas_deteccoes)

                st.markdown("## Resultado final da simulação")
                st.dataframe(df_final, use_container_width=True)

                st.markdown("### Resumo por classe")
                resumo_classes = df_final["classe"].value_counts().reset_index()
                resumo_classes.columns = ["Classe", "Quantidade"]
                st.dataframe(resumo_classes, use_container_width=True)

                csv = df_final.to_csv(index=False).encode("utf-8")

                st.download_button(
                    "Baixar detecções do vídeo em CSV",
                    data=csv,
                    file_name="deteccoes_video_orbitguard.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            else:
                st.warning("Nenhuma detecção foi registrada durante a simulação.")
