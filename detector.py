import os
from dotenv import load_dotenv
from roboflow import Roboflow


load_dotenv()


ROBOFLOW_API_KEY = os.getenv("ROBOFLOW_API_KEY")
ROBOFLOW_WORKSPACE = os.getenv("ROBOFLOW_WORKSPACE")
ROBOFLOW_PROJECT = os.getenv("ROBOFLOW_PROJECT")
ROBOFLOW_VERSION = os.getenv("ROBOFLOW_VERSION")
ROBOFLOW_MODEL_ID = os.getenv("ROBOFLOW_MODEL_ID")


_modelo_cache = None


def carregar_modelo():
    """
    Carrega o modelo treinado no Roboflow usando a biblioteca roboflow.
    Usa cache simples para não carregar o modelo toda vez.
    """

    global _modelo_cache

    if _modelo_cache is not None:
        return _modelo_cache

    if not ROBOFLOW_API_KEY:
        raise ValueError("ROBOFLOW_API_KEY não encontrada no arquivo .env")

    if not ROBOFLOW_WORKSPACE:
        raise ValueError("ROBOFLOW_WORKSPACE não encontrado no arquivo .env")

    if not ROBOFLOW_PROJECT:
        raise ValueError("ROBOFLOW_PROJECT não encontrado no arquivo .env")

    if not ROBOFLOW_VERSION:
        raise ValueError("ROBOFLOW_VERSION não encontrado no arquivo .env")

    rf = Roboflow(api_key=ROBOFLOW_API_KEY)

    project = rf.workspace(ROBOFLOW_WORKSPACE).project(ROBOFLOW_PROJECT)

    model = project.version(int(ROBOFLOW_VERSION)).model

    _modelo_cache = model

    return model


def analisar_imagem_roboflow(caminho_imagem):
    """
    Envia a imagem para o modelo do Roboflow e retorna as detecções encontradas.
    """

    model = carregar_modelo()

    resultado = model.predict(
        caminho_imagem,
        confidence=20,
        overlap=30
    ).json()

    deteccoes = []

    for predicao in resultado.get("predictions", []):
        deteccoes.append({
            "classe": predicao.get("class"),
            "confianca": round(float(predicao.get("confidence", 0)), 2),
            "x": predicao.get("x"),
            "y": predicao.get("y"),
            "width": predicao.get("width"),
            "height": predicao.get("height")
        })

    return deteccoes


def calcular_risco(deteccoes):
    """
    Define o nível de risco com base nas classes detectadas.
    """

    if len(deteccoes) == 0:
        return "Sem detecção"

    classes = [d["classe"] for d in deteccoes]

    classes_debris = [
        "debris",
        "space_debris",
        "large_debris",
        "medium_debris",
        "small_debris"
    ]

    if "damage" in classes:
        return "Crítico"

    if any(classe in classes_debris for classe in classes):
        return "Atenção"

    return "Seguro"


def obter_modelo_usado():
    """
    Retorna o identificador do modelo usado no dashboard.
    """
    if ROBOFLOW_MODEL_ID:
        return ROBOFLOW_MODEL_ID

    if ROBOFLOW_PROJECT and ROBOFLOW_VERSION:
        return f"{ROBOFLOW_PROJECT}/{ROBOFLOW_VERSION}"

    return "Modelo não configurado"