import sqlite3
from datetime import datetime
import os
import pandas as pd


DB_PATH = "data/orbitguard.db"


def conectar():
    """
    Cria conexão com o banco SQLite.
    """
    os.makedirs("data", exist_ok=True)
    conexao = sqlite3.connect(DB_PATH)
    return conexao


def criar_tabelas():
    """
    Cria a tabela principal e garante que as colunas novas existam.
    """
    conexao = conectar()
    cursor = conexao.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS analises (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            data_hora TEXT NOT NULL,
            nome_imagem TEXT NOT NULL,
            nome_original TEXT,
            caminho_imagem TEXT NOT NULL,
            image_hash TEXT,
            classe_detectada TEXT NOT NULL,
            confianca REAL NOT NULL,
            nivel_risco TEXT NOT NULL,
            x REAL,
            y REAL,
            width REAL,
            height REAL
        )
    """)

    colunas_novas = {
        "nome_original": "TEXT",
        "image_hash": "TEXT",
        "x": "REAL",
        "y": "REAL",
        "width": "REAL",
        "height": "REAL"
    }

    for coluna, tipo in colunas_novas.items():
        try:
            cursor.execute(f"ALTER TABLE analises ADD COLUMN {coluna} {tipo}")
        except sqlite3.OperationalError:
            pass

    conexao.commit()
    conexao.close()


def salvar_analise(
    nome_imagem,
    caminho_imagem,
    classe_detectada,
    confianca,
    nivel_risco,
    nome_original=None,
    image_hash=None,
    x=None,
    y=None,
    width=None,
    height=None
):
    """
    Salva uma detecção no banco.
    Cada objeto detectado vira uma linha.
    """

    conexao = conectar()
    cursor = conexao.cursor()

    data_hora = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    cursor.execute("""
        INSERT INTO analises (
            data_hora,
            nome_imagem,
            nome_original,
            caminho_imagem,
            image_hash,
            classe_detectada,
            confianca,
            nivel_risco,
            x,
            y,
            width,
            height
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        data_hora,
        nome_imagem,
        nome_original,
        caminho_imagem,
        image_hash,
        classe_detectada,
        confianca,
        nivel_risco,
        x,
        y,
        width,
        height
    ))

    conexao.commit()
    conexao.close()


def buscar_historico():
    """
    Retorna todo o histórico de análises.
    """
    conexao = conectar()

    query = """
        SELECT 
            id,
            data_hora,
            nome_imagem,
            nome_original,
            caminho_imagem,
            image_hash,
            classe_detectada,
            confianca,
            nivel_risco,
            x,
            y,
            width,
            height
        FROM analises
        ORDER BY id DESC
    """

    df = pd.read_sql_query(query, conexao)

    conexao.close()
    return df


def buscar_por_hash(image_hash):
    """
    Busca análises de uma imagem já registrada pelo hash.
    Mesmo que o app.py atual não use, pode deixar aqui para futuras versões.
    """
    conexao = conectar()

    query = """
        SELECT 
            id,
            data_hora,
            nome_imagem,
            nome_original,
            caminho_imagem,
            image_hash,
            classe_detectada,
            confianca,
            nivel_risco,
            x,
            y,
            width,
            height
        FROM analises
        WHERE image_hash = ?
        ORDER BY id DESC
    """

    df = pd.read_sql_query(query, conexao, params=(image_hash,))

    conexao.close()
    return df


def limpar_historico():
    """
    Apaga todos os registros da tabela analises.
    Não apaga as imagens da pasta uploads.
    """
    conexao = conectar()
    cursor = conexao.cursor()

    cursor.execute("DELETE FROM analises")

    conexao.commit()
    conexao.close()
    