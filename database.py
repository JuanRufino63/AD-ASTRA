import sqlite3
from datetime import datetime
import os
import pandas as pd


DB_PATH = "data/orbitguard.db"


def conectar():
    os.makedirs("data", exist_ok=True)
    conexao = sqlite3.connect(DB_PATH)
    return conexao


def criar_tabelas():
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
            origem_midia_hash TEXT,
            classe_detectada TEXT NOT NULL,
            confianca REAL NOT NULL,
            nivel_risco TEXT NOT NULL,
            x REAL,
            y REAL,
            width REAL,
            height REAL
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS registros_midia (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            data_hora TEXT NOT NULL,
            tipo_midia TEXT NOT NULL,
            nome_original TEXT NOT NULL,
            nome_arquivo TEXT NOT NULL,
            caminho_arquivo TEXT NOT NULL,
            media_hash TEXT,
            fps REAL,
            total_frames INTEGER,
            frames_analisados INTEGER,
            observacao TEXT
        )
    """)

    colunas_analises = {
        "nome_original": "TEXT",
        "image_hash": "TEXT",
        "origem_midia_hash": "TEXT",
        "x": "REAL",
        "y": "REAL",
        "width": "REAL",
        "height": "REAL"
    }

    for coluna, tipo in colunas_analises.items():
        try:
            cursor.execute(f"ALTER TABLE analises ADD COLUMN {coluna} {tipo}")
        except sqlite3.OperationalError:
            pass

    colunas_midia = {
        "media_hash": "TEXT",
        "fps": "REAL",
        "total_frames": "INTEGER",
        "frames_analisados": "INTEGER",
        "observacao": "TEXT"
    }

    for coluna, tipo in colunas_midia.items():
        try:
            cursor.execute(f"ALTER TABLE registros_midia ADD COLUMN {coluna} {tipo}")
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
    origem_midia_hash=None,
    x=None,
    y=None,
    width=None,
    height=None
):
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
            origem_midia_hash,
            classe_detectada,
            confianca,
            nivel_risco,
            x,
            y,
            width,
            height
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        data_hora,
        nome_imagem,
        nome_original,
        caminho_imagem,
        image_hash,
        origem_midia_hash,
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
    conexao = conectar()

    query = """
        SELECT 
            id,
            data_hora,
            nome_imagem,
            nome_original,
            caminho_imagem,
            image_hash,
            origem_midia_hash,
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


def salvar_registro_midia(
    tipo_midia,
    nome_original,
    nome_arquivo,
    caminho_arquivo,
    media_hash=None,
    fps=None,
    total_frames=None,
    frames_analisados=None,
    observacao=None
):
    conexao = conectar()
    cursor = conexao.cursor()

    data_hora = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    cursor.execute("""
        INSERT INTO registros_midia (
            data_hora,
            tipo_midia,
            nome_original,
            nome_arquivo,
            caminho_arquivo,
            media_hash,
            fps,
            total_frames,
            frames_analisados,
            observacao
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        data_hora,
        tipo_midia,
        nome_original,
        nome_arquivo,
        caminho_arquivo,
        media_hash,
        fps,
        total_frames,
        frames_analisados,
        observacao
    ))

    conexao.commit()
    conexao.close()


def buscar_registros_midia():
    conexao = conectar()

    query = """
        SELECT
            id,
            data_hora,
            tipo_midia,
            nome_original,
            nome_arquivo,
            caminho_arquivo,
            media_hash,
            fps,
            total_frames,
            frames_analisados,
            observacao
        FROM registros_midia
        ORDER BY id DESC
    """

    df = pd.read_sql_query(query, conexao)

    conexao.close()
    return df


def buscar_midia_por_hash(media_hash):
    conexao = conectar()

    query = """
        SELECT
            id,
            data_hora,
            tipo_midia,
            nome_original,
            nome_arquivo,
            caminho_arquivo,
            media_hash,
            fps,
            total_frames,
            frames_analisados,
            observacao
        FROM registros_midia
        WHERE media_hash = ?
        ORDER BY id DESC
    """

    df = pd.read_sql_query(query, conexao, params=(media_hash,))

    conexao.close()
    return df


def limpar_historico():
    conexao = conectar()
    cursor = conexao.cursor()

    cursor.execute("DELETE FROM analises")

    conexao.commit()
    conexao.close()


def limpar_registros_midia():
    conexao = conectar()
    cursor = conexao.cursor()

    cursor.execute("DELETE FROM registros_midia")

    conexao.commit()
    conexao.close()