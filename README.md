# 🛰️ OrbitGuard Vision

## Global Solution — FIAP

Projeto desenvolvido para a **Global Solution FIAP**, dentro da **Trilha 1 — Visão Computacional**.

O **OrbitGuard Vision** é um dashboard web que utiliza visão computacional para analisar imagens espaciais e identificar objetos como satélites, foguetes e detritos espaciais. A solução utiliza um modelo treinado no **Roboflow**, integrado a uma aplicação em **Streamlit**, com armazenamento de histórico em **SQLite**.

---

## 👥 Integrantes

| Nome                                 | RM     |
| ------------------------------------ | ------ |
| Juan Fuentes Rufino                  | 557673 |
| Paulo Henrique Monteiro Golovanevsky | 555300 |
| Heloísa Fleury Jardim                | 556378 |
| Pedro Henrique Silva Batista         | 558137 |
| Rickelmyn De Souza Ruescas           | 556055 |

---

## 📌 Sobre o projeto

O crescimento da economia espacial e do uso de satélites aumenta a necessidade de soluções capazes de monitorar riscos em ambientes orbitais. Um dos principais desafios é a presença de **detritos espaciais**, que podem causar danos a satélites, espaçonaves e estruturas orbitais.

O **OrbitGuard Vision** propõe uma solução de apoio ao monitoramento espacial por meio de visão computacional. O sistema permite enviar imagens espaciais, realizar a detecção de objetos com um modelo treinado no Roboflow, classificar o nível de risco e registrar os resultados em um banco de dados local.

---

## 🎯 Objetivo

Criar uma aplicação visual e interativa capaz de:

* receber imagens espaciais;
* enviar as imagens para um modelo treinado no Roboflow;
* detectar objetos presentes na imagem;
* exibir a imagem com caixas de detecção;
* classificar o nível de risco;
* armazenar o histórico das análises;
* exibir registros, gráficos e indicadores em um dashboard.

---

## 🧠 Tecnologias utilizadas

* **Python**
* **Streamlit**
* **Roboflow**
* **SQLite**
* **Pandas**
* **Pillow**
* **Plotly**
* **OpenCV**
* **python-dotenv**

---

## 🛰️ Funcionalidades

O dashboard possui abas separadas para facilitar a visualização:

### 📸 Analisar imagem

Permite enviar uma imagem espacial e realizar a análise com o modelo treinado no Roboflow.

O sistema mostra:

* imagem original;
* imagem com caixas de detecção;
* classes detectadas;
* confiança de cada detecção;
* nível de risco;
* status da análise;
* tabela com retorno do modelo.

---

### 📋 Histórico de análises

Exibe todas as detecções registradas no banco de dados.

Inclui filtros por:

* classe detectada;
* nível de risco;
* confiança mínima.

Também permite baixar o histórico filtrado em CSV.

---

### 🖼️ Registro de imagens

Mostra as imagens já analisadas, com visualização em:

* galeria;
* lista detalhada.

As imagens aparecem com as caixas de detecção desenhadas, facilitando a interpretação do resultado.

---

### 📊 Gráficos e indicadores

Exibe visualizações gráficas com base nas análises realizadas.

Tipos de gráficos disponíveis:

* detecções por classe;
* distribuição dos níveis de risco;
* confiança média por classe;
* análises ao longo do tempo;
* quantidade de detecções por imagem;
* dispersão das posições detectadas.

---

## ⚠️ Classificação de risco

O sistema classifica o risco com base nas classes detectadas pelo modelo.

Exemplo de regra utilizada:

| Condição                      | Nível de risco |
| ----------------------------- | -------------- |
| Nenhum objeto detectado       | Sem detecção   |
| Satélite ou foguete detectado | Seguro         |
| Detrito espacial detectado    | Atenção        |
| Dano detectado                | Crítico        |

As classes de detritos consideradas incluem:

* `debris`
* `space_debris`
* `large_debris`
* `medium_debris`
* `small_debris`

---

## 🗂️ Estrutura do projeto

```text
orbitguard_vision/
│
├── app.py
├── database.py
├── detector.py
├── requirements.txt
├── README.md
├── .env
├── .gitignore
│
├── data/
│   └── orbitguard.db
│
└── uploads/
    └── imagens analisadas
```

---

## ⚙️ Como executar o projeto

### 1. Clonar ou baixar o projeto

Baixe o projeto para sua máquina ou clone o repositório:

```bash
git clone URL_DO_REPOSITORIO
```

Depois entre na pasta do projeto:

```bash
cd orbitguard_vision
```

---

### 2. Criar ambiente virtual

No Windows:

```bash
python -m venv venv
```

Ativar o ambiente virtual:

```bash
venv\Scripts\activate
```

---

### 3. Instalar as dependências

Com o ambiente virtual ativado, execute:

```bash
pip install -r requirements.txt
```

Caso dê erro, tente:

```bash
python -m pip install -r requirements.txt
```

---

### 4. Criar o arquivo `.env`

Na raiz do projeto, crie um arquivo chamado:

```text
.env
```

Dentro dele, coloque as informações da API do Roboflow:

```env
ROBOFLOW_API_KEY=SUA_CHAVE_PRIVATE_API_KEY
ROBOFLOW_WORKSPACE=juans-workspace-btbve
ROBOFLOW_PROJECT=ad-astra-d64rm
ROBOFLOW_VERSION=3
ROBOFLOW_MODEL_ID=ad-astra-d64rm/3
```

A chave `ROBOFLOW_API_KEY` deve ser substituída pela chave privada do Roboflow.

---

### 5. Criar o arquivo `.gitignore`

Crie um arquivo chamado `.gitignore` e adicione:

```gitignore
.env
data/
uploads/
__pycache__/
*.pyc
venv/
```

Isso evita que a chave da API, banco de dados local e imagens enviadas sejam publicadas no GitHub.

---

### 6. Rodar o projeto

Execute:

```bash
streamlit run app.py
```

Ou:

```bash
python -m streamlit run app.py
```

O Streamlit abrirá o dashboard no navegador.

Normalmente o endereço será:

```text
http://localhost:8501
```

---

## 🧪 Como usar

1. Abra o dashboard no navegador.
2. Vá até a aba **Analisar imagem**.
3. Envie uma imagem espacial em formato `.jpg`, `.jpeg` ou `.png`.
4. Clique em **Analisar imagem com Roboflow**.
5. Aguarde a análise.
6. Veja o retorno do modelo, as caixas de detecção e o nível de risco.
7. Acesse as outras abas para visualizar histórico, imagens registradas e gráficos.

---

## 🧾 Banco de dados

O projeto utiliza **SQLite** para armazenar o histórico das análises.

O banco é criado automaticamente em:

```text
data/orbitguard.db
```

A tabela principal se chama:

```text
analises
```

Ela armazena informações como:

* data e hora da análise;
* nome da imagem;
* caminho da imagem;
* hash da imagem;
* classe detectada;
* confiança;
* nível de risco;
* coordenadas da caixa de detecção.

---

## 🤖 Modelo de visão computacional

O modelo foi treinado no **Roboflow** como um modelo de **Object Detection**.

Isso significa que ele não apenas classifica a imagem, mas também identifica a posição dos objetos detectados por meio de caixas delimitadoras.

Modelo utilizado:

```text
ad-astra-d64rm/3
```

Tipo de modelo:

```text
Object Detection
```

---

## 📊 Exemplos de classes detectadas

Dependendo do dataset e do modelo treinado, o sistema pode detectar classes como:

* `satellite`
* `rocket`
* `large_debris`
* `medium_debris`
* `small_debris`
* `space_debris`

---

## 🔐 Observação sobre segurança

A chave da API do Roboflow não deve ser colocada diretamente no código.

Ela deve ficar apenas no arquivo:

```text
.env
```

Esse arquivo deve estar listado no `.gitignore` para não ser enviado ao GitHub.

---

## ✅ Status do projeto

Funcionalidades implementadas:

* upload de imagens;
* integração com Roboflow;
* detecção de objetos;
* exibição da imagem com caixas;
* classificação de risco;
* armazenamento em SQLite;
* histórico de análises;
* galeria de imagens;
* gráficos interativos;
* exportação do histórico em CSV.

---

## 🚀 Possíveis melhorias futuras

* adicionar login de usuário;
* separar banco em tabelas de imagens e detecções;
* criar API própria com FastAPI;
* hospedar o dashboard em nuvem;
* melhorar o modelo com mais imagens;
* adicionar comparação entre versões do modelo;
* adicionar exportação de relatório em PDF;
* integrar alertas automáticos para detecções críticas.

---

## 📚 Conclusão

O **OrbitGuard Vision** demonstra como visão computacional pode ser aplicada ao contexto espacial para apoiar a identificação de riscos em imagens orbitais. A solução combina inteligência artificial, banco de dados e visualização de dados em um dashboard interativo, oferecendo uma proposta funcional e alinhada aos desafios da economia espacial.
