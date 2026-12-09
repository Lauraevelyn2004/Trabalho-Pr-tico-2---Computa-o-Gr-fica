

<div align="center">

# ⚽ Replay de Futebol com OpenCV e Ultralytics YOLO26

**Análise automatizada de passes em vídeo com Visão Computacional**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5.1.0-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![Ultralytics](https://img.shields.io/badge/Ultralytics-8.4.231-00FFFF?style=for-the-badge&logo=yolo&logoColor=black)
[![Abrir no Colab](https://img.shields.io/badge/Abrir_no_Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/drive/1xSGORaqPhKR4vcBPBPTOBjYbPv6l1V8K?usp=sharing)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1xSGORaqPhKR4vcBPBPTOBjYbPv6l1V8K?usp=sharing)


**IFSULDEMINAS — Campus Machado**  
Disciplina: Computação Gráfica | Professor: Renan  
Integrantes: Laura Evelyn Neves Oliveira, Amanda Dias Alves Ferreira

</div>

---

## 📋 Sobre o Projeto

Este projeto foi desenvolvido para o **Trabalho Prático 2 de Computação Gráfica**. O programa em Python processa um trecho curto de uma partida de futebol e gera um **replay anotado em MP4**, permitindo à comissão técnica revisar um passe e responder automaticamente:

- **Quem passou** a bola e em qual quadro ela deixou o pé do atleta;
- **Quem recebeu** o passe e em qual quadro ocorreu o primeiro contato;
- **Qual foi a duração** do passe em segundos;
- **Como se comportaram** a trajetória da bola, o movimento da perna do passador e a profundidade relativa dos jogadores em relação à câmera.

O pipeline integra cinco tarefas de visão computacional no mesmo script: **detecção de objetos**, **rastreamento multiobjeto**, **estimação de pose**, **segmentação de instâncias** e **estimativa de profundidade monocular**.

---

## 🎬 Demonstração do Replay Anotado

- 🎥 **[Assistir ao Lance Original (`lance_original_avaliacao.mp4`)](lance_original_avaliacao.mp4)**

https://github.com/user-attachments/assets/8f75aa11-061f-405b-9ea6-8307246bd04c



- ▶️ **[Assistir ao Replay Anotado (`replay_anotado.mp4`)](replay_anotado.mp4)**

https://github.com/user-attachments/assets/a2076e13-b087-40c8-9a94-b89add9d9c35



No replay anotado, os elementos visuais seguem a legenda:
- **Caixas verdes:** demais jogadores rastreados em campo;
- **Destaque ciano (`ID 2`):** passador com máscara de segmentação e esqueleto das pernas perto do chute;
- **Destaque magenta (`ID 8`):** recebedor com máscara de segmentação;
- **Linha/ponto amarelo:** posição da bola detectada diretamente pelo YOLO;
- **Linha/círculo laranja:** posição da bola preenchida por interpolação linear nos quadros de oclusão.

---

## 🛠️ Tecnologias, Pesos e Configurações

| Tarefa | Modelo / Recurso | Parâmetros principais |
| :--- | :--- | :--- |
| **Detecção (jogadores e bola)** | `yolo26n.pt` | `imgsz=1280`, `conf=0.25` (jogadores), `conf=0.10` (bola) + filtro de continuidade espacial |
| **Rastreamento** | `track` + `bytetrack.yaml` | `persist=True`, `classes=[0]` |
| **Estimação de Pose** | `yolo26n-pose.pt` | Recorte ampliado ($4\times$) ao redor do passador, `conf=0.15`, `imgsz=640` |
| **Segmentação de Instâncias** | `yolo26n-seg.pt` | `imgsz=1280`, `conf=0.20`, associação aos IDs via maior IoU |
| **Profundidade Monocular** | `yolo26n-depth.pt` | `imgsz=640`, mediana dos pixels válidos dentro da máscara de cada atleta |

- **Versão do Ultralytics:** `8.4.231`
- **Versão do OpenCV:** `5.1.0`
- **Versão do Python:** `3.13`

---

## 🎞️ Trechos Selecionados

Os dois clipes foram extraídos do vídeo `2e57b9_0.mp4` (25 FPS, sem cortes de câmera durante a jogada), proveniente do projeto de referência [Roboflow Soccer AI](https://github.com/roboflow/sports/tree/main/examples/soccer):

| Clipe | Finalidade | Intervalo no vídeo original | Total de quadros |
| :--- | :--- | :---: | :---: |
| `ajuste.mp4` | Calibração de resolução e limiar de confiança da bola | `10,5 s` a `13,5 s` | 74 quadros |
| `avaliacao.mp4` | Avaliação final, geração do replay, mapas e CSV | `15,0 s` a `19,0 s` | 100 quadros (`0` a `99`) |

---

## 📊 Resultados Principais

### 1. Ajuste de detecção da bola (`ajuste.mp4`)
Com a configuração padrão (`imgsz=640`, `conf=0.25`), a bola foi detectada em **41/74 quadros (55,4%)**. Ao aumentar a resolução para `imgsz=1280` e reduzir o limiar para `conf=0.10`, a detecção subiu para **65/74 quadros (87,8%)**. Um filtro de continuidade espacial foi adicionado para eliminar falsos positivos em manchas brancas do campo.

### 2. Identificação do passe vs. Marcação manual (`avaliacao.mp4`)

| Métrica | Referência Manual | Sistema Automático | Diferença / Erro |
| :--- | :---: | :---: | :---: |
| **Passador** | ID 2 (camisa branca) | `ID 2` | ✅ Correto |
| **Recebedor** | ID 8 (camisa branca) | `ID 8` | ✅ Correto |
| **Quadro de saída** | `32` | `30` | `-2 quadros` (`0,08 s`) |
| **Quadro de recepção** | `81` | `78` | `-3 quadros` (`0,12 s`) |
| **Duração do passe** | `1,96 s` | `1,92 s` | `-0,04 s` (`2,0%`) |
| **Status no CSV** | Concluído | `concluido` | — |

### 3. Estimação de Pose e Segmentação

- **Pose (`yolo26n-pose.pt`):** na preparação e na finalização, quadril, joelhos e tornozelos do passador superaram `0,68` de confiança; no giro do chute, o **tornozelo esquerdo** caiu para `0,36` (marcado em vermelho) por borramento de movimento e oclusão parcial.
- **Segmentação (`yolo26n-seg.pt`):** a comparação entre caixa delimitadora e máscara mostrou que entre **31,4% e 53,3%** dos pixels dentro das caixas correspondiam ao fundo (gramado, linha lateral e sombra), confirmando a vantagem da máscara para destacar o atleta e filtrar a profundidade.

<p align="center">
  <img src="pose_3_momentos.png" alt="Estimação de pose nos três momentos do passe" width="90%">
</p>

<p align="center">
  <img src="comparacao_bbox_vs_mascara.png" alt="Comparação entre caixa delimitadora e máscara de segmentação" width="75%">
</p>

### 4. Estimativa de Profundidade Monocular (`yolo26n-depth.pt`)

| Quadro | Momento | Passador (`ID 2`) | Recebedor (`ID 8`) | Diferença | Mais próximo da câmera |
| :---: | :--- | :---: | :---: | :---: | :--- |
| `30` | Saída da bola | `4,66 m` | `6,42 m` | `1,76 m` | Passador (`ID 2`) |
| `54` | Durante o trajeto | `4,97 m` | `6,74 m` | `1,77 m` | Passador (`ID 2`) |
| `78` | Recepção da bola | `4,79 m` | `6,26 m` | `1,47 m` | Passador (`ID 2`) |

<p align="center">
  <img src="profundidade_3_quadros.png" alt="Quadros RGB e mapas de profundidade coloridos" width="95%">
</p>

> Os valores absolutos em metros sofrem compressão de escala por se tratar de estimativa monocular em câmera aberta de estádio (sem calibração intrínseca da lente), mas a **ordem relativa de proximidade** (`ID 2` mais perto que `ID 8`) manteve-se consistente nos três quadros.

---

## ⚙️ Instalação e Execução

### Pré-requisitos
- Python 3.10+ (testado em Python 3.13)
- `ffmpeg` instalado no sistema (para conversão do vídeo final em H.264)

### 1. Instalar as dependências
```bash
pip install -U ultralytics opencv-python numpy pandas matplotlib lap
```

### 2. Executar o pipeline
Ajuste os caminhos `VIDEO_ENTRADA` e `PASTA_SAIDA` no topo do arquivo `analise_passe.py` caso o vídeo esteja em outra pasta e execute:

```bash
python analise_passe.py
```

---

## 📁 Estrutura dos Arquivos Entregues

```text
.
├── analise_passe.py                 # Script principal com todo o pipeline integrado
├── Trabalho_Prático_2.ipynb         # Notebook do Google Colab usado nos testes e etapas
├── README.md                        # Documentação do projeto
├── RELATORIO.md                     # Relatório breve em Markdown
├── relatorio_visual.html            # Versão visual do relatório (pronta para exportar em PDF)
├── resultados.csv                   # Tabela oficial com os resultados do passe
├── tabela_profundidade.csv          # Mediana das profundidades por jogador
├── lance_original_avaliacao.mp4     # Trecho original utilizado na avaliação
├── replay_anotado.mp4               # Replay anotado final em H.264
├── pose_3_momentos.png              # Pose do passador: preparação, chute e finalização
├── comparacao_bbox_vs_mascara.png   # Comparação caixa delimitadora vs. máscara
├── profundidade_q30.png             # RGB + mapa de profundidade (saída)
├── profundidade_q54.png             # RGB + mapa de profundidade (trajeto)
├── profundidade_q78.png             # RGB + mapa de profundidade (recepção)
└── profundidade_3_quadros.png       # Painel completo com os três mapas de profundidade
```

---

## ⚠️ Principal Dificuldade Observada

A maior limitação do pipeline foi a **oclusão da bola junto aos pés e meias brancas dos atletas**. No trecho de avaliação, o detector só manteve rastreamento contínuo da bola a partir do quadro `37` e voltou a falhar nos quadros `80, 81, 82, 83 e 85` (na chegada ao `ID 8`). A combinação de alta resolução (`imgsz=1280`), filtro de continuidade espacial, interpolação linear e cruzamento com os tornozelos da pose permitiu recuperar o lance completo com erro máximo de 3 quadros.
