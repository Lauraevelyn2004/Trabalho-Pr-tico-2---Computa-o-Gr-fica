# Trabalho Prático 2 — Replay de Futebol com OpenCV e Ultralytics YOLO

**Instituição:** IFSULDEMINAS — Campus Machado  
**Disciplina:** Computação Gráfica (Prof. Renan)  
**Integrantes:** Laura Evelyn Neves Oliveira, Integrante 2, Integrante 3  

## Sobre o projeto
Programa em Python que recebe um trecho curto de futebol e gera um replay anotado em MP4, integrando detecção de objetos, rastreamento de jogadores, estimação de pose no passador, segmentação de instâncias e estimativa de profundidade monocular.

## Versões, pesos e rastreador utilizados
- **Python:** 3.13
- **Ultralytics:** `8.4.231`
- **OpenCV:** `5.1.0`
- **Detecção (jogadores e bola):** `yolo26n.pt` (`imgsz=1280`, `conf=0.25` para jogadores e `conf=0.10` para bola)
- **Rastreamento:** modo `track` da Ultralytics com `bytetrack.yaml` e `persist=True`
- **Estimação de pose:** `yolo26n-pose.pt` (aplicado sobre recorte ampliado do passador)
- **Segmentação de instâncias:** `yolo26n-seg.pt` (`imgsz=1280`, `conf=0.20`)
- **Profundidade monocular:** `yolo26n-depth.pt` (`imgsz=640`)

## Instalação
```bash
pip install -U ultralytics opencv-python numpy pandas matplotlib lap
```
Também é necessário ter o `ffmpeg` instalado para converter o replay final para H.264.

## Como executar
1. Ajuste `VIDEO_ENTRADA` e `PASTA_SAIDA` no topo do arquivo `analise_passe.py`, apontando para o clipe de entrada.
2. Execute no terminal:
```bash
python analise_passe.py
```

## Arquivos gerados
- `replay_anotado.mp4`: vídeo anotado com caixas, IDs, trajetória da bola (amarelo = detectada, laranja = interpolada), pose do passador, destaque por segmentação e marcações de saída e recepção.
- `resultados.csv`: resultados finais do passe (`clipe, id_passador, id_recebedor, quadro_saida, quadro_recepcao, duracao_segundos, resultado`).
- `profundidade_q30.png`, `profundidade_q54.png`, `profundidade_q78.png` e `profundidade_3_quadros.png`: quadros RGB acompanhados dos mapas de profundidade coloridos.
- `tabela_profundidade.csv`: mediana das estimativas de profundidade do passador e do recebedor.
- `pose_3_momentos.png`: pose do passador nos momentos de preparação, chute e finalização.
- `comparacao_bbox_vs_mascara.png`: comparação no mesmo quadro entre caixa delimitadora e máscara sobreposta.
