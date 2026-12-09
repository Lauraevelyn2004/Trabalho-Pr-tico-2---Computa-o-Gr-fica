# Relatório — Trabalho Prático 2 de Computação Gráfica
**Replay de Futebol com OpenCV e Ultralytics YOLO**

**Integrantes:** Laura Evelyn Neves Oliveira, Integrante 2, Integrante 3  
**Professor:** Renan — IFSULDEMINAS, Campus Machado  

---

## 1. Trechos selecionados
Os dois trechos curtos foram extraídos do vídeo `2e57b9_0.mp4` (25 FPS, sem cortes de câmera durante o passe), disponibilizado pelo projeto de referência Roboflow Soccer AI:

- **Trecho de ajuste (`ajuste.mp4`):** intervalo de **10,5 s a 13,5 s** (74 quadros), usado para calibrar a resolução de entrada e o limiar de confiança da bola.
- **Trecho de avaliação (`avaliacao.mp4`):** intervalo de **15,0 s a 19,0 s** (100 quadros, numerados de `0` a `99`), mostrando um passe rasteiro pela direita entre dois jogadores de camisa branca, com a bola visível no gramado e a perna do passador nítida para a estimação de pose.

## 2. Ajuste da detecção e rastreamento
Com os parâmetros padrão do `yolo26n.pt` (`imgsz=640`, `conf=0.25`), a bola foi detectada em **41 de 74 quadros (55,4%)** no trecho de ajuste, porque ocupa poucos pixels na câmera aberta do estádio. Subindo a resolução para `imgsz=1280` e reduzindo o limiar da bola para `conf=0.10`, a detecção saltou para **65 de 74 quadros (87,8%)**.

Como a confiança mais baixa gerou falsos positivos em manchas brancas do campo, aplicamos um filtro de continuidade espacial que mantém apenas a trajetória coerente da bola entre quadros consecutivos.

Na avaliação, o rastreador `ByteTrack` (`persist=True`) manteve estáveis os IDs do passador (**ID 2**) e do recebedor (**ID 8**) durante todo o lance. A bola válida foi detectada diretamente em **58 de 100 quadros** (entre os quadros 37 e 99). Antes do quadro 37 ela permaneceu encoberta junto aos pés do passador; na chegada ao recebedor, faltou detecção direta nos quadros **80, 81, 82, 83 e 85**, preenchidos por interpolação linear e exibidos em **laranja** no replay (enquanto as detecções diretas aparecem em **amarelo**).

## 3. Estimação de pose e segmentação
O `yolo26n-pose.pt` foi executado sobre recortes ampliados ao redor do passador (`ID 2`). Nos três momentos (`pose_3_momentos.png`):
- **Preparação:** quadril, joelhos e tornozelos detectados com confiança acima de 0,68.
- **Chute:** no giro da perna sobre a bola, a confiança do tornozelo esquerdo caiu para **0,36** (destacado em vermelho) por borramento de movimento e oclusão parcial pela outra perna.
- **Finalização:** todas as articulações voltaram a passar de 0,93 de confiança enquanto a bola se afastava.

Na segmentação (`yolo26n-seg.pt`), cada máscara foi ligada ao ID do rastreamento por maior sobreposição (IoU). A comparação no mesmo quadro (`comparacao_bbox_vs_mascara.png`) mostra que a caixa retangular engloba gramado, linha lateral e sombra do jogador — entre **31,4% e 53,3%** dos pixels dentro das caixas do ID 2 e do ID 8 eram fundo.

![Pose nos 3 momentos](pose_3_momentos.png)

![Comparação caixa vs máscara](comparacao_bbox_vs_mascara.png)

## 4. Estimativa de profundidade monocular
Com o `yolo26n-depth.pt`, geramos mapas de profundidade nos quadros de saída, trajeto e recepção. Para reduzir a influência do fundo, a distância de cada jogador foi calculada pela **mediana** dos pixels válidos dentro da máscara:

| Quadro | Momento | Passador (ID 2) | Recebedor (ID 8) | Diferença | Mais próximo da câmera |
| :---: | :--- | :---: | :---: | :---: | :--- |
| 30 | Saída da bola | 4.66 m | 6.42 m | 1.76 m | Passador (ID 2) |
| 54 | Durante o trajeto | 4.97 m | 6.74 m | 1.77 m | Passador (ID 2) |
| 78 | Recepção da bola | 4.79 m | 6.26 m | 1.47 m | Passador (ID 2) |

Nos três quadros, o **passador (ID 2)** apareceu mais próximo da câmera do que o **recebedor (ID 8)**, condizente com a cena RGB. Os valores em metros ficam reduzidos em relação à distância real do estádio porque a estimativa monocular não conhece os parâmetros da lente nem a altura da câmera, comprimindo a escala em planos abertos.

![Mapas de profundidade nos 3 quadros](profundidade_3_quadros.png)

## 5. Lógica de identificação do passe e comparação com a marcação manual
O programa cruza trajetória filtrada, rastreamento e pose:
1. **Passador:** projeta a direção inicial da bola para trás e seleciona o atleta com os pés mais próximos da origem (`ID 2`).
2. **Saída da bola:** cruza a projeção reversa da bola com os tornozelos da pose do passador e escolhe o quadro de menor distância (`quadro 30`).
3. **Recebedor e recepção:** identifica o primeiro jogador diferente do passador a entrar em contato com a bola após o chute (`ID 8`, `quadro 78`).
4. **Duração:** calcula `(quadro_recepcao - quadro_saida) / FPS`. Se faltarem detecções decisivas, o passe é registrado como `inconclusivo`.

| Métrica | Referência manual | Sistema automático | Diferença / Erro |
| :--- | :---: | :---: | :---: |
| Passador | ID 2 (camisa branca) | ID 2 | Acertou |
| Recebedor | ID 8 (camisa branca) | ID 8 | Acertou |
| Quadro de saída | 32 | 30 | -2 quadros (0,08 s) |
| Quadro de recepção | 81 | 78 | -3 quadros (0,12 s) |
| Duração do passe | 1,96 s | 1,92 s | -0,04 s (2,0%) |

## 6. Dificuldade observada
A principal dificuldade foi a perda de detecção da bola quando ela encosta nos pés e meias brancas dos atletas. No clipe de avaliação, o detector só localizou a bola continuamente a partir do quadro 37 e voltou a falhar nos quadros 80 a 83 e 85, no domínio do ID 8. O aumento de resolução, o filtro de continuidade, a interpolação linear e o apoio da pose permitiram recuperar o passe completo, explicando o pequeno erro de 2 quadros na saída e 3 na recepção.
