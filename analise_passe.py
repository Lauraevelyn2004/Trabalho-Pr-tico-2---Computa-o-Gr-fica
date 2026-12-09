import os
import csv
import shutil
import subprocess
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import ultralytics
from ultralytics import YOLO

# =========================
# CONFIGURAÇÕES PRINCIPAIS
# =========================
VIDEO_ENTRADA = "/content/trechos/avaliacao.mp4"
PASTA_SAIDA = "/content/entrega"

PESO_DET = "yolo26n.pt"
PESO_POSE = "yolo26n-pose.pt"
PESO_SEG = "yolo26n-seg.pt"
PESO_DEPTH = "yolo26n-depth.pt"
RASTREADOR = "bytetrack.yaml"

IMGSZ = 1280
CONF_JOGADOR = 0.25
CONF_BOLA = 0.10

PONTOS_PERNAS = {
    11: "Quadril Esq",
    12: "Quadril Dir",
    13: "Joelho Esq",
    14: "Joelho Dir",
    15: "Tornozelo Esq",
    16: "Tornozelo Dir",
}
CONEXOES_PERNAS = [(11, 13), (13, 15), (12, 14), (14, 16), (11, 12)]


def calcular_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    areaA = max(1, (boxA[2] - boxA[0]) * (boxA[3] - boxA[1]))
    areaB = max(1, (boxB[2] - boxB[0]) * (boxB[3] - boxB[1]))
    return inter / float(areaA + areaB - inter)


def buscar_caixa(jogadores_quadro, track_id):
    for tid, x1, y1, x2, y2 in jogadores_quadro:
        if tid == track_id:
            return (x1, y1, x2, y2)
    return None


def filtrar_trajetoria_bola(candidatos_bola):
    """Agrupa detecções contínuas no espaço-tempo e descarta falsos positivos."""
    cadeias = []
    for i, cands in enumerate(candidatos_bola):
        usados = set()
        for cadeia in sorted(cadeias, key=len, reverse=True):
            ult_q, ux, uy, _, _ = cadeia[-1]
            dt = i - ult_q
            if 1 <= dt <= 10:
                dist_max = min(220.0, 35.0 + 45.0 * dt)
                melhor_idx = None
                melhor_dist = dist_max
                for idx_c, (cx, cy, r, conf) in enumerate(cands):
                    if idx_c in usados:
                        continue
                    d = np.hypot(cx - ux, cy - uy)
                    if d < melhor_dist:
                        melhor_dist = d
                        melhor_idx = idx_c
                if melhor_idx is not None:
                    cx, cy, r, conf = cands[melhor_idx]
                    cadeia.append((i, cx, cy, r, conf))
                    usados.add(melhor_idx)
        for idx_c, (cx, cy, r, conf) in enumerate(cands):
            if idx_c not in usados:
                cadeias.append([(i, cx, cy, r, conf)])

    if not cadeias:
        return []

    resumo = []
    for c in cadeias:
        xs = [p[1] for p in c]
        ys = [p[2] for p in c]
        desloc = float(np.hypot(max(xs) - min(xs), max(ys) - min(ys)))
        soma_conf = sum(p[4] for p in c)
        resumo.append((c, len(c), desloc, soma_conf))

    em_movimento = [item for item in resumo if item[1] >= 10 and item[2] >= 120]
    if not em_movimento:
        em_movimento = resumo
    em_movimento.sort(key=lambda item: item[3], reverse=True)
    return em_movimento[0][0]


def estimar_pose_jogador(modelo_pose, frame, caixa, escala=4):
    h_img, w_img = frame.shape[:2]
    x1, y1, x2, y2 = caixa
    bw, bh = x2 - x1, y2 - y1
    pad_x = max(25, int(bw * 0.6))
    pad_y = max(25, int(bh * 0.4))

    rx1 = max(0, x1 - pad_x)
    ry1 = max(0, y1 - pad_y)
    rx2 = min(w_img, x2 + pad_x)
    ry2 = min(h_img, y2 + pad_y)

    recorte = frame[ry1:ry2, rx1:rx2]
    if recorte.size == 0:
        return None
    recorte_ampliado = cv2.resize(recorte, None, fx=escala, fy=escala, interpolation=cv2.INTER_CUBIC)

    res = modelo_pose.predict(recorte_ampliado, conf=0.15, imgsz=640, verbose=False)[0]
    if res.keypoints is None or len(res.keypoints.xy) == 0:
        return None

    cx_alvo = ((x1 + x2) / 2.0 - rx1) * escala
    cy_alvo = ((y1 + y2) / 2.0 - ry1) * escala
    caixas_pose = res.boxes.xyxy.cpu().numpy()

    melhor_i = 0
    menor_dist = float("inf")
    for idx_p, (px1, py1, px2, py2) in enumerate(caixas_pose):
        d = np.hypot((px1 + px2) / 2.0 - cx_alvo, (py1 + py2) / 2.0 - cy_alvo)
        if d < menor_dist:
            menor_dist = d
            melhor_i = idx_p

    pts_xy = res.keypoints.xy[melhor_i].cpu().numpy()
    pts_conf = res.keypoints.conf[melhor_i].cpu().numpy() if res.keypoints.conf is not None else np.ones(17)

    resultado = {}
    for idx_kpt in PONTOS_PERNAS:
        kx = rx1 + pts_xy[idx_kpt][0] / escala
        ky = ry1 + pts_xy[idx_kpt][1] / escala
        kc = float(pts_conf[idx_kpt])
        resultado[idx_kpt] = (kx, ky, kc)
    return resultado


def obter_mascara_jogador(res_seg, caixa_alvo, h_img, w_img):
    if res_seg.boxes is None or res_seg.masks is None or len(res_seg.boxes) == 0:
        return None
    caixas_seg = res_seg.boxes.xyxy.cpu().numpy()
    melhor_iou = 0.0
    melhor_idx = None
    for idx_s, c_seg in enumerate(caixas_seg):
        iou = calcular_iou(caixa_alvo, c_seg)
        if iou > melhor_iou:
            melhor_iou = iou
            melhor_idx = idx_s
    if melhor_idx is None or melhor_iou < 0.25:
        return None
    mascara = np.zeros((h_img, w_img), dtype=np.uint8)
    poligono = res_seg.masks.xy[melhor_idx]
    if len(poligono) > 0:
        cv2.fillPoly(mascara, [poligono.astype(np.int32)], 1)
    return mascara


def colorir_profundidade(mapa_prof):
    try:
        from ultralytics.utils.plotting import colorize_depth
        return colorize_depth(mapa_prof, cmap="inferno", mode="disparity")
    except Exception:
        valido = mapa_prof > 0
        inv = np.zeros_like(mapa_prof, dtype=np.float32)
        inv[valido] = 1.0 / np.clip(mapa_prof[valido], 0.1, None)
        if np.any(valido):
            p2, p98 = np.percentile(inv[valido], [2, 98])
            norm = np.clip((inv - p2) / max(p98 - p2, 1e-6), 0, 1)
        else:
            norm = np.zeros_like(inv)
        img_u8 = (norm * 255).astype(np.uint8)
        colorido = cv2.applyColorMap(img_u8, cv2.COLORMAP_INFERNO)
        colorido[~valido] = 0
        return colorido


def main():
    os.makedirs(PASTA_SAIDA, exist_ok=True)
    print(f"Ultralytics: {ultralytics.__version__} | OpenCV: {cv2.__version__}")
    print(f"Processando: {VIDEO_ENTRADA}")

    modelo_track = YOLO(PESO_DET)
    modelo_bola = YOLO(PESO_DET)
    modelo_pose = YOLO(PESO_POSE)
    modelo_seg = YOLO(PESO_SEG)
    modelo_depth = YOLO(PESO_DEPTH)

    cap = cv2.VideoCapture(VIDEO_ENTRADA)
    fps = cap.get(cv2.CAP_PROP_FPS)
    largura = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    altura = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    quadros = []
    jogadores_por_quadro = []
    candidatos_bola = []

    # 1. Leitura, rastreamento de jogadores e detecção da bola
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        quadros.append(frame.copy())

        res_jog = modelo_track.track(
            frame,
            persist=True,
            tracker=RASTREADOR,
            classes=[0],
            conf=CONF_JOGADOR,
            imgsz=IMGSZ,
            verbose=False,
        )[0]

        lista_jog = []
        if res_jog.boxes is not None and res_jog.boxes.id is not None:
            caixas = res_jog.boxes.xyxy.cpu().numpy()
            ids = res_jog.boxes.id.int().cpu().numpy()
            for caixa, tid in zip(caixas, ids):
                x1, y1, x2, y2 = map(int, caixa)
                lista_jog.append((int(tid), x1, y1, x2, y2))
        jogadores_por_quadro.append(lista_jog)

        res_b = modelo_bola.predict(
            frame, classes=[32], conf=CONF_BOLA, imgsz=IMGSZ, verbose=False
        )[0]
        cands = []
        if res_b.boxes is not None and len(res_b.boxes) > 0:
            caixas_b = res_b.boxes.xyxy.cpu().numpy()
            confs_b = res_b.boxes.conf.cpu().numpy()
            for (bx1, by1, bx2, by2), conf in zip(caixas_b, confs_b):
                cx = (bx1 + bx2) / 2.0
                cy = (by1 + by2) / 2.0
                raio = max(5.0, max(bx2 - bx1, by2 - by1) / 2.0)
                if 0.22 * altura <= cy <= 0.86 * altura and raio <= 30:
                    cands.append((cx, cy, raio, float(conf)))
        candidatos_bola.append(cands)

    cap.release()
    n = len(quadros)

    # 2. Filtragem da trajetória e interpolação de lacunas
    cadeia = filtrar_trajetoria_bola(candidatos_bola)
    bola_detectada = [None] * n
    for q, cx, cy, r, conf in cadeia:
        bola_detectada[q] = (int(cx), int(cy), int(r))

    bola_final = list(bola_detectada)
    bola_status = ["detectada" if b is not None else "perdida" for b in bola_detectada]
    validos = [i for i, b in enumerate(bola_detectada) if b is not None]

    for k in range(len(validos) - 1):
        i1, i2 = validos[k], validos[k + 1]
        if i2 - i1 > 1:
            x1, y1, r1 = bola_detectada[i1]
            x2, y2, r2 = bola_detectada[i2]
            for j in range(i1 + 1, i2):
                t = (j - i1) / (i2 - i1)
                bola_final[j] = (
                    int(x1 + t * (x2 - x1)),
                    int(y1 + t * (y2 - y1)),
                    int(r1 + t * (r2 - r1)),
                )
                bola_status[j] = "interpolada"

    # 3. Identificação automática do passe (bola + IDs + pose)
    resultado_passe = "concluido"
    id_passador = None
    id_recebedor = None
    quadro_saida = None
    quadro_recepcao = None
    pose_passador = {}

    if len(validos) < 10:
        resultado_passe = "inconclusivo: poucas detecções válidas da bola"
    else:
        q0 = validos[0]
        q_vel = min(q0 + 5, validos[-1])
        vx = (bola_final[q_vel][0] - bola_final[q0][0]) / max(1, q_vel - q0)
        vy = (bola_final[q_vel][1] - bola_final[q0][1]) / max(1, q_vel - q0)

        # Passador: jogador com pés mais próximos da origem projetada da bola
        px_origem = bola_final[q0][0] - 3.0 * vx
        py_origem = bola_final[q0][1] - 3.0 * vy
        melhor_d = float("inf")
        for tid, x1, y1, x2, y2 in jogadores_por_quadro[q0]:
            d = np.hypot((x1 + x2) / 2.0 - px_origem, y2 - py_origem)
            if d < melhor_d:
                melhor_d = d
                id_passador = tid

        # Estima a pose do passador na janela ao redor do início do passe
        q_pose_ini = max(0, q0 - 15)
        q_pose_fim = min(n - 1, q0 + 10)
        for q in range(q_pose_ini, q_pose_fim + 1):
            caixa_p = buscar_caixa(jogadores_por_quadro[q], id_passador)
            if caixa_p is not None:
                pose_passador[q] = estimar_pose_jogador(modelo_pose, quadros[q], caixa_p)

        # Estima o quadro de saída combinando projeção reversa da bola + tornozelos da pose
        melhor_q_saida = q0
        menor_dist_pe = float("inf")
        for q in range(max(0, q0 - 12), q0 + 1):
            caixa_p = buscar_caixa(jogadores_por_quadro[q], id_passador)
            if caixa_p is None:
                continue
            bx_proj = bola_final[q0][0] - vx * (q0 - q)
            by_proj = bola_final[q0][1] - vy * (q0 - q)

            pontos_pe = []
            pts_pose = pose_passador.get(q)
            if pts_pose is not None:
                for k_tornozelo in (15, 16):
                    tx, ty, tc = pts_pose[k_tornozelo]
                    if tc >= 0.25:
                        pontos_pe.append((tx, ty))
            if not pontos_pe:
                x1, y1, x2, y2 = caixa_p
                pontos_pe.append(((x1 + x2) / 2.0, float(y2)))

            d_min = min(np.hypot(bx_proj - px, by_proj - py) for px, py in pontos_pe)
            if d_min < menor_dist_pe:
                menor_dist_pe = d_min
                melhor_q_saida = q

        quadro_saida = melhor_q_saida

        # Recebedor e quadro de recepção: primeiro atleta != passador a entrar em contato
        busca_ini = max(q0, quadro_saida + 8)
        menor_dist_geral = float("inf")
        cand_recebedor = None
        for q in range(busca_ini, n):
            if bola_final[q] is None:
                continue
            bx, by, _ = bola_final[q]
            for tid, x1, y1, x2, y2 in jogadores_por_quadro[q]:
                if tid == id_passador:
                    continue
                d = np.hypot(bx - (x1 + x2) / 2.0, by - y2)
                if d < menor_dist_geral:
                    menor_dist_geral = d
                    cand_recebedor = tid

        if cand_recebedor is None or menor_dist_geral > 65.0:
            resultado_passe = "inconclusivo: bola não alcançou recebedor dentro do limiar"
        else:
            id_recebedor = cand_recebedor
            dist_rec = []
            for q in range(busca_ini, n):
                if bola_final[q] is None:
                    continue
                caixa_r = buscar_caixa(jogadores_por_quadro[q], id_recebedor)
                if caixa_r is None:
                    continue
                bx, by, _ = bola_final[q]
                x1, y1, x2, y2 = caixa_r
                d = np.hypot(bx - (x1 + x2) / 2.0, by - y2)
                dentro_zona = (x1 - 15 <= bx <= x2 + 15) and (y1 <= by <= y2 + 15)
                dist_rec.append((q, d, dentro_zona))

            contatos = [q for q, d, dentro in dist_rec if d <= 32.0 or dentro]
            if contatos:
                quadro_recepcao = contatos[0]
            elif dist_rec:
                quadro_recepcao = min(dist_rec, key=lambda item: item[1])[0]
            else:
                resultado_passe = "inconclusivo: recebedor perdido pelo rastreador"

    duracao_seg = (
        round((quadro_recepcao - quadro_saida) / fps, 3)
        if (resultado_passe == "concluido" and quadro_saida is not None and quadro_recepcao is not None)
        else ""
    )

    print("\n=== RESULTADO AUTOMÁTICO DO PASSE ===")
    print(f"Passador: ID {id_passador} | Saída: quadro {quadro_saida}")
    print(f"Recebedor: ID {id_recebedor} | Recepção: quadro {quadro_recepcao}")
    print(f"Duração estimada: {duracao_seg}s (FPS={fps:.2f}) | Resultado: {resultado_passe}")

    # Salva CSV oficial (colunas exigidas no item 8.4)
    caminho_csv = os.path.join(PASTA_SAIDA, "resultados.csv")
    with open(caminho_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "clipe", "id_passador", "id_recebedor",
            "quadro_saida", "quadro_recepcao", "duracao_segundos", "resultado"
        ])
        writer.writerow([
            os.path.basename(VIDEO_ENTRADA),
            id_passador if id_passador is not None else "",
            id_recebedor if id_recebedor is not None else "",
            quadro_saida if quadro_saida is not None else "",
            quadro_recepcao if quadro_recepcao is not None else "",
            duracao_seg,
            resultado_passe,
        ])

    # 4. Segmentação por quadro para o passador e o recebedor
    print("Gerando máscaras de segmentação para o replay...")
    mascaras_passador = [None] * n
    mascaras_recebedor = [None] * n
    for q in range(n):
        res_seg = modelo_seg.predict(
            quadros[q], classes=[0], conf=0.20, imgsz=IMGSZ, verbose=False
        )[0]
        if id_passador is not None:
            cp = buscar_caixa(jogadores_por_quadro[q], id_passador)
            if cp is not None:
                mascaras_passador[q] = obter_mascara_jogador(res_seg, cp, altura, largura)
        if id_recebedor is not None:
            cr = buscar_caixa(jogadores_por_quadro[q], id_recebedor)
            if cr is not None:
                mascaras_recebedor[q] = obter_mascara_jogador(res_seg, cr, altura, largura)

    # 5. Figuras de Pose (3 momentos) e Comparação Caixa vs. Máscara (sem corte de texto)
    if id_passador is not None and quadro_saida is not None:
        momentos_pose = [
            (max(0, quadro_saida - 4), "Preparação"),
            (quadro_saida, "Chute"),
            (min(n - 1, quadro_saida + 4), "Finalização"),
        ]
        for q_m, _ in momentos_pose:
            if q_m not in pose_passador:
                cp = buscar_caixa(jogadores_por_quadro[q_m], id_passador)
                if cp is not None:
                    pose_passador[q_m] = estimar_pose_jogador(modelo_pose, quadros[q_m], cp)

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        for ax, (qm, nome) in zip(axes, momentos_pose):
            img = quadros[qm].copy()
            cp = buscar_caixa(jogadores_por_quadro[qm], id_passador)
            pts = pose_passador.get(qm)
            if pts is not None:
                for a, b in CONEXOES_PERNAS:
                    xa, ya, ca = pts[a]
                    xb, yb, cb = pts[b]
                    if ca > 0.2 and cb > 0.2:
                        cor_l = (255, 255, 0) if (ca >= 0.5 and cb >= 0.5) else (0, 140, 255)
                        cv2.line(img, (int(xa), int(ya)), (int(xb), int(yb)), cor_l, 2)
                for _, (x, y, c) in pts.items():
                    if c > 0.15:
                        cor_p = (0, 255, 0) if c >= 0.5 else (0, 0, 255)
                        cv2.circle(img, (int(x), int(y)), 3, cor_p, -1)
            x1, y1, x2, y2 = cp
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            m = 75
            zoom = img[max(0, cy - m):min(altura, cy + m), max(0, cx - m):min(largura, cx + m)]
            ax.imshow(cv2.cvtColor(zoom, cv2.COLOR_BGR2RGB))
            ax.set_title(f"{nome} — Quadro {qm}", fontsize=13)
            ax.axis("off")
        plt.suptitle(f"Pose do Passador (ID {id_passador}) — Verde: conf >= 0.5 | Vermelho: baixa confiança", fontsize=13)
        plt.tight_layout()
        plt.savefig(os.path.join(PASTA_SAIDA, "pose_3_momentos.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)

        # Comparação Caixa vs. Máscara limpa
        q_comp = quadro_saida
        cp = buscar_caixa(jogadores_por_quadro[q_comp], id_passador)
        mp = mascaras_passador[q_comp]
        img_bbox = quadros[q_comp].copy()
        img_masc = quadros[q_comp].copy()
        x1, y1, x2, y2 = cp
        cv2.rectangle(img_bbox, (x1, y1), (x2, y2), (0, 255, 0), 2)
        if mp is not None:
            over = img_masc.copy()
            over[mp == 1] = (255, 90, 0)
            img_masc = cv2.addWeighted(img_masc, 0.45, over, 0.55, 0)
            contornos, _ = cv2.findContours(mp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img_masc, contornos, -1, (255, 255, 0), 1)

        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        m = 70
        z_bbox = img_bbox[max(0, cy - m):min(altura, cy + m), max(0, cx - m):min(largura, cx + m)]
        z_masc = img_masc[max(0, cy - m):min(altura, cy + m), max(0, cx - m):min(largura, cx + m)]

        fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
        axes[0].imshow(cv2.cvtColor(z_bbox, cv2.COLOR_BGR2RGB))
        axes[0].set_title(f"Quadro {q_comp} — Caixa delimitadora (ID {id_passador})", fontsize=12)
        axes[0].axis("off")
        axes[1].imshow(cv2.cvtColor(z_masc, cv2.COLOR_BGR2RGB))
        axes[1].set_title(f"Quadro {q_comp} — Máscara de segmentação (ID {id_passador})", fontsize=12)
        axes[1].axis("off")
        plt.tight_layout()
        plt.savefig(os.path.join(PASTA_SAIDA, "comparacao_bbox_vs_mascara.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)

    # 6. Três mapas de profundidade (saída, trajeto e recepção)
    if resultado_passe == "concluido":
        q_meio = (quadro_saida + quadro_recepcao) // 2
        momentos_depth = [
            (quadro_saida, "Saída da bola"),
            (q_meio, "Durante o trajeto"),
            (quadro_recepcao, "Recepção da bola"),
        ]
        reg_depth = []
        pares_depth = []
        for qd, mom in momentos_depth:
            frame = quadros[qd].copy()
            res_d = modelo_depth.predict(frame, imgsz=640, verbose=False)[0]
            mapa = np.squeeze(res_d.depth.data.cpu().numpy()).astype(np.float32)
            if mapa.shape != (altura, largura):
                mapa = cv2.resize(mapa, (largura, altura), interpolation=cv2.INTER_LINEAR)
            mapa_cor = colorir_profundidade(mapa)

            prof = {}
            for tid, masc_lista in [(id_passador, mascaras_passador), (id_recebedor, mascaras_recebedor)]:
                masc = masc_lista[qd]
                if masc is not None:
                    vals = mapa[(masc == 1) & (mapa > 0) & np.isfinite(mapa)]
                else:
                    cx1, cy1, cx2, cy2 = buscar_caixa(jogadores_por_quadro[qd], tid)
                    dx, dy = int((cx2 - cx1) * 0.25), int((cy2 - cy1) * 0.25)
                    reg = mapa[cy1 + dy:cy2 - dy, cx1 + dx:cx2 - dx]
                    vals = reg[(reg > 0) & np.isfinite(reg)]
                prof[tid] = float(np.median(vals)) if len(vals) > 0 else np.nan

            mais_perto = f"Passador (ID {id_passador})" if prof[id_passador] < prof[id_recebedor] else f"Recebedor (ID {id_recebedor})"
            reg_depth.append({
                "quadro": qd,
                "momento": mom,
                f"prof_passador_ID{id_passador}_m": round(prof[id_passador], 2),
                f"prof_recebedor_ID{id_recebedor}_m": round(prof[id_recebedor], 2),
                "diferenca_m": round(abs(prof[id_recebedor] - prof[id_passador]), 2),
                "mais_proximo_camera": mais_perto,
            })

            rgb_m = frame.copy()
            dep_m = mapa_cor.copy()
            for tid, cor, masc_lista in [
                (id_passador, (0, 255, 0), mascaras_passador),
                (id_recebedor, (255, 255, 0), mascaras_recebedor),
            ]:
                masc = masc_lista[qd]
                caixa = buscar_caixa(jogadores_por_quadro[qd], tid)
                if masc is not None:
                    conts, _ = cv2.findContours(masc, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(rgb_m, conts, -1, cor, 2)
                    cv2.drawContours(dep_m, conts, -1, (255, 255, 255), 2)
                if caixa is not None:
                    x1, y1, x2, y2 = caixa
                    txt = f"ID {tid}: {prof[tid]:.1f}m"
                    for alvo in (rgb_m, dep_m):
                        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
                        cv2.rectangle(alvo, (x1, max(0, y1 - th - 10)), (x1 + tw + 8, y1), (0, 0, 0), -1)
                        cv2.putText(alvo, txt, (x1 + 4, max(th, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.75, cor, 2)

            fig_i, ax_i = plt.subplots(1, 2, figsize=(16, 5.5))
            ax_i[0].imshow(cv2.cvtColor(rgb_m, cv2.COLOR_BGR2RGB))
            ax_i[0].set_title(f"RGB — Quadro {qd} ({mom})", fontsize=13)
            ax_i[0].axis("off")
            ax_i[1].imshow(cv2.cvtColor(dep_m, cv2.COLOR_BGR2RGB))
            ax_i[1].set_title(f"Profundidade — Quadro {qd} (mais quente = mais perto)", fontsize=13)
            ax_i[1].axis("off")
            plt.tight_layout()
            plt.savefig(os.path.join(PASTA_SAIDA, f"profundidade_q{qd}.png"), dpi=150, bbox_inches="tight")
            plt.close(fig_i)
            pares_depth.append((qd, mom, rgb_m, dep_m))

        df_depth = pd.DataFrame(reg_depth)
        df_depth.to_csv(os.path.join(PASTA_SAIDA, "tabela_profundidade.csv"), index=False)

        fig_all, ax_all = plt.subplots(3, 2, figsize=(16, 15))
        for row, (qd, mom, img_r, img_d) in enumerate(pares_depth):
            ax_all[row, 0].imshow(cv2.cvtColor(img_r, cv2.COLOR_BGR2RGB))
            ax_all[row, 0].set_title(f"Quadro {qd} ({mom}) — RGB", fontsize=12)
            ax_all[row, 0].axis("off")
            ax_all[row, 1].imshow(cv2.cvtColor(img_d, cv2.COLOR_BGR2RGB))
            ax_all[row, 1].set_title(f"Quadro {qd} ({mom}) — Profundidade", fontsize=12)
            ax_all[row, 1].axis("off")
        plt.tight_layout()
        plt.savefig(os.path.join(PASTA_SAIDA, "profundidade_3_quadros.png"), dpi=150, bbox_inches="tight")
        plt.close(fig_all)

    # 7. Renderização do Replay Anotado em MP4
    print("Renderizando replay anotado em MP4...")
    temp_mp4 = os.path.join(PASTA_SAIDA, "replay_temp.mp4")
    final_mp4 = os.path.join(PASTA_SAIDA, "replay_anotado.mp4")
    writer = cv2.VideoWriter(temp_mp4, cv2.VideoWriter_fourcc(*"mp4v"), fps, (largura, altura))

    for q in range(n):
        img = quadros[q].copy()

        # Destaque por segmentação (passador em azul-ciano, recebedor em magenta)
        if mascaras_passador[q] is not None:
            over = img.copy()
            over[mascaras_passador[q] == 1] = (255, 160, 0)
            img = cv2.addWeighted(img, 0.55, over, 0.45, 0)
            conts, _ = cv2.findContours(mascaras_passador[q], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, conts, -1, (255, 220, 0), 2)

        if mascaras_recebedor[q] is not None:
            over = img.copy()
            over[mascaras_recebedor[q] == 1] = (220, 0, 220)
            img = cv2.addWeighted(img, 0.55, over, 0.45, 0)
            conts, _ = cv2.findContours(mascaras_recebedor[q], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, conts, -1, (255, 120, 255), 2)

        # Caixas e IDs dos jogadores
        for tid, x1, y1, x2, y2 in jogadores_por_quadro[q]:
            if tid == id_passador:
                cor = (255, 220, 0)
                rotulo = f"ID {tid} (PASSADOR)"
                esp = 2
            elif tid == id_recebedor:
                cor = (255, 120, 255)
                rotulo = f"ID {tid} (RECEBEDOR)"
                esp = 2
            else:
                cor = (0, 200, 0)
                rotulo = f"ID {tid}"
                esp = 1
            cv2.rectangle(img, (x1, y1), (x2, y2), cor, esp)
            (tw, th), _ = cv2.getTextSize(rotulo, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.rectangle(img, (x1, max(0, y1 - th - 6)), (x1 + tw + 6, y1), (0, 0, 0), -1)
            cv2.putText(img, rotulo, (x1 + 3, max(th, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, cor, 2)

        # Esqueleto das pernas do passador nos quadros próximos ao chute
        pts = pose_passador.get(q)
        if pts is not None:
            for a, b in CONEXOES_PERNAS:
                xa, ya, ca = pts[a]
                xb, yb, cb = pts[b]
                if ca > 0.2 and cb > 0.2:
                    cor_l = (0, 255, 255) if (ca >= 0.5 and cb >= 0.5) else (0, 140, 255)
                    cv2.line(img, (int(xa), int(ya)), (int(xb), int(yb)), cor_l, 2)
            for _, (x, y, c) in pts.items():
                if c > 0.15:
                    cor_p = (0, 255, 0) if c >= 0.5 else (0, 0, 255)
                    cv2.circle(img, (int(x), int(y)), 3, cor_p, -1)

        # Trajetória da bola (amarelo = detectada | laranja = interpolada)
        for t in range(1, q + 1):
            if bola_final[t - 1] is not None and bola_final[t] is not None:
                p1 = (bola_final[t - 1][0], bola_final[t - 1][1])
                p2 = (bola_final[t][0], bola_final[t][1])
                if bola_status[t] == "detectada" and bola_status[t - 1] == "detectada":
                    cv2.line(img, p1, p2, (0, 255, 255), 3)
                else:
                    cv2.line(img, p1, p2, (0, 140, 255), 3)

        if bola_final[q] is not None:
            cx, cy, r = bola_final[q]
            if bola_status[q] == "detectada":
                cv2.circle(img, (cx, cy), r + 3, (0, 255, 255), -1)
            else:
                cv2.circle(img, (cx, cy), r + 4, (0, 140, 255), 3)

        # Painel de informações no topo esquerdo
        painel = img.copy()
        cv2.rectangle(painel, (15, 15), (730, 125), (15, 15, 15), -1)
        img = cv2.addWeighted(img, 0.30, painel, 0.70, 0)

        st_bola = bola_status[q].upper()
        cor_st = (0, 255, 255) if st_bola == "DETECTADA" else ((0, 165, 255) if st_bola == "INTERPOLADA" else (80, 80, 255))
        cv2.putText(img, f"Quadro: {q:02d}/{n-1}  |  Tempo: {q/fps:.2f}s", (28, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        cv2.putText(img, f"Bola: {st_bola}  (Amarelo=Detectada | Laranja=Interpolada)", (28, 76),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.60, cor_st, 2)

        if resultado_passe == "concluido":
            txt_res = f"Passador: ID {id_passador} (Saida Q{quadro_saida}) -> Recebedor: ID {id_recebedor} (Recepcao Q{quadro_recepcao}) | Duracao: {duracao_seg:.2f}s"
            cv2.putText(img, txt_res, (28, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (220, 255, 220), 2)

            # Aviso visual nos momentos exatos da saída e da recepção
            if quadro_saida <= q <= quadro_saida + 12:
                cv2.rectangle(img, (15, 138), (370, 180), (200, 130, 0), -1)
                cv2.putText(img, f"SAIDA DO PASSE (Quadro {quadro_saida})", (28, 167),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.70, (255, 255, 255), 2)
            elif q >= quadro_recepcao:
                cv2.rectangle(img, (15, 138), (475, 180), (160, 0, 160), -1)
                cv2.putText(img, f"RECEPCAO (Quadro {quadro_recepcao}) | {duracao_seg:.2f}s", (28, 167),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.70, (255, 255, 255), 2)

        writer.write(img)

    writer.release()

    # Converte para H.264 para abrir sem erro no Windows, PowerPoint e navegador
    subprocess.run(
        ["ffmpeg", "-y", "-i", temp_mp4, "-c:v", "libx264", "-pix_fmt", "yuv420p", final_mp4],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    os.remove(temp_mp4)
    shutil.copy("/content/analise_passe.py", os.path.join(PASTA_SAIDA, "analise_passe.py"))
    print(f"Arquivos gerados com sucesso em: {PASTA_SAIDA}")


if __name__ == "__main__":
    main()
