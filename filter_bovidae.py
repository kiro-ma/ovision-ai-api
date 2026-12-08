"""
filter_bovidae.py
-----------------
Filtra o dataset AP-10K localmente, copiando apenas imagens e labels de animais
das famílias Bovidae e Cervidae que possuem pose quadrupedal completa e em pé:
  - cabeça visível (nose + pelo menos 1 olho visíveis — crítico para inferir o pescoço);
  - tronco completo (neck/cernelha e root_of_tail/garupa visíveis);
  - membros íntegros (pelo menos 3 das 4 patas visíveis, sendo ao menos 1 pata dianteira
    e 1 cotovelo dianteiro visíveis, rejeitando close-ups de cabeça sem patas).

Além disso, aplica opcionalmente (ligado por padrão, somente no split `train`)
um balanceamento leve (oversampling 2x) para espécies mais próximas morfologicamente
de caprinos (`sheep`, `argali sheep`) sem duplicar o conjunto de validação (`valid`).

Uso:
    python filter_bovidae.py
    python filter_bovidae.py --ap10k-dir ../onevision-yolo/dataset_versions/ap-10k
    python filter_bovidae.py --no-oversample

Saída padrão:
    dataset_versions/ap-10k-bovidae/
        train/images/
        train/labels/
        valid/images/
        valid/labels/
        data.yaml
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

# ── Configuração Padrão ───────────────────────────────────────────────────────
DEFAULT_AP10K_DIR = Path("dataset_versions/ap-10k")
DEFAULT_OUT_DIR = Path("dataset_versions/ap-10k-bovidae")

SUPERCATEGORIAS_ALVO = {"Bovidae", "Cervidae"}

# Espécies morfologicamente mais próximas de caprinos recebem 1 cópia extra no TRAIN
# (nunca no VALID) para contrabalançar grandes bovinos (bison, buffalo, cow, moose).
ESPECIES_OVERSAMPLE_TRAIN = {"sheep", "argali sheep"}

# Índices dos keypoints no AP-10K (formato [x0, y0, v0, x1, y1, v1, ...])
IDX_EYES = (0, 1)                # L_Eye, R_Eye
IDX_NOSE = 2                     # Nose
IDX_NECK = 3                     # Neck (Cernelha)
IDX_ROOT_OF_TAIL = 4             # Root of tail (Garupa)
IDX_FRONT_ELBOWS = (6, 9)        # L_Elbow, R_Elbow
IDX_FRONT_PAWS = (7, 10)         # L_F_Paw, R_F_Paw
IDX_PAWS = (7, 10, 13, 16)       # L_F_Paw, R_F_Paw, L_B_Paw, R_B_Paw

MIN_PAWS_VISIVEIS = 3
MIN_FRONT_PAWS_VISIVEIS = 1
MIN_FRONT_ELBOWS_VISIVEIS = 1
MIN_EYES_VISIVEIS = 1

# Sigmas OKS calibrados para o Estágio 2 (Bovidae/Caprinos):
# Maior rigidez na cabeça (olhos/nariz/pescoço) e membros dianteiros (ombros/cotovelos/patas).
KPT_OKS_SIGMAS_STAGE2 = [
    0.022, 0.022, 0.022,  # 0: L_Eye, 1: R_Eye, 2: Nose
    0.030, 0.048,         # 3: Neck (Cernelha), 4: Root of tail (Garupa)
    0.050, 0.026, 0.018,  # 5: L_Shoulder, 6: L_Elbow, 7: L_F_Paw
    0.050, 0.026, 0.018,  # 8: R_Shoulder, 9: R_Elbow, 10: R_F_Paw
    0.065, 0.030, 0.020,  # 11: L_Hip, 12: L_Knee, 13: L_B_Paw
    0.065, 0.030, 0.020,  # 14: R_Hip, 15: R_Knee, 16: R_B_Paw
]

# Como os diretórios train/ (8012 imgs) e valid/ (2003 imgs) no disco já estão
# particionados fisicamente, lemos os 3 arquivos do split1 (que cobrem 100% das
# 10.015 imagens do AP-10K sem triplicar contagens) e cruzamos com cada pasta.
ANNOTATION_FILES = [
    "ap10k-train-split1.json",
    "ap10k-val-split1.json",
    "ap10k-test-split1.json",
]


def construir_splits(ap10k_dir: Path, out_dir: Path) -> dict[str, dict[str, Path]]:
    return {
        "train": {
            "img_dir": ap10k_dir / "train" / "images",
            "lbl_dir": ap10k_dir / "train" / "labels",
            "out_img": out_dir / "train" / "images",
            "out_lbl": out_dir / "train" / "labels",
        },
        "valid": {
            "img_dir": ap10k_dir / "valid" / "images",
            "lbl_dir": ap10k_dir / "valid" / "labels",
            "out_img": out_dir / "valid" / "images",
            "out_lbl": out_dir / "valid" / "labels",
        },
    }


# ── Funções ───────────────────────────────────────────────────────────────────
def validar_anotacao_anatomica(keypoints: list) -> bool:
    """
    Verifica se a anotação possui geometria útil para biometria lateral com foco
    em cabeça/pescoço e membros dianteiros:
    - nose (idx 2) visível e pelo menos 1 olho (idxs 0, 1) visível
    - neck (cernelha/pescoço, idx 3) e root_of_tail (garupa, idx 4) visíveis
    - pelo menos 3 das 4 patas visíveis, incluindo >= 1 pata dianteira e >= 1 cotovelo dianteiro
    """
    if not keypoints or len(keypoints) < 51:
        return False

    nose_visivel = keypoints[IDX_NOSE * 3 + 2] > 0
    olhos_visiveis = sum(1 for idx in IDX_EYES if keypoints[idx * 3 + 2] > 0)
    neck_visivel = keypoints[IDX_NECK * 3 + 2] > 0
    tail_visivel = keypoints[IDX_ROOT_OF_TAIL * 3 + 2] > 0
    patas_visiveis = sum(1 for idx in IDX_PAWS if keypoints[idx * 3 + 2] > 0)
    patas_diant_visiveis = sum(1 for idx in IDX_FRONT_PAWS if keypoints[idx * 3 + 2] > 0)
    cotovelos_diant_visiveis = sum(1 for idx in IDX_FRONT_ELBOWS if keypoints[idx * 3 + 2] > 0)

    return (
        nose_visivel
        and (olhos_visiveis >= MIN_EYES_VISIVEIS)
        and neck_visivel
        and tail_visivel
        and (patas_visiveis >= MIN_PAWS_VISIVEIS)
        and (patas_diant_visiveis >= MIN_FRONT_PAWS_VISIVEIS)
        and (cotovelos_diant_visiveis >= MIN_FRONT_ELBOWS_VISIVEIS)
    )


def coletar_arquivos_filtrados(
    ap10k_dir: Path, split_cfg: dict[str, Path]
) -> tuple[dict[str, set[str]], dict[str, int], dict[str, int]]:
    """
    Varre os arquivos de anotação COCO do AP-10K e retorna um mapa `{file_name: {especies}}`
    presentes no split de disco que pertençam a Bovidae/Cervidae e atendam à regra estrita
    de visibilidade anatômica (cabeça + tronco + patas).
    """
    img_src_dir = split_cfg["img_dir"]
    arquivos_validos: dict[str, set[str]] = {}
    especie_count: dict[str, int] = defaultdict(int)
    stats = {"total_candidatas": 0, "rejeitadas_anatomia": 0, "aceitas": 0}

    img_annotations: dict[str, list[tuple[str, list]]] = defaultdict(list)

    for ann_file in ANNOTATION_FILES:
        ann_path = ap10k_dir / "annotations" / ann_file
        if not ann_path.exists():
            print(f"  [AVISO] Arquivo não encontrado: {ann_path}")
            continue

        with open(ann_path, encoding="utf-8") as f:
            data = json.load(f)

        cat_map = {
            c["id"]: (c["name"], c["supercategory"])
            for c in data["categories"]
        }
        cat_ids_alvo = {
            cid for cid, (_, supercat) in cat_map.items()
            if supercat in SUPERCATEGORIAS_ALVO
        }
        img_map = {img["id"]: img["file_name"] for img in data["images"]}

        for ann in data["annotations"]:
            if ann["category_id"] in cat_ids_alvo:
                fname = img_map.get(ann["image_id"])
                if fname and (img_src_dir / fname).exists():
                    nome_especie = cat_map[ann["category_id"]][0]
                    img_annotations[fname].append((nome_especie, ann.get("keypoints", [])))

    for fname, anns in img_annotations.items():
        stats["total_candidatas"] += 1
        anns_validas = [esp for esp, kpts in anns if validar_anotacao_anatomica(kpts)]

        # Rejeita também imagens com close-ups puros de cabeça misturados (0 patas visíveis)
        tem_closeup_sem_pata = any(
            sum(1 for idx in IDX_PAWS if kpts[idx * 3 + 2] > 0) == 0
            for _, kpts in anns if len(kpts) >= 51
        )

        if anns_validas and not tem_closeup_sem_pata:
            arquivos_validos[fname] = set(anns_validas)
            stats["aceitas"] += 1
            for esp in anns_validas:
                especie_count[esp] += 1
        else:
            stats["rejeitadas_anatomia"] += 1

    return arquivos_validos, especie_count, stats


def copiar_split(
    ap10k_dir: Path, split_name: str, split_cfg: dict[str, Path], oversample_caprine: bool = True
) -> dict[str, int]:
    """Limpa o diretório antigo e copia apenas imagens e labels aprovados no filtro estrito."""
    print("\n" + "-" * 64)
    print(f"  Processando split: {split_name.upper()}")
    print("-" * 64)

    arquivos_validos, especie_count, stats = coletar_arquivos_filtrados(ap10k_dir, split_cfg)
    print(f"  Imagens Bovidae/Cervidae no split        : {stats['total_candidatas']}")
    print(f"  Rejeitadas (sem cabeça/deitado/<3 patas) : {stats['rejeitadas_anatomia']}")
    print(f"  Aprovadas (cabeça + corpo inteiro em pé) : {stats['aceitas']}")
    print("\n  Espécies e contagem de instâncias válidas (antes de balanceamento):")
    for esp, qtd in sorted(especie_count.items(), key=lambda x: -x[1]):
        tag = " [oversample 2x no train]" if (split_name == "train" and oversample_caprine and esp in ESPECIES_OVERSAMPLE_TRAIN) else ""
        print(f"    {esp:<22} {qtd:>5} anotações{tag}")

    img_src_dir = split_cfg["img_dir"]
    lbl_src_dir = split_cfg["lbl_dir"]
    out_img_dir = split_cfg["out_img"]
    out_lbl_dir = split_cfg["out_lbl"]

    # Remove arquivos antigos e caches do YOLO para garantir que imagens rejeitadas não permaneçam
    if out_img_dir.exists():
        shutil.rmtree(out_img_dir)
    if out_lbl_dir.exists():
        shutil.rmtree(out_lbl_dir)
    cache_file = out_lbl_dir.with_suffix(".cache")
    if cache_file.exists():
        cache_file.unlink()

    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    copiados, replicados, sem_label, sem_imagem = 0, 0, 0, 0

    for fname in sorted(arquivos_validos.keys()):
        img_src = img_src_dir / fname
        stem = Path(fname).stem
        ext = Path(fname).suffix
        lbl_src = lbl_src_dir / f"{stem}.txt"

        if not img_src.exists():
            sem_imagem += 1
            continue
        if not lbl_src.exists():
            sem_label += 1
            continue

        shutil.copy2(img_src, out_img_dir / fname)
        shutil.copy2(lbl_src, out_lbl_dir / f"{stem}.txt")
        copiados += 1

        # Oversampling leve apenas no TRAIN para espécies pequenas/similares a caprinos
        if split_name == "train" and oversample_caprine:
            especies_na_img = arquivos_validos[fname]
            if especies_na_img.intersection(ESPECIES_OVERSAMPLE_TRAIN):
                ov_stem = f"{stem}__ov1"
                shutil.copy2(img_src, out_img_dir / f"{ov_stem}{ext}")
                shutil.copy2(lbl_src, out_lbl_dir / f"{ov_stem}.txt")
                replicados += 1

    print(f"\n  OK Copiados (originais) : {copiados} pares imagem+label")
    if replicados:
        print(f"  OK Replicados (train)   : +{replicados} pares (total={copiados + replicados})")
    if sem_imagem:
        print(f"  AVISO Sem imagem        : {sem_imagem}")
    if sem_label:
        print(f"  AVISO Sem label         : {sem_label}")

    return {
        "copiados": copiados,
        "replicados": replicados,
        "total": copiados + replicados,
        "rejeitadas": stats["rejeitadas_anatomia"],
    }


def gerar_data_yaml(out_dir: Path) -> None:
    """
    Gera o data.yaml do subconjunto Bovidae + Cervidae com topologia quadrupedal
    e kpt_oks_sigmas nativo do Ultralytics 8.4+ priorizando cabeça/pescoço e membros dianteiros.
    """
    s = KPT_OKS_SIGMAS_STAGE2
    yaml_content = f"""# Dataset AP-10K estrito — famílias Bovidae e Cervidae (cabeça + corpo inteiro em pé)
# Exige nose, >= 1 olho, neck, root_of_tail, >= 3 patas (>= 1 pata e >= 1 cotovelo dianteiros)

train: ../train/images
val: ../valid/images

nc: 1
names: ['animal']

kpt_shape: [17, 3]
flip_idx: [1, 0, 2, 3, 4, 8, 9, 10, 5, 6, 7, 14, 15, 16, 11, 12, 13]

# Sigmas OKS customizados por keypoint (nativo Ultralytics PoseTrainer/PoseValidator)
# Maior rigidez na cabeça (olhos/nariz/pescoço) e membros dianteiros (ombros/cotovelos/patas)
kpt_oks_sigmas: [
  {s[0]:.3f}, {s[1]:.3f}, {s[2]:.3f},
  {s[3]:.3f}, {s[4]:.3f},
  {s[5]:.3f}, {s[6]:.3f}, {s[7]:.3f},
  {s[8]:.3f}, {s[9]:.3f}, {s[10]:.3f},
  {s[11]:.3f}, {s[12]:.3f}, {s[13]:.3f},
  {s[14]:.3f}, {s[15]:.3f}, {s[16]:.3f}
]

skeleton: [
  [0, 1], [0, 2], [1, 2],
  [2, 3],
  [3, 4],
  [3, 5], [5, 6], [6, 7],
  [3, 8], [8, 9], [9, 10],
  [4, 11], [11, 12], [12, 13],
  [4, 14], [14, 15], [15, 16]
]
"""
    out_yaml = out_dir / "data.yaml"
    out_yaml.write_text(yaml_content, encoding="utf-8")
    print(f"\n  OK data.yaml gerado em: {out_yaml}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Filtra o AP-10K para Bovidae/Cervidae com cabeça e membros dianteiros íntegros.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--ap10k-dir",
        type=Path,
        default=DEFAULT_AP10K_DIR,
        help="Diretório raiz do dataset AP-10K completo (contendo annotations/, train/ e valid/)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Diretório de saída do subconjunto filtrado Bovidae/Cervidae",
    )
    parser.add_argument(
        "--no-oversample",
        action="store_true",
        help="Desativa o oversampling 2x no split train para sheep e argali sheep",
    )
    return parser.parse_args()


# ── Execução ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    args = parse_args()
    ap10k_dir: Path = args.ap10k_dir
    out_dir: Path = args.out_dir
    oversample_ativo = not args.no_oversample

    if not ap10k_dir.exists():
        raise FileNotFoundError(
            f"Dataset AP-10K não encontrado em '{ap10k_dir.resolve()}'. "
            "Copie 'dataset_versions/ap-10k' para este repositório ou informe '--ap10k-dir <caminho>'."
        )

    print("=" * 64)
    print("  OVISION — AP-10K -> Filtro Estrito (Bovidae + Cervidae)")
    print(f"  Origem         : {ap10k_dir.resolve()}")
    print(f"  Saída          : {out_dir.resolve()}")
    print(f"  Oversample 2x  : {'Ativo (sheep/argali sheep no train)' if oversample_ativo else 'Desativado'}")
    print("=" * 64)

    splits = construir_splits(ap10k_dir, out_dir)
    resultados = {}
    for split_name, split_cfg in splits.items():
        resultados[split_name] = copiar_split(
            ap10k_dir, split_name, split_cfg, oversample_caprine=oversample_ativo
        )

    gerar_data_yaml(out_dir)

    print("\n" + "=" * 64)
    print("  RESUMO FINAL")
    print("=" * 64)
    for split_name, res in resultados.items():
        extra = f" (+{res['replicados']} oversample = {res['total']})" if res["replicados"] else ""
        print(f"  {split_name:<8}: {res['copiados']:>4} originais{extra} | {res['rejeitadas']} descartadas")
    print(f"\n  Dataset pronto em: {out_dir.resolve()}")
    print("  Próximo passo: python trainAP10k.py")
    print("=" * 64)
