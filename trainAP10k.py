"""
trainAP10k.py
-------------
Pipeline de treinamento em 2 ESTÁGIOS (Abordagem A — Ovision YOLO Pose v6)
para detecção de pose quadrupedal (17 keypoints AP-10K) otimizado para
caprinos/bovídeos e calibrado para GPUs de 8 GB VRAM (ex.: RTX 5060 no Windows).

Arquitetura do pipeline:
  - Estágio 1 (Base Quadrupedal — AP-10K completo, 8.012 treino / 2.003 val):
      Parte de `yolo11s-pose.pt` (pesos COCO, sem herdar vícios de checkpoints v2/v4)
      em `imgsz=640`, `batch=16` (~4,1 GiB VRAM) e sigmas OKS moderados para aprender
      rapidamente a anatomia quadrupedal geral (~1h00–1h20 para 60 épocas).
  - Estágio 2 (Especialização Cabeça + Membros Dianteiros — AP-10K Bovidae):
      Parte automaticamente do `best.pt` do Estágio 1 em `imgsz=1280`, `batch=4`
      (~4,8 GiB VRAM, evitando swap WDDM no Windows e mantendo batch efetivo=64 via nbs),
      `cache="ram"` e sigmas OKS mais rígidos na cabeça (olhos/focinho/cernelha) e
      nos membros dianteiros (~35–40 min para 100 épocas).

Modos de uso:
    # Pipeline completo (Estágio 1 -> Estágio 2 automático)
    python trainAP10k.py

    # Apenas Estágio 1 (base quadrupedal no AP-10K completo)
    python trainAP10k.py --stage 1

    # Apenas Estágio 2 (a partir de um checkpoint já treinado no Estágio 1)
    python trainAP10k.py --stage 2 --weights runs/pose/ovision-yolo/ap10k-base-v6-yolo11s/weights/best.pt

    # Retomar um estágio interrompido
    python trainAP10k.py --resume runs/pose/ovision-yolo/caprine-v6-head-front/weights/last.pt
"""

from __future__ import annotations

import argparse
import gc
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils import loss, metrics


# ── Sigmas OKS por Estágio (17 keypoints AP-10K) ─────────────────────────────
# 0: L_Eye, 1: R_Eye, 2: Nose, 3: Neck (Cernelha), 4: Root of tail (Garupa),
# 5..7: L_Shoulder, L_Elbow, L_F_Paw | 8..10: R_Shoulder, R_Elbow, R_F_Paw,
# 11..13: L_Hip, L_Knee, L_B_Paw     | 14..16: R_Hip, R_Knee, R_B_Paw

# Estágio 1 (AP-10K completo): sigmas moderados evitam saturação (vanishing gradient)
# durante a transição de topologia humana (COCO) para quadrupedal (AP-10K).
OKS_SIGMAS_STAGE1: tuple[float, ...] = (
    0.035, 0.035, 0.035,  # 0: L_Eye, 1: R_Eye, 2: Nose
    0.055, 0.065,         # 3: Neck, 4: Root of tail
    0.075, 0.055, 0.045,  # 5..7: Membro dianteiro E
    0.075, 0.055, 0.045,  # 8..10: Membro dianteiro D
    0.075, 0.055, 0.045,  # 11..13: Membro traseiro E
    0.075, 0.055, 0.045,  # 14..16: Membro traseiro D
)

# Estágio 2 (Bovidae/Caprinos em 1280px): maior rigidez na cabeça (pescoço) e
# nos membros dianteiros, mantendo a calibração validada nos membros traseiros.
OKS_SIGMAS_STAGE2: tuple[float, ...] = (
    0.022, 0.022, 0.022,  # 0: L_Eye, 1: R_Eye, 2: Nose (alta precisão facial -> pescoço)
    0.030, 0.048,         # 3: Neck (Cernelha), 4: Root of tail (Garupa)
    0.050, 0.026, 0.018,  # 5: L_Shoulder, 6: L_Elbow, 7: L_F_Paw
    0.050, 0.026, 0.018,  # 8: R_Shoulder, 9: R_Elbow, 10: R_F_Paw
    0.065, 0.030, 0.020,  # 11: L_Hip, 12: L_Knee, 13: L_B_Paw
    0.065, 0.030, 0.020,  # 14: R_Hip, 15: R_Knee, 16: R_B_Paw
)

CacheOption = Union[bool, str]


@dataclass
class ConfiguracaoEstagio:
    """Hiperparâmetros tipados para um estágio de treinamento YOLO Pose."""

    titulo: str
    model_source: str
    data_yaml: str
    pretrained: bool

    # Ciclo de treinamento e resolução
    epochs: int
    patience: int
    batch: int
    imgsz: int
    close_mosaic: int
    seed: int = 0

    # Pesos da função de perda (Loss)
    box: float = 7.5
    cls: float = 0.5
    pose: float = 16.0
    kobj: float = 2.5

    # Otimizador e agenda de Learning Rate
    optimizer: str = "AdamW"
    cos_lr: bool = True
    lr0: float = 0.0003
    lrf: float = 0.01
    weight_decay: float = 0.0005
    warmup_epochs: float = 3.0
    freeze: int = 0

    # Data Augmentation segura para biometria lateral
    auto_augment: Optional[str] = None
    mosaic: float = 0.35
    mixup: float = 0.0
    copy_paste: float = 0.0
    flipud: float = 0.0
    fliplr: float = 0.5
    degrees: float = 5.0
    translate: float = 0.1
    scale: float = 0.20
    shear: float = 2.0
    perspective: float = 0.0
    erasing: float = 0.15

    # Ajustes fotométricos
    hsv_h: float = 0.015
    hsv_s: float = 0.4
    hsv_v: float = 0.45

    # Hardware, cache, logging e saída
    device: str = "0"
    workers: int = 2
    cache: CacheOption = False
    amp: bool = True
    project: str = "ovision-yolo"
    name: str = "caprine-v6-head-front"
    exist_ok: bool = False
    save_period: int = -1
    plots: bool = True
    verbose: bool = True
    allow_vram_overflow: bool = False
    sigmas_oks: tuple[float, ...] = field(default_factory=lambda: OKS_SIGMAS_STAGE2)


def criar_config_estagio1(
    model_source: str = "yolo11s-pose.pt",
    data_yaml: str = "./dataset_versions/ap-10k/data.yaml",
    name: str = "ap10k-base-v6-yolo11s",
    **overrides: Any,
) -> ConfiguracaoEstagio:
    """Configuração padrão do Estágio 1: base quadrupedal no AP-10K completo @ 640px."""
    cfg = ConfiguracaoEstagio(
        titulo="ESTÁGIO 1 — BASE QUADRUPEDAL (AP-10K COMPLETO)",
        model_source=model_source,
        data_yaml=data_yaml,
        pretrained=not _eh_yaml(model_source),
        epochs=60,
        patience=25,
        batch=16,
        imgsz=640,
        close_mosaic=15,
        pose=12.0,
        kobj=2.0,
        lr0=0.0008,
        lrf=0.01,
        warmup_epochs=3.0,
        mosaic=0.5,
        scale=0.30,
        erasing=0.10,
        hsv_v=0.40,
        workers=4,
        cache=False,
        project="ovision-yolo",
        name=name,
        sigmas_oks=OKS_SIGMAS_STAGE1,
    )
    for k, v in overrides.items():
        if v is not None and hasattr(cfg, k):
            setattr(cfg, k, v)
    cfg.pretrained = not _eh_yaml(cfg.model_source)
    return cfg


def criar_config_estagio2(
    model_source: str,
    data_yaml: str = "./dataset_versions/ap-10k-bovidae/data.yaml",
    name: str = "caprine-v6-head-front",
    **overrides: Any,
) -> ConfiguracaoEstagio:
    """Configuração padrão do Estágio 2: especialização cabeça + membros dianteiros @ 1280px."""
    cfg = ConfiguracaoEstagio(
        titulo="ESTÁGIO 2 — ESPECIALIZAÇÃO BOVIDAE/CAPRINOS (1280px)",
        model_source=model_source,
        data_yaml=data_yaml,
        pretrained=not _eh_yaml(model_source),
        epochs=100,
        patience=35,
        batch=4,              # ~4,7 GiB VRAM em yolo11s @ 1280px (evita swap WDDM em 8 GB!)
        imgsz=1280,
        close_mosaic=35,
        pose=16.0,
        kobj=2.5,
        lr0=0.0003,
        lrf=0.01,
        warmup_epochs=3.0,
        mosaic=0.35,
        scale=0.20,
        erasing=0.15,
        hsv_v=0.45,
        workers=2,
        cache="ram",          # ~604 imgs (~2 GB RAM) cabem com folga e eliminam I/O de disco
        project="ovision-yolo",
        name=name,
        sigmas_oks=OKS_SIGMAS_STAGE2,
    )
    for k, v in overrides.items():
        if v is not None and hasattr(cfg, k):
            setattr(cfg, k, v)
    cfg.pretrained = not _eh_yaml(cfg.model_source)
    return cfg


def _eh_yaml(path_str: str) -> bool:
    return Path(path_str).suffix.lower() in {".yaml", ".yml"}


def _converter_device(device_str: str) -> Any:
    """Converte o identificador de dispositivo da CLI ('0', '0,1', 'cpu') para o formato do Ultralytics."""
    limpo = str(device_str).strip()
    if limpo.isdigit():
        return int(limpo)
    return limpo


def _normalizar_cache(valor: Union[bool, str]) -> CacheOption:
    """Normaliza a opção de cache ('false'/'none' -> False, 'ram' -> 'ram', 'disk' -> 'disk')."""
    if isinstance(valor, bool):
        return valor
    limpo = str(valor).strip().lower()
    if limpo in {"", "false", "0", "no", "none", "off"}:
        return False
    if limpo in {"true", "1", "yes", "ram"}:
        return "ram"
    if limpo == "disk":
        return "disk"
    raise ValueError(f"Valor inválido para '--cache': '{valor}'. Use 'false', 'ram' ou 'disk'.")


def _detectar_escala_modelo(model_source: str) -> str:
    """Infere a escala aproximada do modelo ('n', 's', 'm', 'l', 'x') pelo nome ou checkpoint."""
    nome = Path(model_source).name.lower()
    for escala in (
        "yolo11x", "yolo11l", "yolo11m", "yolo11s", "yolo11n",
        "yolov8x", "yolov8l", "yolov8m", "yolov8s", "yolov8n",
    ):
        if escala in nome:
            return escala[-1]

    ckpt_path = Path(model_source)
    if ckpt_path.exists() and ckpt_path.suffix.lower() == ".pt":
        try:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            modelo = ckpt.get("model")
            yaml_cfg = getattr(modelo, "yaml", {}) if modelo is not None else {}
            escala_ckpt = yaml_cfg.get("scale")
            if isinstance(escala_ckpt, str) and escala_ckpt:
                return escala_ckpt.lower()
        except Exception:
            pass
    return "s"


def validar_dispositivo_cuda(device_str: str) -> None:
    """Falha com orientação clara se GPU foi solicitada mas o PyTorch instalado for somente CPU."""
    if str(device_str).strip().lower() == "cpu":
        return
    if not torch.cuda.is_available():
        raise RuntimeError(
            f"GPU solicitada (device='{device_str}'), mas o PyTorch atual ({torch.__version__}) "
            "não possui suporte CUDA ativo (torch.cuda.is_available() == False).\n"
            "Para GPUs NVIDIA RTX 50xx (Blackwell), instale o PyTorch com CUDA 12.8 na .venv:\n"
            "    pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu128"
        )


def verificar_seguranca_vram(cfg: ConfiguracaoEstagio) -> None:
    """
    Proteção contra estouro silencioso de VRAM no Windows (WDDM shared memory paging).
    Em GPUs de 8 GB (ex.: RTX 5060), `yolo11s-pose @ 1280px` com `batch=8` reserva ~9 GiB,
    causando queda de ~17x na velocidade por step (~220s/época). Reduzindo para `batch=4`,
    o uso cai para ~4,7 GiB e o treino cai para ~23s/época, mantendo o mesmo batch efetivo (nbs=64).
    """
    if cfg.allow_vram_overflow or str(cfg.device).strip().lower() == "cpu":
        return
    if not torch.cuda.is_available():
        return

    dev_idx = 0
    dev_limpo = str(cfg.device).strip().split(",")[0]
    if dev_limpo.isdigit():
        dev_idx = int(dev_limpo)

    try:
        vram_gib = torch.cuda.get_device_properties(dev_idx).total_memory / (1024 ** 3)
        gpu_nome = torch.cuda.get_device_name(dev_idx)
    except Exception:
        return

    if vram_gib > 9.5:
        return

    escala = _detectar_escala_modelo(cfg.model_source)
    limite_batch: Optional[int] = None

    if escala in {"s", "m", "l", "x"}:
        if cfg.imgsz >= 1280:
            limite_batch = 4 if escala == "s" else 2
        elif cfg.imgsz >= 960:
            limite_batch = 8 if escala == "s" else 4
    elif escala == "n" and cfg.imgsz >= 1280:
        limite_batch = 8

    if limite_batch is not None and cfg.batch > limite_batch:
        print("=" * 78)
        print("  [GUARDA DE VRAM] Ajuste automático para evitar paginação WDDM no Windows!")
        print(f"  GPU detectada : {gpu_nome} ({vram_gib:.2f} GiB VRAM)")
        print(f"  Configuração  : escala='{escala}' | imgsz={cfg.imgsz} | batch solicitado={cfg.batch}")
        print(f"  Ação aplicada : batch ajustado {cfg.batch} -> {limite_batch} (mantém batch efetivo=64 via nbs)")
        print("  Dica          : use --allow-vram-overflow apenas se quiser desativar esta proteção.")
        print("=" * 78)
        cfg.batch = limite_batch


def configurar_oks_quadrupedes(sigmas: tuple[float, ...]) -> np.ndarray:
    """
    Atualiza IN-PLACE o vetor `OKS_SIGMA` em `ultralytics.utils.metrics` e `ultralytics.utils.loss`.
    """
    if len(sigmas) != 17:
        raise ValueError(f"Esperados exatamente 17 sigmas OKS (AP-10K), mas recebidos {len(sigmas)}.")

    sigmas_array = np.array(sigmas, dtype=metrics.OKS_SIGMA.dtype)
    metrics.OKS_SIGMA[:] = sigmas_array
    if hasattr(loss, "OKS_SIGMA"):
        loss.OKS_SIGMA[:] = sigmas_array
    return sigmas_array


def _registrar_callbacks(model: YOLO, sigmas: tuple[float, ...]) -> None:
    """
    Registra callbacks para:
    1. Garantir sincronização real dos sigmas OKS no `model.kpt_oks_sigmas`, `v8PoseLoss` e `PoseValidator`
       (na Ultralytics 8.4+, `model.kpt_oks_sigmas` vindo do data.yaml tem precedência sobre `OKS_SIGMA`).
    2. Exibir telemetria clara por época (tempo da época em segundos + Pose mAP50 / mAP50-95).
    """
    sigmas_list = [float(x) for x in sigmas]
    estado = {"t_epoch": time.perf_counter()}

    def on_pretrain_routine_end(trainer: Any) -> None:
        configurar_oks_quadrupedes(sigmas)
        if hasattr(trainer, "model") and trainer.model is not None:
            trainer.model.kpt_oks_sigmas = sigmas_list
            crit = getattr(trainer.model, "criterion", None)
            if crit is not None and hasattr(crit, "keypoint_loss"):
                dev = crit.keypoint_loss.sigmas.device
                dtype = crit.keypoint_loss.sigmas.dtype
                crit.keypoint_loss.sigmas = torch.as_tensor(sigmas_list, device=dev, dtype=dtype)
        if hasattr(trainer, "validator") and trainer.validator is not None:
            trainer.validator.sigma = np.array(sigmas_list, dtype=np.float32)

    def on_train_epoch_start(trainer: Any) -> None:
        estado["t_epoch"] = time.perf_counter()

    def on_fit_epoch_end(trainer: Any) -> None:
        dt = time.perf_counter() - estado["t_epoch"]
        epoch_atual = int(getattr(trainer, "epoch", 0)) + 1
        total_epocas = int(getattr(trainer, "epochs", 0))
        metricas = getattr(trainer, "metrics", {}) or {}
        pose_map50 = metricas.get("metrics/mAP50(P)")
        pose_map50_95 = metricas.get("metrics/mAP50-95(P)")
        box_map50 = metricas.get("metrics/mAP50(B)")
        if pose_map50 is not None and pose_map50_95 is not None:
            box_str = f" | Box mAP50={box_map50:.4f}" if box_map50 is not None else ""
            if epoch_atual <= total_epocas:
                prefixo = f"Época {epoch_atual:03d}/{total_epocas:03d} ({dt:5.1f}s)"
            else:
                prefixo = "Avaliação Final (best.pt)"
            print(
                f"[Ovision] {prefixo} | "
                f"Pose mAP50={pose_map50:.4f} | Pose mAP50-95={pose_map50_95:.4f}{box_str}"
            )

    model.add_callback("on_pretrain_routine_end", on_pretrain_routine_end)
    model.add_callback("on_train_epoch_start", on_train_epoch_start)
    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)


def validar_estagio(cfg: ConfiguracaoEstagio) -> None:
    """Valida caminhos e hiperparâmetros antes de inicializar o treino."""
    data_path = Path(cfg.data_yaml)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Arquivo data.yaml não encontrado: '{data_path}'. "
            f"Execute 'python filter_bovidae.py' ou informe um caminho válido."
        )

    model_path = Path(cfg.model_source)
    if ("/" in cfg.model_source or "\\" in cfg.model_source) and not model_path.exists():
        raise FileNotFoundError(f"Arquivo de modelo/checkpoint não encontrado: '{model_path}'.")

    if cfg.epochs <= 0:
        raise ValueError(f"'epochs' deve ser maior que zero (recebido: {cfg.epochs}).")
    if cfg.imgsz <= 0 or cfg.imgsz % 32 != 0:
        raise ValueError(f"'imgsz' deve ser positivo e múltiplo de 32 (recebido: {cfg.imgsz}).")
    if cfg.close_mosaic < 0 or cfg.close_mosaic > cfg.epochs:
        raise ValueError(f"'close_mosaic' ({cfg.close_mosaic}) deve estar entre 0 e 'epochs' ({cfg.epochs}).")


def exibir_resumo_estagio(cfg: ConfiguracaoEstagio) -> None:
    """Imprime resumo claro das configurações efetivas do estágio."""
    s = cfg.sigmas_oks
    print("=" * 78)
    print(f"  OVISION YOLO POSE — {cfg.titulo}")
    print("=" * 78)
    print(f"  Modelo / Pesos        : {cfg.model_source} (pretrained={cfg.pretrained})")
    print(f"  Dataset (data.yaml)   : {cfg.data_yaml}")
    print(f"  Ciclo de treino       : epochs={cfg.epochs} | patience={cfg.patience} | close_mosaic={cfg.close_mosaic}")
    print(f"  Resolução / Lote      : imgsz={cfg.imgsz} | batch={cfg.batch} | amp={cfg.amp}")
    print(f"  Otimizador / LR       : {cfg.optimizer} | lr0={cfg.lr0} | lrf={cfg.lrf} | cos_lr={cfg.cos_lr} | warmup={cfg.warmup_epochs}")
    print(f"  Pesos de Loss         : box={cfg.box} | cls={cfg.cls} | pose={cfg.pose} | kobj={cfg.kobj}")
    print(f"  Sigmas OKS (Cabeça)   : Eyes=({s[0]:.3f},{s[1]:.3f}) Nose={s[2]:.3f} Neck={s[3]:.3f} Tail={s[4]:.3f}")
    print(f"  Sigmas OKS (Membros)  : Front=({s[5]:.3f},{s[6]:.3f},{s[7]:.3f}) | Back=({s[11]:.3f},{s[12]:.3f},{s[13]:.3f})")
    print(f"  Augmentation lateral  : mosaic={cfg.mosaic} | fliplr={cfg.fliplr} | scale={cfg.scale} | erasing={cfg.erasing} | hsv_v={cfg.hsv_v}")
    print(f"  Hardware / Saída      : device={cfg.device} | workers={cfg.workers} | cache={cfg.cache} | out={cfg.project}/{cfg.name}")
    print("=" * 78)


def executar_estagio(cfg: ConfiguracaoEstagio) -> Path:
    """Executa um estágio de treinamento e retorna o caminho do `best.pt` gerado."""
    validar_estagio(cfg)
    validar_dispositivo_cuda(cfg.device)
    verificar_seguranca_vram(cfg)
    configurar_oks_quadrupedes(cfg.sigmas_oks)
    exibir_resumo_estagio(cfg)

    model = YOLO(cfg.model_source, task="pose")
    _registrar_callbacks(model, cfg.sigmas_oks)

    model.train(
        data=cfg.data_yaml,
        pretrained=cfg.pretrained,

        # ── Ciclo de Treino e Resolução ───────────────────────────────────────
        epochs=cfg.epochs,
        patience=cfg.patience,
        batch=cfg.batch,
        imgsz=cfg.imgsz,
        close_mosaic=cfg.close_mosaic,
        seed=cfg.seed,

        # ── Pesos da Função de Loss ───────────────────────────────────────────
        box=cfg.box,
        cls=cfg.cls,
        pose=cfg.pose,
        kobj=cfg.kobj,

        # ── Otimizador e Agenda de Learning Rate ──────────────────────────────
        freeze=cfg.freeze,
        optimizer=cfg.optimizer,
        cos_lr=cfg.cos_lr,
        lr0=cfg.lr0,
        lrf=cfg.lrf,
        weight_decay=cfg.weight_decay,
        warmup_epochs=cfg.warmup_epochs,

        # ── Data Augmentation Focada em Biometria Lateral e Oclusão ──────────
        auto_augment=cfg.auto_augment,
        mosaic=cfg.mosaic,
        mixup=cfg.mixup,
        copy_paste=cfg.copy_paste,
        flipud=cfg.flipud,
        fliplr=cfg.fliplr,
        degrees=cfg.degrees,
        translate=cfg.translate,
        scale=cfg.scale,
        shear=cfg.shear,
        perspective=cfg.perspective,
        erasing=cfg.erasing,

        # ── Ajustes Fotométricos ──────────────────────────────────────────────
        hsv_h=cfg.hsv_h,
        hsv_s=cfg.hsv_s,
        hsv_v=cfg.hsv_v,

        # ── Hardware, Logging e Saída ─────────────────────────────────────────
        device=_converter_device(cfg.device),
        workers=cfg.workers,
        cache=cfg.cache,
        amp=cfg.amp,
        project=cfg.project,
        name=cfg.name,
        exist_ok=cfg.exist_ok,
        save_period=cfg.save_period,
        plots=cfg.plots,
        verbose=cfg.verbose,
    )

    best_path = Path(getattr(model.trainer, "best", ""))
    if not best_path.exists():
        best_path = Path("runs") / "pose" / cfg.project / cfg.name / "weights" / "best.pt"

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return best_path


def retomar_treinamento(resume_ckpt: str, sigmas: tuple[float, ...] = OKS_SIGMAS_STAGE2) -> Any:
    """Retoma um treinamento interrompido a partir de um checkpoint `last.pt`."""
    ckpt_path = Path(resume_ckpt)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint para retomada (--resume) não encontrado: '{ckpt_path}'.")
    if ckpt_path.suffix.lower() != ".pt":
        raise ValueError(f"'--resume' deve apontar para um arquivo '.pt' (recebido: '{resume_ckpt}').")

    configurar_oks_quadrupedes(sigmas)
    print("=" * 78)
    print("  OVISION YOLO POSE — RETOMANDO TREINAMENTO (RESUME)")
    print("=" * 78)
    print(f"  Checkpoint (.pt) : {ckpt_path}")
    print("=" * 78)

    model = YOLO(str(ckpt_path), task="pose")
    _registrar_callbacks(model, sigmas)
    return model.train(resume=True)


def construir_parser() -> argparse.ArgumentParser:
    """Constrói o parser CLI para o pipeline em 2 estágios (Abordagem A)."""
    parser = argparse.ArgumentParser(
        description=(
            "Ovision YOLO Pose v6 — Pipeline em 2 estágios (AP-10K completo -> Bovidae/Caprinos 1280px) "
            "com foco em cabeça/pescoço e membros dianteiros e guarda automática de VRAM."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    grp_modo = parser.add_argument_group("Modo de Execução e Pesos")
    grp_modo.add_argument(
        "--stage",
        type=str,
        choices=["full", "1", "2"],
        default="full",
        help="Estágio a executar: 'full' (Estágio 1 + 2), '1' (apenas AP-10K completo) ou '2' (apenas Bovidae 1280px)",
    )
    grp_modo.add_argument(
        "--base-model",
        type=str,
        default="yolo11s-pose.pt",
        help="Pesos iniciais do Estágio 1 (ex.: yolo11s-pose.pt, yolo11n-pose.pt)",
    )
    grp_modo.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Checkpoint (.pt) de entrada para o Estágio 2 quando executado com '--stage 2'",
    )
    grp_modo.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Caminho para 'last.pt' para retomar um treinamento interrompido",
    )

    grp_data = parser.add_argument_group("Datasets")
    grp_data.add_argument(
        "--data-stage1",
        type=str,
        default="./dataset_versions/ap-10k/data.yaml",
        help="data.yaml do Estágio 1 (AP-10K completo)",
    )
    grp_data.add_argument(
        "--data-stage2",
        type=str,
        default="./dataset_versions/ap-10k-bovidae/data.yaml",
        help="data.yaml do Estágio 2 (Bovidae/Cervidae filtrado)",
    )

    grp_s1 = parser.add_argument_group("Estágio 1 (Base Quadrupedal @ 640px)")
    grp_s1.add_argument("--s1-name", type=str, default="ap10k-base-v6-yolo11s", help="Nome do run do Estágio 1")
    grp_s1.add_argument("--s1-epochs", type=int, default=60, help="Épocas do Estágio 1")
    grp_s1.add_argument("--s1-patience", type=int, default=25, help="Patience do Estágio 1")
    grp_s1.add_argument("--s1-batch", type=int, default=16, help="Batch do Estágio 1")
    grp_s1.add_argument("--s1-imgsz", type=int, default=640, help="Resolução do Estágio 1")
    grp_s1.add_argument("--s1-lr0", type=float, default=0.0008, help="LR inicial do Estágio 1")
    grp_s1.add_argument("--s1-workers", type=int, default=4, help="Workers do Estágio 1")
    grp_s1.add_argument("--s1-cache", type=str, default="false", help="Cache do Estágio 1 ('false', 'ram', 'disk')")

    grp_s2 = parser.add_argument_group("Estágio 2 (Especialização Cabeça + Membros Dianteiros @ 1280px)")
    grp_s2.add_argument("--s2-name", type=str, default="caprine-v6-head-front", help="Nome do run do Estágio 2")
    grp_s2.add_argument("--s2-epochs", type=int, default=100, help="Épocas do Estágio 2")
    grp_s2.add_argument("--s2-patience", type=int, default=35, help="Patience do Estágio 2")
    grp_s2.add_argument("--s2-batch", type=int, default=4, help="Batch do Estágio 2 (4 é seguro p/ 8 GB VRAM em yolo11s @ 1280)")
    grp_s2.add_argument("--s2-imgsz", type=int, default=1280, help="Resolução do Estágio 2")
    grp_s2.add_argument("--s2-close-mosaic", type=int, default=35, help="Últimas N épocas sem Mosaic no Estágio 2")
    grp_s2.add_argument("--s2-lr0", type=float, default=0.0003, help="LR inicial do Estágio 2")
    grp_s2.add_argument("--s2-pose", type=float, default=16.0, help="Peso da pose_loss no Estágio 2")
    grp_s2.add_argument("--s2-kobj", type=float, default=2.5, help="Peso da kobj_loss no Estágio 2")
    grp_s2.add_argument("--s2-workers", type=int, default=2, help="Workers do Estágio 2")
    grp_s2.add_argument("--s2-cache", type=str, default="ram", help="Cache do Estágio 2 ('false', 'ram', 'disk')")

    grp_hw = parser.add_argument_group("Hardware e Saída Global")
    grp_hw.add_argument("--device", type=str, default="0", help="Dispositivo ('0', '0,1' ou 'cpu')")
    grp_hw.add_argument("--project", type=str, default="ovision-yolo", help="Diretório do projeto em runs/pose/")
    grp_hw.add_argument("--seed", type=int, default=0, help="Semente aleatória")
    grp_hw.add_argument("--no-amp", action="store_true", help="Desativa Automatic Mixed Precision (AMP)")
    grp_hw.add_argument("--exist-ok", action="store_true", help="Permite reutilizar pasta de run existente")
    grp_hw.add_argument("--save-period", type=int, default=-1, help="Salva checkpoint a cada N épocas (-1 desativa)")
    grp_hw.add_argument(
        "--allow-vram-overflow",
        action="store_true",
        help="Desativa a guarda automática de VRAM (não recomendado em GPUs de 8 GB no Windows)",
    )

    return parser


def main(argv: Optional[list[str]] = None) -> None:
    args = construir_parser().parse_args(argv)

    if args.resume:
        sigmas_resume = OKS_SIGMAS_STAGE1 if args.stage == "1" else OKS_SIGMAS_STAGE2
        retomar_treinamento(args.resume, sigmas=sigmas_resume)
        return

    comuns = {
        "device": args.device,
        "project": args.project,
        "seed": args.seed,
        "amp": not args.no_amp,
        "exist_ok": args.exist_ok,
        "save_period": args.save_period,
        "allow_vram_overflow": args.allow_vram_overflow,
    }

    best_stage1: Optional[Path] = None

    if args.stage in {"full", "1"}:
        cfg_s1 = criar_config_estagio1(
            model_source=args.base_model,
            data_yaml=args.data_stage1,
            name=args.s1_name,
            epochs=args.s1_epochs,
            patience=args.s1_patience,
            batch=args.s1_batch,
            imgsz=args.s1_imgsz,
            lr0=args.s1_lr0,
            workers=args.s1_workers,
            cache=_normalizar_cache(args.s1_cache),
            **comuns,
        )
        best_stage1 = executar_estagio(cfg_s1)
        print(f"\n[Ovision] Estágio 1 concluído! Melhor checkpoint: {best_stage1}\n")

    if args.stage in {"full", "2"}:
        if args.stage == "2":
            if not args.weights:
                candidato = Path("runs") / "pose" / args.project / args.s1_name / "weights" / "best.pt"
                if candidato.exists():
                    peso_entrada = str(candidato)
                else:
                    raise ValueError(
                        "No modo '--stage 2', informe '--weights <caminho/best.pt>' "
                        f"(ou execute antes '--stage 1' para gerar '{candidato}')."
                    )
            else:
                peso_entrada = args.weights
        else:
            assert best_stage1 is not None
            peso_entrada = str(best_stage1)

        cfg_s2 = criar_config_estagio2(
            model_source=peso_entrada,
            data_yaml=args.data_stage2,
            name=args.s2_name,
            epochs=args.s2_epochs,
            patience=args.s2_patience,
            batch=args.s2_batch,
            imgsz=args.s2_imgsz,
            close_mosaic=args.s2_close_mosaic,
            lr0=args.s2_lr0,
            pose=args.s2_pose,
            kobj=args.s2_kobj,
            workers=args.s2_workers,
            cache=_normalizar_cache(args.s2_cache),
            **comuns,
        )
        best_stage2 = executar_estagio(cfg_s2)
        print("\n" + "=" * 78)
        print("  PIPELINE OVISION CONCLUÍDO COM SUCESSO!")
        print(f"  Modelo final pronto : {best_stage2}")
        print(f"  Próximo passo       : python evaluate.py --model {best_stage2} --inputs-dir inputs/")
        print("=" * 78)


if __name__ == "__main__":
    main()
