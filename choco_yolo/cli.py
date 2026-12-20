"""Comandos de preparação, treinamento, avaliação e detecção."""

import argparse
from pathlib import Path

from .dataset import prepare
from .webcam import run


def main():
    parser = argparse.ArgumentParser(prog="choco", description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    prep = commands.add_parser("prepare", help="Dividir a pasta ou ZIP em treino, validação e teste")
    prep.add_argument("--archive", type=Path, default=Path("dataset"))
    prep.add_argument("--output", type=Path, default=Path("data/dataset"))
    prep.add_argument("--seed", type=int, default=42)
    train = commands.add_parser("train", help="Treinar o detector")
    train.add_argument("--epochs", type=int, default=60)
    train.add_argument("--batch", type=int, default=8)
    train.add_argument("--imgsz", type=int, default=640)
    train.add_argument("--seed", type=int, default=42)
    evaluate = commands.add_parser("evaluate", help="Avaliar no conjunto de teste")
    predict = commands.add_parser("predict", help="Salvar detecções de imagens")
    predict.add_argument("source", type=Path)
    webcam = commands.add_parser("webcam", help="Detectar pela webcam (Q para sair)")
    webcam.add_argument("--camera", type=int, default=0)
    for cmd in (train, evaluate):
        cmd.add_argument("--data", type=Path, default=Path("data/dataset/dataset.yaml"))
    for cmd in (predict, webcam):
        cmd.add_argument("--conf", type=float, default=0.35)
    for cmd in (train, evaluate, predict, webcam):
        default = "models/yolo11s.pt" if cmd is train else "models/best.pt"
        cmd.add_argument("--weights", type=Path, default=Path(default))
    args = parser.parse_args()
    if args.command == "prepare":
        try:
            print(prepare(args.archive, args.output, args.seed))
        except (KeyError, ValueError, OSError) as exc:
            parser.error(str(exc))
        return

    if hasattr(args, "data") and not args.data.is_file():
        parser.error(f"Falta {args.data}. Execute choco prepare ou use --data.")
    if not args.weights.is_file():
        if args.command == "train" and args.weights == Path("models/yolo11s.pt"):
            args.weights.parent.mkdir(exist_ok=True)
        else:
            parser.error(f"Falta {args.weights}. Indique o modelo com --weights.")

    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    project = str(Path("runs").resolve())
    if args.command == "train":
        model.train(data=str(args.data.resolve()), epochs=args.epochs, batch=args.batch,
                    imgsz=args.imgsz, seed=args.seed, plots=True, project=project, name="train")
        print("Melhor modelo:", model.trainer.best)
    elif args.command == "evaluate":
        metrics = model.val(data=str(args.data.resolve()), split="test", plots=True,
                            project=project, name="test")
        p, r = metrics.box.mp, metrics.box.mr
        f1 = 2 * p * r / (p + r) if p + r else 0
        print(f"Precisão: {p:.2%} | Recall: {r:.2%} | F1 aproximado: {f1:.2%}")
        print(f"mAP50: {metrics.box.map50:.2%} | mAP50-95: {metrics.box.map:.2%}")
    elif args.command == "predict":
        model.predict(str(args.source), conf=args.conf, save=True, project=project, name="predict")
    else:
        run(model, args.camera, args.conf)
