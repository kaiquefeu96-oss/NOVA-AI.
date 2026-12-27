"""Train the experimental NOVA Core model from a UTF-8 text corpus.

Example:
  python train_nova_core.py --data data/nova_corpus.txt --steps 3000

Training is intended for Google Colab or another machine with PyTorch.
It is NOT run automatically by the Render web service.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch

from app.nova_core import NovaCore


def main():
    parser = argparse.ArgumentParser(description="Train NOVA Core")
    parser.add_argument("--data", required=True, help="UTF-8 .txt training corpus")
    parser.add_argument("--output", default="nova_core.pt")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-interval", type=int, default=300)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    args = parser.parse_args()

    text = Path(args.data).read_text(encoding="utf-8")
    if len(text) < 2000:
        raise SystemExit("Corpus muito pequeno. Use pelo menos 2.000 caracteres; mais dados variados são melhores.")

    vocabulary = {char: index for index, char in enumerate(sorted(set(text)))}
    encoded = torch.tensor([vocabulary[char] for char in text], dtype=torch.long)
    split = int(len(encoded) * 0.9)
    train_data, val_data = encoded[:split], encoded[split:]
    if len(val_data) <= args.block_size:
        raise SystemExit("Corpus insuficiente para separar treino e validação.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = {"block_size": args.block_size, "n_embd": 64, "n_head": 4, "n_layer": 2, "dropout": 0.1}
    model = NovaCore(vocab_size=len(vocabulary), **config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    def batch(source):
        starts = torch.randint(0, len(source) - args.block_size - 1, (args.batch_size,))
        x = torch.stack([source[i : i + args.block_size] for i in starts]).to(device)
        y = torch.stack([source[i + 1 : i + args.block_size + 1] for i in starts]).to(device)
        return x, y

    @torch.no_grad()
    def evaluate():
        model.eval()
        values = {}
        for name, source in (("train", train_data), ("validation", val_data)):
            losses = []
            for _ in range(20):
                x, y = batch(source)
                _, loss = model(x, y)
                losses.append(float(loss))
            values[name] = sum(losses) / len(losses)
        model.train()
        return values

    model.train()
    for step in range(1, args.steps + 1):
        x, y = batch(train_data)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % args.eval_interval == 0 or step == args.steps:
            metrics = evaluate()
            print(
                f"step {step}/{args.steps} | "
                f"train loss {metrics['train']:.3f} | "
                f"validation loss {metrics['validation']:.3f}"
            )

    checkpoint = {
        "model_state": model.cpu().state_dict(),
        "config": config,
        "vocabulary": vocabulary,
        "training": {
            "steps": args.steps,
            "characters": len(text),
            "vocab_size": len(vocabulary),
            "train_fraction": 0.9,
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, output)
    print(f"Modelo salvo em: {output.resolve()}")
    print("Atenção: perda menor não garante respostas corretas. Avalie amostras antes de integrar ao chat.")


if __name__ == "__main__":
    main()
