"""Train the tiny model to predict the next character in the corpus.

Weights exist only while this script runs; saving them is a later step.
"""

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from embeddings import EMBEDDING_SIZE
from prediction import NextTokenModel
from tokenizer import CharacterTokenizer


def make_batch(
    tokens: torch.Tensor, starts: torch.Tensor, context_length: int
) -> tuple[torch.Tensor, torch.Tensor]:
    if tokens.ndim != 1 or starts.ndim != 1 or context_length < 1:
        raise ValueError("tokens and starts must be one-dimensional and context length positive")
    if starts.numel() == 0 or (starts < 0).any() or (starts + context_length >= len(tokens)).any():
        raise ValueError("each start must leave enough characters for the inputs and targets")

    positions = starts[:, None] + torch.arange(context_length, device=tokens.device)
    inputs = tokens[positions]
    targets = tokens[positions + 1]
    return inputs, targets


def train_step(
    model: NextTokenModel,
    optimizer: torch.optim.Optimizer,
    inputs: torch.Tensor,
    targets: torch.Tensor,
) -> float:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    scores = model(inputs)
    # Compare each position's scores with the actual next character's ID.
    loss = F.cross_entropy(scores.reshape(-1, scores.shape[-1]), targets.reshape(-1))
    loss.backward()
    optimizer.step()
    return loss.item()


def batch_loss(model: nn.Module, inputs: torch.Tensor, targets: torch.Tensor) -> float:
    model.eval()
    with torch.no_grad():
        scores = model(inputs)
        return F.cross_entropy(scores.reshape(-1, scores.shape[-1]), targets.reshape(-1)).item()


def generate_text(
    model: NextTokenModel, tokenizer: CharacterTokenizer, prompt: str, new_tokens: int
) -> str:
    if not prompt:
        raise ValueError("prompt must not be empty")
    if new_tokens < 0:
        raise ValueError("new_tokens must be nonnegative")
    token_ids = tokenizer.encode(prompt)
    model.eval()
    with torch.inference_mode():
        for _ in range(new_tokens):
            # The model can only see its most recent context_length characters.
            context = token_ids[-model.transformer.context_length:]
            scores = model(torch.tensor([context], dtype=torch.long))
            next_id = scores[0, -1].argmax().item()
            token_ids.append(next_id)
    return tokenizer.decode(token_ids)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=300, help="number of updates (default: 300)")
    parser.add_argument("--prompt", default="On ", help="starting text (default: 'On ')")
    parser.add_argument("--new-tokens", type=int, default=80, help="characters to generate (default: 80)")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be at least 1")
    if args.new_tokens < 0:
        parser.error("--new-tokens must be nonnegative")

    corpus_path = Path(__file__).resolve().parent / "data" / "corpus.txt"
    corpus = corpus_path.read_text(encoding="utf-8")
    tokenizer = CharacterTokenizer(corpus)
    if not args.prompt:
        parser.error("prompt must not be empty")
    try:
        tokenizer.encode(args.prompt)
    except ValueError as error:
        parser.error(str(error))
    tokens = torch.tensor(tokenizer.encode(corpus), dtype=torch.long)
    context_length = 16
    batch_size = 8
    if len(tokens) <= context_length:
        parser.error(f"corpus must contain at least {context_length + 1} characters")

    # Keep this tiny CPU experiment repeatable and avoid excess thread overhead.
    torch.set_num_threads(1)
    torch.manual_seed(42)
    model = NextTokenModel(
        len(tokenizer.character_to_id), embedding_size=EMBEDDING_SIZE, context_length=context_length
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    print(f"Prompt: {args.prompt!r}")
    print(f"Before training: {generate_text(model, tokenizer, args.prompt, args.new_tokens)!r}", flush=True)
    # Reuse one batch to compare before and after using the same examples.
    check_starts = torch.arange(min(batch_size, len(tokens) - context_length))
    check_inputs, check_targets = make_batch(tokens, check_starts, context_length)
    print(f"Fixed training-batch loss before: {batch_loss(model, check_inputs, check_targets):.4f}", flush=True)

    for step in range(1, args.steps + 1):
        starts = torch.randint(len(tokens) - context_length, (batch_size,))
        inputs, targets = make_batch(tokens, starts, context_length)
        loss = train_step(model, optimizer, inputs, targets)
        if step == 1 or step % 50 == 0 or step == args.steps:
            print(f"Step {step}/{args.steps}: batch loss {loss:.4f}", flush=True)

    print(f"Fixed training-batch loss after: {batch_loss(model, check_inputs, check_targets):.4f}")
    print(f"After training:  {generate_text(model, tokenizer, args.prompt, args.new_tokens)!r}")
    print("This is a qualitative check on a tiny corpus, not a measure of general ability.")
    print("Training complete. Weights are in memory only and will be lost when this process ends.")


if __name__ == "__main__":
    main()
