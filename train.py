import torch
from torch import nn, optim

from config import D_MODEL, N_HEADS, N_LAYERS, D_FF, DROPOUT, MAX_LEN, BATCH_SIZE, LEARNING_RATE, N_EPOCHS
from dataset import get_dataloader
from model import Transformer


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, src_vocab, tgt_vocab = get_dataloader(
        "data/train.en", "data/train.de", BATCH_SIZE
    )

    model = Transformer(
        src_vocab_size=len(src_vocab),
        tgt_vocab_size=len(tgt_vocab),
        d_model=D_MODEL,
        n_heads=N_HEADS,
        d_ff=D_FF,
        n_layers=N_LAYERS,
        max_len=MAX_LEN,
        dropout=DROPOUT,
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.98), eps=1e-9)
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    for epoch in range(N_EPOCHS):
        model.train()
        total_loss = 0

        for src, tgt in train_loader:
            src, tgt = src.to(device), tgt.to(device)
            tgt_in = tgt[:, :-1]   # decoder input  (drop <eos>)
            tgt_out = tgt[:, 1:]   # expected output (drop <sos>)

            logits = model(src, tgt_in)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"Epoch {epoch + 1}/{N_EPOCHS} — Loss: {total_loss / len(train_loader):.4f}")


if __name__ == "__main__":
    train()
