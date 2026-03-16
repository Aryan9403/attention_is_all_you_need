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
    val_loader, _, _ = get_dataloader(
        "data/val.en", "data/val.de", BATCH_SIZE, shuffle=False,
        src_vocab=src_vocab, tgt_vocab=tgt_vocab
    )

    print(f"Source vocab size: {len(src_vocab)}")
    print(f"Target vocab size: {len(tgt_vocab)}")
    print(f"Training batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}")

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

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total trainable parameters: {total_params:,}")

    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.98), eps=1e-9)
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    for epoch in range(N_EPOCHS):
        model.train()
        total_train_loss = 0

        for batch_idx, (src, tgt) in enumerate(train_loader):
            src, tgt = src.to(device), tgt.to(device)
            tgt_in = tgt[:, :-1]   # decoder input  (drop <eos>)
            tgt_out = tgt[:, 1:]   # expected output (drop <sos>)

            logits = model(src, tgt_in)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()

            if (batch_idx + 1) % 100 == 0:
                print(f"  Epoch {epoch + 1} | Batch {batch_idx + 1}/{len(train_loader)} — Loss: {loss.item():.4f}")

        avg_train_loss = total_train_loss / len(train_loader)

        model.eval()
        total_val_loss = 0
        with torch.no_grad():
            for src, tgt in val_loader:
                src, tgt = src.to(device), tgt.to(device)
                tgt_in = tgt[:, :-1]
                tgt_out = tgt[:, 1:]
                logits = model(src, tgt_in)
                loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
                total_val_loss += loss.item()

        avg_val_loss = total_val_loss / len(val_loader)
        print(f"Epoch {epoch + 1}/{N_EPOCHS} — Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

    torch.save({"model_state": model.state_dict(), "src_vocab": src_vocab, "tgt_vocab": tgt_vocab}, "checkpoint.pt")
    print("Saved checkpoint.pt")

    return model, src_vocab, tgt_vocab


if __name__ == "__main__":
    model, src_vocab, tgt_vocab = train()
