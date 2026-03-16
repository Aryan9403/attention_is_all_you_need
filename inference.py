import torch

from config import D_MODEL, N_HEADS, N_LAYERS, D_FF, DROPOUT, MAX_LEN
from model import Transformer
from translate import translate_sentence, evaluate_bleu

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

checkpoint = torch.load("checkpoint.pt", map_location=device)
src_vocab = checkpoint["src_vocab"]
tgt_vocab = checkpoint["tgt_vocab"]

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
model.load_state_dict(checkpoint["model_state"])
model.eval()

# --- translate a single sentence ---
sentence = "The agreement on the European Economic Area was signed in August 1992 ."
print(translate_sentence(model, sentence, src_vocab, tgt_vocab, device))

# --- BLEU on the full validation set ---
# evaluate_bleu(model, "data/val.en", "data/val.de", src_vocab, tgt_vocab, device)
