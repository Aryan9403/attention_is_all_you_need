import math
from collections import Counter

import torch

from vocab import encode


def translate_sentence(model, sentence, src_vocab, tgt_vocab, device, max_len=100):
    model.eval()
    src_ids = encode(sentence, src_vocab)
    src_tensor = torch.tensor(src_ids, dtype=torch.long).unsqueeze(0).to(device)

    sos_id = tgt_vocab["<sos>"]
    eos_id = tgt_vocab["<eos>"]
    tgt_ids = [sos_id]

    with torch.no_grad():
        for _ in range(max_len):
            tgt_tensor = torch.tensor(tgt_ids, dtype=torch.long).unsqueeze(0).to(device)
            logits = model(src_tensor, tgt_tensor)  # [1, tgt_len, vocab_size]
            next_token = logits[0, -1, :].argmax(dim=-1).item()
            tgt_ids.append(next_token)
            if next_token == eos_id:
                break

    id_to_tgt = {v: k for k, v in tgt_vocab.items()}
    tokens = [id_to_tgt.get(i, "<unk>") for i in tgt_ids[1:]]  # skip <sos>
    if tokens and tokens[-1] == "<eos>":
        tokens = tokens[:-1]
    return " ".join(tokens)


def compute_bleu(references, hypotheses, max_n=4):
    """Corpus-level BLEU score."""
    clipped_counts = Counter()
    total_counts = Counter()
    ref_len = 0
    hyp_len = 0

    for ref, hyp in zip(references, hypotheses):
        ref_tokens = ref.split()
        hyp_tokens = hyp.split()
        ref_len += len(ref_tokens)
        hyp_len += len(hyp_tokens)

        for n in range(1, max_n + 1):
            ref_ngrams = Counter(
                tuple(ref_tokens[i:i + n]) for i in range(len(ref_tokens) - n + 1)
            )
            hyp_ngrams = Counter(
                tuple(hyp_tokens[i:i + n]) for i in range(len(hyp_tokens) - n + 1)
            )
            for ngram, count in hyp_ngrams.items():
                clipped_counts[n] += min(count, ref_ngrams.get(ngram, 0))
                total_counts[n] += count

    log_bleu = 0.0
    for n in range(1, max_n + 1):
        if total_counts[n] == 0 or clipped_counts[n] == 0:
            return 0.0
        log_bleu += math.log(clipped_counts[n] / total_counts[n])
    log_bleu /= max_n

    brevity_penalty = min(1.0, math.exp(1 - ref_len / hyp_len)) if hyp_len > 0 else 0.0
    return brevity_penalty * math.exp(log_bleu)


def evaluate_bleu(model, src_path, tgt_path, src_vocab, tgt_vocab, device):
    with open(src_path, encoding="utf-8") as f:
        src_lines = [line.strip() for line in f]
    with open(tgt_path, encoding="utf-8") as f:
        tgt_lines = [line.strip() for line in f]

    hypotheses = [
        translate_sentence(model, sentence, src_vocab, tgt_vocab, device)
        for sentence in src_lines
    ]

    bleu = compute_bleu(tgt_lines, hypotheses)
    print(f"BLEU score: {bleu:.4f}")

    print("\n--- 5 examples ---")
    for i in range(min(5, len(src_lines))):
        print(f"SRC:  {src_lines[i]}")
        print(f"REF:  {tgt_lines[i]}")
        print(f"HYP:  {hypotheses[i]}")
        print()

    return bleu
