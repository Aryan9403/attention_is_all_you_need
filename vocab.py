def tokenize(sentence):
    return sentence.lower().strip().split()


def build_vocab(lines):
    vocab = {"<pad>": 0, "<sos>": 1, "<eos>": 2, "<unk>": 3}
    for line in lines:
        for word in tokenize(line):
            if word not in vocab:
                vocab[word] = len(vocab)
    return vocab


def encode(sentence, vocab):
    tokens = tokenize(sentence)
    ids = [vocab["<sos>"]]
    for t in tokens:
        ids.append(vocab.get(t, vocab["<unk>"]))
    ids.append(vocab["<eos>"])
    return ids
