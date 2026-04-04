import torch
import torch.nn as nn
from torch.nn import functional as F

# load tinyshakespear
with open("input.txt", "r", encoding="utf-8") as f:
    text = f.read()
torch.manual_seed(1337)

# divide text into char level tokens
chars = sorted(list(set(text)))
vocab_size = len(chars)

# create mapping char <-> ints
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}


def encode(s: str) -> list[int]:
    return [stoi[c] for c in s]


def decode(indices: list[int]) -> str:
    return "".join([itos[i] for i in indices])


# train test split
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data = data[:n]
test_data = data[n:]

BATCH_SIZE = 4
CONTEXT_SIZE = 8


def get_batch(split):
    data_source = train_data if split == "train" else test_data
    ix = torch.randint(len(data_source) - CONTEXT_SIZE, (BATCH_SIZE,))
    x = torch.stack([data_source[i : i + CONTEXT_SIZE] for i in ix])
    y = torch.stack([data_source[i + 1 : i + CONTEXT_SIZE + 1] for i in ix])
    return x, y


xb, yb = get_batch("train")


class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        logits = self.token_embedding_table(idx)

        if targets == None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)
        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, loss = self(idx)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx


m = BigramLanguageModel(vocab_size)
logits, loss = m(xb, yb)
print(logits.shape)
print(loss)
print(
    decode(
        m.generate(idx=torch.zeros((1, 1), dtype=torch.long), max_new_tokens=100)[
            0
        ].tolist()
    )
)
optimizer = torch.optim.AdamW(m.parameters(), lr=1e-3)

BATCH_SIZE = 32
for steps in range(100):
    xb, yb = get_batch("train")
    logits, loss = m(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

print(loss.item())
