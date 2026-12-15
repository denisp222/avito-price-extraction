import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

MODEL = "cointegrated/rubert-tiny2"
REVISION = "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae"
CATEGORY = {"Goods": "товары", "Transport": "транспорт", "Realty": "недвижимость",
            "Services": "услуги"}


def encode(tokenizer, chats, rows):
    # Обрезаем контекст вокруг фрагмента, иначе теряются цены в конце длинных чатов.
    texts = []
    for r in rows:
        name = CATEGORY[chats[r.chat].vertical]
        texts.append(f"{name} [SEP] {r.left[-120:]} [MASK] {r.price} [MASK] {r.right[:120]} "
                     f"[SEP] {r.before[-150:]} [SEP] {r.after[:150]}")
    ids = tokenizer(texts, truncation=True, max_length=160, return_attention_mask=False,
                    return_token_type_ids=False)["input_ids"]
    return ids


class PriceModel(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.bert = AutoModel.from_pretrained(source, revision=REVISION, use_safetensors=True,
                                              add_pooling_layer=False)
        self.bert.embeddings.word_embeddings.requires_grad_(False)
        self.head = nn.Sequential(nn.Dropout(0.15), nn.Linear(2 * self.bert.config.hidden_size, 1))

    def forward(self, tokens, marker):
        hidden = self.bert(tokens, attention_mask=tokens.ne(0)).last_hidden_state
        positions = (tokens == marker).int().argmax(dim=1)
        marked = hidden[torch.arange(len(tokens), device=tokens.device), positions]
        return self.head(torch.cat((hidden[:, 0], marked), dim=1)).flatten()


def batches(sequences, device, shuffle=False, size=64):
    order = sorted(range(len(sequences)), key=lambda i: len(sequences[i]))
    if shuffle:
        # Перемешивание внутри групп похожей длины уменьшает объём padding.
        for start in range(0, len(order), 16 * size):
            block = order[start:start + 16 * size]
            random.shuffle(block)
            order[start:start + len(block)] = block
    groups = [order[i:i+size] for i in range(0, len(order), size)]
    if shuffle:
        random.shuffle(groups)
    for indices in groups:
        width = max(len(sequences[i]) for i in indices)
        tokens = [sequences[i] + [0] * (width - len(sequences[i])) for i in indices]
        yield indices, torch.tensor(tokens, device=device)


def fit_bert(train, valid, seed=42, epochs=4, local=None):
    random.seed(seed)
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    source = str(Path(local).resolve()) if local else MODEL
    tokenizer = AutoTokenizer.from_pretrained(source, revision=REVISION)
    x = encode(tokenizer, *train)
    z = encode(tokenizer, *valid)
    y = torch.tensor([float(train[0][r.chat].target == r.price) for r in train[1]], device=device)
    model = PriceModel(source).to(device)
    optimizer = torch.optim.AdamW([{"params": model.bert.parameters(), "lr": 5e-5},
                                   {"params": model.head.parameters(), "lr": 5e-4}], weight_decay=0.01)
    steps = (len(x) + 63) // 64 * epochs
    schedule = get_linear_schedule_with_warmup(optimizer, steps // 12, steps)
    mixed = device == "cuda" and torch.cuda.is_bf16_supported()
    print(f"RuBERT, {device}, seed={seed}, train={len(x)}, predict={len(z)}", flush=True)
    for epoch in range(epochs):
        model.train()
        for indices, tokens in batches(x, device, shuffle=True):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=mixed):
                logits = model(tokens, tokenizer.mask_token_id)
                loss = nn.functional.binary_cross_entropy_with_logits(logits.float(), y[indices])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            schedule.step()
        model.eval()
        scores = np.zeros(len(z))
        with torch.no_grad():
            for indices, tokens in batches(z, device):
                scores[indices] = model(tokens, tokenizer.mask_token_id).sigmoid().cpu().numpy()
        print(f"Эпоха {epoch + 1}/{epochs}", flush=True)
        yield scores
