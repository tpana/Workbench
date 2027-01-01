"""
chat.py: my GPT-2 base model from unit 13, turned into a chat model.
The four stages of microchat.py again, in PyTorch, on real conversations.
"""

import os, sys, time
import torch
from torch.nn import functional as F
import tiktoken
from datasets import load_dataset
from model import GPT, GPTConfig

device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
enc = tiktoken.get_encoding('gpt2')

# The chat tokens. GPT-2's tokenizer stops at id 50256 and the model has 50,304 rows,
# so 47 ids never appeared in pretraining (padding). Four of them become the chat tokens.
BOS = 50256 # <|endoftext|>, which began every document in pretraining
USER_START, USER_END, ASSISTANT_START, ASSISTANT_END = 50257, 50258, 50259, 50260

def load_model(path):
    ckpt = torch.load(path, map_location='cpu')
    model = GPT(GPTConfig(**ckpt['config']))
    model.load_state_dict(ckpt['model'])
    return model.to(device)

def save_model(path):
    # the weights and config, without the optimizer: ~500MB
    torch.save({'model': model.state_dict(), 'config': vars(model.config)}, path)
    
# ----------------------------------------------------------------------------------
# The chat format, and sampling

def render(messages):
    # a convo as (tokens, mask). mask=1 on tokens the assistant is trained to produce
    tokens, mask = [BOS], [0]
    for message in messages:
        body = enc.encode_ordinary(message['content'])
        if message['role'] == 'assistant':
            think = [THINK_START] + enc.encode_ordinary(message['think']) + [THINK_END] if 'think' in message else []
            tokens += [ASSISTANT_START] + think + body + [ASSISTANT_END]
            mask += [0] + [1] * (len(think) + len(body) + 1)
        else: # a user turn. A system message is rendered as 1 more user turn
            tokens += [USER_START] + body + [USER_END]
            mask += [0] * (len(body) + 2)
    return tokens, mask

def batch(rows, max_len=512):
    # rows of (tokens, mask) as two tensors: inputs x, and targets y 
    # with -1 wherever the loss should skip
    rows = [(tokens[:max_len + 1], mask[:max_len + 1]) for tokens, mask in rows]
    T = max(len(tokens) for tokens, mask in rows) - 1
    x = torch.full((len(rows), T), BOS)
    y = torch.full((len(rows), T), -1)
    for i, (tokens, mask) in enumerate(rows):
        x[i, :len(tokens) - 1] = torch.tensor(tokens[:-1])
        y[i, :len(tokens) - 1] = torch.tensor([t if keep else -1 for t, keep in zip(tokens[1:], mask[1:])])
    return x.to(device), y.to(device)
    
def masked_loss(x, y):
    # cross-entropy on the positions whose target is not -1
    with torch.autocast(device_type=device, dtype=torch.bfloat16):
        logits, _ = model(x)
    return F.cross_entropy(logits.view(-1, logits.size(-1)).float(), y.view(-1), ignore_index=-1)

@torch.no_grad()
def complete(tokens, n=1, max_new=64, temperature=0.8, top_k=50, penalty=0.0):
    # n sampled continuations of one prompt, generated side by side.
    # Each is cut where it ends the turn
    model.eval()
    x = torch.tensor([tokens] * n, device=device)
    for _ in range(max_new):
        with torch.autocast(device_type=device, dtype=torch.bfloat16):
            logits, _ = model(x[:, -1024:])
        logits = logits[:, -1].float()
        used = x[:, len(tokens):] # the tokens this reply has used so far
        logits.scatter_(1, used, logits.gather(1, used) - penalty) # make them less likely to come up again
        probs = F.softmax(logits / temperature, dim=-1)
        topk_probs, topk_indices = torch.topk(probs, top_k, dim=-1)
        x = torch.cat((x, torch.gather(topk_indices, -1, torch.multinomial(topk_probs, 1))), dim=1)
        if all(BOS in row or ASSISTANT_END in row for row in x[:, len(tokens):].tolist()):
            break
    answers = []
    for row in x[:, len(tokens):].tolist():
        ends = [i for i, t in enumerate(row) if t in (BOS, ASSISTANT_END)]
        answers.append(row[:ends[0] + 1] if ends else row)
    return answers
        
def text(tokens):
    return enc.decode([t for t in tokens if t < BOS]) # the special tokens have no text

def reply(messages, **kwargs):
    # the assistant's next turn, as text, and whether it ended the turn
    sampled = complete(render(messages)[0] + [ASSISTANT_START], **kwargs)[0]
    return text(sampled), sampled[-1] == ASSISTANT_END

questions = ["Hi! How are you today?", "What is the capital of France?", "Why is the sky blue?", "Give me one tip for learning to cook."]

def show(title):
    print(title)
    ended = 0
    for question in questions:
        answer, ok = reply([{'role': 'user', 'content': question}])
        ended += ok
        print(f"  you: {question}\n  bot: {answer!r}")
    print(f"  ended its own turn: {ended} of {len(questions)}")
    
print("a conversation:", render([{'role': 'user', 'content': 'Hi'}, {'role': 'assistant', 'content': 'Hello!'}]))

# ----------------------------------------------------------------------------------
# Supervised fine-tuning: the pretraining loop, on conversations, with a mask

@torch.no_grad()
def chat_loss(num_batches=25, B=8):
    # average loss on the assistant tokens of test conversations, which no stage trains on
    model.eval()
    total = 0.0
    for k in range(num_batches):
        x, y = batch([render(test[j]['messages']) for j in range(k * B, (k + 1) * B)])
        total += masked_loss(x, y).item()
    return total / num_batches

def chat_rows(i, B=8):
    # micro-batch number i of the training conversations
    return [render(train[j]['messages']) for j in range(i * B, (i + 1) * B)]

def sft(make_rows, num_steps, lr, accum=4, ckpt_path=None, every=250):
    # make_rows(i) returns the rows of micro-batch i. One step is accum micro-batches
    optimizer = model.configure_optimizers(weight_decay=0.0, learning_rate=lr, device=device)
    start = 0
    if ckpt_path and os.path.exists(ckpt_path): # carry on from where an earlier run stopped
        ckpt = torch.load(ckpt_path, map_location='cpu')
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        start = ckpt['step']
        print(f"resuming after step {start}")
    model.train()
    for step in range(start, num_steps):
        t0 = time.time()
        loss_accum = 0.0
        for micro in range(accum):
            x, y = batch(make_rows(step * accum + micro))
            loss = masked_loss(x, y) / accum
            loss_accum += loss.item()
            loss.backward()
        assert loss_accum == loss_accum, "the loss is nan: stopping, so the last checkpoint stays good"
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for group in optimizer.param_groups:
            group['lr'] = lr * min(1.0, 2 * (1 - step / num_steps)) # flat for first half, then 0
        optimizer.step()
        optimizer.zero_grad()
        print(f"step {step+1:4d} / {num_steps:4d} | loss {loss_accum:.4f} | {time.time() - t0:.2f}s", end='\n' if step % 25 == 0 else '\r')
        if ckpt_path and (step + 1) % every == 0:
            torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                        'config': vars(model.config), 'step': step + 1}, ckpt_path + '.tmp')
            os.replace(ckpt_path + '.tmp', ckpt_path) # swap it in only once it's fully written
            print(f"\nsaved at step {step+1} | chat loss: {chat_loss():.3f}")
            model.train()
    print()
    
torch.manual_seed(1)
train = load_dataset("HuggingFaceTB/smol-smoltalk", split="train").shuffle(seed=42)
test = load_dataset("HuggingFaceTB/smol-smoltalk", split="test")
if os.path.exists('sft.pt'):
    model = load_model('sft.pt')
else:
    model = load_model('../gpt2/log/ckpt_latest.pt')
    show("--- base model, given a chat prompt ---")
    print(f"before SFT | chat loss: {chat_loss():.3f}")
    print("--- stage 2: SFT ---")
    model.compile() # stage 2 only: every micro-batch has the same shape
    sft(chat_rows, 625, 1e-4)
    save_model('sft.pt')
    model = load_model('sft.pt') # back to uncompiled model: sampling changes the length at every token.
print(f"after SFT | chat loss: {chat_loss():.3f}")
show("--- SFT model ---")

# ----------------------------------------------------------------------------------
# The long run: python chat.py long

if sys.argv[1:] == ['long'] and not os.path.exists('sft_long.pt'):
    print("--- stage 2, the long run ---")
    model = load_model('../gpt2/log/ckpt_latest.pt') # from the base model again
    model.compile()
    sft(chat_rows, 10000, 1e-4, ckpt_path='long_ckpt.pt')
    save_model('sft_long.pt')
if os.path.exists('sft_long.pt'):
    model = load_model('sft_long.pt')
    print(f"after the long SFT | chat loss: {chat_loss():.3f}")
    show("--- long SFT model ---")

# ----------------------------------------------------------------------------------
# Talk to it: python chat.py talk
# Each turn renders the whole conversation history

def talk():
    messages = []
    while True:
        messages.append({'role': 'user', 'content': input("you: ")})
        answer, _ = reply(messages, max_new=256, temperature=0.4, penalty=1.5)
        print("bot:", answer)
        messages.append({'role': 'assistant', 'content': answer})
        
if sys.argv[1:] == ['talk']:
    talk()
    
# ----------------------------------------------------------------------------------
# Session 7. Thinking: two more tokens, and a task that a program can check (spelling+counting)
import random, re, zlib
from collections import Counter

THINK_START, THINK_END = 50261, 50262

def common_words(n=1000):
    # the n most frequent words of 4-10 letters in the first 2000 training convos
    counts = Counter(w for j in range(2000) for m in train[j]['messages'] for w in re.findall(r"\b[a-z]{4,10}\b", m['content'].lower()))
    return [w for w, c in counts.most_common(n)]

def question(word, letter, think):
    # one conversation: the question, then the answer, given at once or after counting on a scratchpad
    count, steps = 0, []
    for ch in word:
        count += ch == letter
        steps.append(f"{ch}={count}" if ch == letter else ch)
    answer = {'role': 'assistant', 'content': str(count)}
    if think:
        answer['think'] = ' ' + ' '.join(steps)
    return [{'role': 'user', 'content': f"How many times does the letter {letter} appear in the word {word}?"}, answer]

def held_out(word, letter):
    # one question in ten is kept out of training. A checksum picks it, so it is the same tenth on every run
    return zlib.crc32(f"{word} {letter}".encode()) % 10 == 0

def random_question():
    # a word, and a letter that is usually in it
    word = random.choice(words)
    letter = random.choice(word) if random.random() < 0.8 else random.choice('abcdefghijklmnopqrstuvwxyz')
    return word, letter

random.seed(7)
words = common_words()
tests = []
while len(tests) < 200: # 200 different questions that training never sees
    word, letter = random_question()
    if held_out(word, letter) and (word, letter) not in tests:
        tests.append((word, letter))
print("a question:", question('strawberry', 'r', True))
print("its tokens:", render(question('strawberry', 'r', True))[0])
print("ten words:", words[:10], "| three test questions:", tests[:3])

# ----------------------------------------------------------------------------------
# SFT on counting, with and without thinking

def count_rows(i, B=64):
    # a micro-batch of counting questions, half answered at once and half after thinking
    rows = []
    while len(rows) < B:
        word, letter = random_question()
        if not held_out(word, letter):
            rows.append(render(question(word, letter, think=len(rows) % 2 == 0)))
    return rows

def mixed_rows(i):
    # every second micro-batch is counting. The others carry on with conversations, where stage 2 stopped
    return count_rows(i) if i % 2 else chat_rows(40000 + i // 2)

if os.path.exists('think.pt'):
    model = load_model('think.pt')
else:
    print("--- stage 3: SFT on counting, with and without thinking ---")
    sft(mixed_rows, 800, 1e-4)
    save_model('think.pt')
print(f"after stage 3 | chat loss: {chat_loss():.3f}")

# ----------------------------------------------------------------------------------
# Direct vs thinking: The same 200 questions, answered both ways. Does thinking help?

digits = [enc.encode_ordinary(str(d))[0] for d in range(10)]

def ask(word, letter):
    # the question alone, rendered up to where the assistant starts
    return render(question(word, letter, False)[:1])[0] + [ASSISTANT_START]

@torch.no_grad()
def first_token(word, letter):
    # the model's probabilities for the first token of its answer
    model.eval()
    with torch.autocast(device_type=device, dtype=torch.bfloat16):
        logits, _ = model(torch.tensor([ask(word, letter)], device=device))
    return F.softmax(logits[0, -1].float(), dim=-1)

def direct_answer(word, letter):
    # no thinking: the likeliest of the ten digits, and how sure the model is of it
    probs = first_token(word, letter)[digits]
    probs = probs / probs.sum() 
    return probs.argmax().item(), probs.max().item()

def final_answer(sampled):
    # the number after the thinking, or the whole turn when there was none.
    # -1 if it is not a number
    tail = text(sampled[sampled.index(THINK_END) + 1:] if THINK_END in sampled else sampled)
    return int(tail) if tail.isascii() and tail.isdigit() else -1

def think_answer(word, letter):
    # thinking forced: the turn starts with <|think_start|>
    # the model writes the rest, taking its likeliest token each time
    sampled = complete(ask(word, letter) + [THINK_START], top_k=1)[0]
    scratchpad = text(sampled[:sampled.index(THINK_END)]) if THINK_END in sampled else text(sampled)
    return final_answer(sampled), scratchpad, len(sampled)

def compare():
    # each test question as (truth, direct answer, confidence, thinking, answer, thinking tokens)
    results = []
    for word, letter in tests:
        direct, confidence = direct_answer(word, letter)
        thought, _, num_tokens = think_answer(word, letter)
        results.append((word.count(letter), direct, confidence, thought, num_tokens))
    n = len(results)
    answer, times = Counter(r[0] for r in results).most_common(1)[0]
    print(f"always answering {answer}: {times / n:.2f}")
    print(f"direct:   {sum(r[1] == r[0] for r in results) / n:.2f}")
    print(f"thinking: {sum(r[3] == r[0] for r in results) / n:.2f}, at "
          f"{sum(r[4] for r in results) / n:.0f} tokens a question")
    return results

for word, letter in tests[:3]:
    answer, scratchpad, _ = think_answer(word, letter)
    print(f"  {word}, {letter}:{scratchpad} -> {answer}")
results = compare()

# ----------------------------------------------------------------------------------
# Think only when unsure: answer directly when confident, otherwise think

n = len(results)
direct_acc = sum(r[1] == r[0] for r in results) / n
think_acc = sum(r[3] == r[0] for r in results) / n

print("threshold | thinks | accuracy | random | tokens")
for threshold in [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]:
    thinks, correct, tokens = 0, 0, 0
    for truth, direct, confidence, thought, num_tokens in results:
        if confidence >= threshold: # sure enough: answer directly
            correct += direct == truth
            tokens += 2
        else: # unsure: think first
            thinks += 1
            correct += thought == truth
            tokens += num_tokens
    share = thinks / n
    random_acc = direct_acc + share * (think_acc - direct_acc) # thinking on the same share, picked at random
    print(f"{threshold:9.2f} | {share:6.2f} | {correct / n:8.2f} | {random_acc:6.2f} | {tokens / n:6.1f}")
