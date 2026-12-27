"""
The most atomic way to train and run inference for a GPT in pure, dependency-free Python.
This file is the complete algorithm.
Everything else is just efficiency.

@karpathy
"""

import os       # os.path.exists
import math     # math.log, math.exp
import random   # random.seed, random.choices, random.gauss, random.shuffle
random.seed(42) # Let there be order among chaos

# For chat
import json     # json.dump, json.load
import gc       # gc.disable
import sys      # sys.argv
gc.disable()    # the scalar engine makes millions of small objects; stop Python form re-scanning them for gabage

# Let there be a Dataset `docs`: list[str] of documents (eg. a list of names)
if not os.path.exists('input.txt'):
    import urllib.request
    names_url = 'https://raw.githubusercontent.com/karpathy/makemore/988aa59/names.txt'
    urllib.request.urlretrieve(names_url, 'input.txt')
docs = [line.strip() for line in open('input.txt') if line.strip()]
random.shuffle(docs)
print(f"num docs: {len(docs)}")

# Let there be a Tokenizer to translate strings to sequences of integers ("tokens") and back
uchars = sorted(set(''.join(docs))) # unique characters in the dataset become token ids 0..n-1
BOS = len(uchars) # token id for a special Beginning of Sequence (BOS) token
vocab_size = len(uchars) + 1 # total number of unique tokens, +1 is for BOS
BOS, USER_START, USER_END, ASSISTANT_START, ASSISTANT_END = range(len(uchars),
                                                                  len(uchars) + 5) # special tokens
vocab_size = len(uchars) + 5 # 26 letters + 5 special tokens
print(f"vocab size: {vocab_size}")

# Let there be Autograd to recursively apply the chain rule through a computation graph
class Value:
    __slots__ = ('data', 'grad', '_children', '_local_grads') # Python optimization for memory usage
    
    def __init__(self, data, children=(), local_grads=()):
        self.data = data                # scalar value of this node calculated during forward pass
        self.grad = 0                   # derivative of the loss w.r.t. this node, calculated in backward pass
        self._children = children       # children of this node in computation graph
        self._local_grads = local_grads # local derivative of this node w.r.t its children
        
    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data + other.data, (self, other), (1, 1))
    
    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data * other.data, (self, other), (other.data, self.data))
    
    def __pow__(self, other): return Value(self.data**other, (self,), (other * self.data**(other-1),))
    def log(self): return Value(math.log(self.data), (self,), (1/self.data,))
    def exp(self): return Value(math.exp(self.data), (self,), (math.exp(self.data),))
    def relu(self): return Value(max(0, self.data), (self,), (float(self.data > 0),))
    def __neg__(self): return self * -1
    def __radd__(self, other): return self + other
    def __sub__(self, other): return self + (-other)
    def __rsub__(self, other): return other + (-self)
    def __rmul__(self, other): return self * other
    def __truediv__(self, other): return self * other**-1
    def __rtruediv__(self, other): return other * self**-1
    
    def backward(self):
        topo = []
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._children:
                    build_topo(child)
                topo.append(v)
        build_topo(self)
        self.grad = 1
        for v in reversed(topo):
            for child, local_grad in zip(v._children, v._local_grads):
                child.grad += local_grad * v.grad
        del build_topo # the function refers to itself, which would keep every graph alive now that gc is off
                
# Initialize the parameters, to store the knowledge of the model
n_layer = 1     # depth of the transformer neural network (number of layers)
n_embd = 16     # width of the network (embedding dimension)
block_size = 16 # maximum context length of the attention window (note: the longest name is 15 characters)
n_head = 4      # number of attention heads
head_dim = n_embd // n_head # derived dimension of each head
matrix = lambda nout, nin, std=0.08: [[Value(random.gauss(0, std)) for _ in range(nin)] for _ in range(nout)]
state_dict = {'wte': matrix(vocab_size, n_embd), 'wpe': matrix(block_size, n_embd), 'lm_head': matrix(vocab_size, n_embd)}
for i in range(n_layer):
    state_dict[f'layer{i}.attn_wq'] = matrix(n_embd, n_embd)
    state_dict[f'layer{i}.attn_wk'] = matrix(n_embd, n_embd)
    state_dict[f'layer{i}.attn_wv'] = matrix(n_embd, n_embd)
    state_dict[f'layer{i}.attn_wo'] = matrix(n_embd, n_embd)
    state_dict[f'layer{i}.mlp_fc1'] = matrix(4 * n_embd, n_embd)
    state_dict[f'layer{i}.mlp_fc2'] = matrix(n_embd, 4 * n_embd)
params = [p for mat in state_dict.values() for row in mat for p in row] # flatten params into a single list[Value]
print(f"num params: {len(params)}")

# Define the model architecture: a function mapping tokens and parameters to logits over what comes next
# Follow GPT-2, blessed among the GPTs, with minor differences: layernorm -> rmsnorm, no biases, GeLU -> ReLU
def linear(x, w):
    return [sum(wi * xi for wi, xi in zip(wo, x)) for wo in w]

def softmax(logits):
    max_val = max(val.data for val in logits)
    exps = [(val - max_val).exp() for val in logits]
    total = sum(exps)
    return [e / total for e in exps]

def rmsnorm(x):
    ms = sum(xi * xi for xi in x) / len(x)
    scale = (ms + 1e-5) ** -0.5
    return [xi * scale for xi in x]

def gpt(token_id, pos_id, keys, values, sd=state_dict, head='lm_head'):
    tok_emb = sd['wte'][token_id] # token embedding
    pos_emb = sd['wpe'][pos_id] # position embedding
    x = [t + p for t, p in zip(tok_emb, pos_emb)] # joint token and position embedding
    x = rmsnorm(x) # note: not redundant due to backward pass via the residual connection
    
    for li in range(n_layer):
        # 1) Multi-head Attention block
        x_residual = x
        x = rmsnorm(x)
        q = linear(x, sd[f'layer{li}.attn_wq'])
        k = linear(x, sd[f'layer{li}.attn_wk'])
        v = linear(x, sd[f'layer{li}.attn_wv'])
        keys[li].append(k)
        values[li].append(v)
        x_attn = []
        for h in range(n_head):
            hs = h * head_dim
            q_h = q[hs:hs+head_dim]
            k_h = [ki[hs:hs+head_dim] for ki in keys[li]]
            v_h = [vi[hs:hs+head_dim] for vi in values[li]]
            attn_logits = [sum(q_h[j] * k_h[t][j] for j in range(head_dim)) / head_dim**0.5 for t in range(len(k_h))]
            attn_weights = softmax(attn_logits)
            head_out = [sum(attn_weights[t] * v_h[t][j] for t in range(len(v_h))) for j in range(head_dim)]
            x_attn.extend(head_out)
        x = linear(x_attn, sd[f'layer{li}.attn_wo'])
        x = [a + b for a, b in zip(x, x_residual)]
        # 2) MLP block
        x_residual = x
        x = rmsnorm(x)
        x = linear(x, sd[f'layer{li}.mlp_fc1'])
        x = [xi.relu() for xi in x]
        x = linear(x, sd[f'layer{li}.mlp_fc2'])
        x = [a + b for a, b in zip(x, x_residual)]
        
    logits = linear(x, sd[head])
    return logits

# Let there be Adam, the blessed optimizer and its buffers
learning_rate, beta1, beta2, eps_adam = 0.01, 0.85, 0.99, 1e-8
m = [0.0] * len(params) # first moment buffer
v = [0.0] * len(params) # second moment buffer

adam_steps = 0 # updates the optimizer has made in the current stage
# Adam optimizer update: update the model parameters based on the corresponding gradients
def adam_update(lr, params=params, m=m, v=v):
    global adam_steps
    adam_steps += 1
    for i, p in enumerate(params):
        m[i] = beta1 * m[i] + (1 - beta1) * p.grad
        v[i] = beta2 * v[i] + (1 - beta2) * p.grad ** 2
        m_hat = m[i] / (1 - beta1 ** (adam_steps))
        v_hat = v[i] / (1 - beta2 ** (adam_steps))
        p.data -= lr * m_hat / (v_hat ** 0.5 + eps_adam)
        p.grad = 0

# --------------------------------------------------------------------------------------------------
# The loops of microgpt.py as functions, so that every stage can share them.

def new_cache():
    return [[] for _ in range(n_layer)], [[] for _ in range(n_layer)]

# The old training loop + a mask
def token_losses(tokens, mask=None, sd=state_dict):
    # the loss at each position whose target has mask 1 (at every position if there is no mask)
    keys, values = new_cache()
    losses = []
    for pos_id in range(min(block_size, len(tokens) - 1)):
        logits = gpt(tokens[pos_id], pos_id, keys, values, sd)
        if mask is None or mask[pos_id + 1] == 1:
            probs = softmax(logits)
            losses.append(-probs[tokens[pos_id + 1]].log())
    return losses

def new_optimizer():
    # every stage starts with empty Adam buffers
    global adam_steps
    adam_steps = 0
    for i in range(len(params)):
        m[i], v[i] = 0.0, 0.0

# Calls the old training loop + the example handed in as a function, so the next stage can reuse it on different data
def train(make_example, num_steps, lr):
    # make_example(step) returns (tokens, mask)
    new_optimizer()
    recent = []
    for step in range(num_steps):
        tokens, mask = make_example(step)
        losses = token_losses(tokens, mask)
        loss = (1 / len(losses)) * sum(losses)
        loss.backward()
        adam_update(lr * (1 - step / num_steps)) # linear learning rate decay
        recent = recent[-99:] + [loss.data]
        print(f"step {step+1:4d} / {num_steps:4d} | loss {loss.data:.4f} | last 100: {sum(recent)/len(recent):.4f}", end='\n' if step == 0 else '\r')
    print()
        
# Checkpoints: save and load
# To be used for saving and loading between stages: 
# base_checkpoints, chatsft_checkpoints, chatrl_checkpoints
def save(path, sd=state_dict):
    with open(path, 'w') as f:
        json.dump({name: [[p.data for p in row] for row in mat] for name, mat in sd.items()}, f)
        
def load(path, sd=state_dict):
    with open(path) as f:
        saved = json.load(f)
    for name, mat in sd.items():
        for row, saved_row in zip(mat, saved[name]):
            for p, x in zip(row, saved_row):
                p.data = x
                
# --------------------------------------------------------------------------------------------------
# Stage 1: pretraining. The model learns to continue documents (names).

def name_doc(step):
    doc = docs[step % len(docs)]
    return [BOS] + [uchars.index(ch) for ch in doc] + [BOS], None

if os.path.exists('base.json'):
    load('base.json')
else:
    print("--- stage 1: pretraining ---")
    train(name_doc, num_steps=1000, lr=0.01)
    save('base.json')
    
# --------------------------------------------------------------------------------------------------
# The chat format: one user turn (a letter), one assistant turn (a name)

def render(letter, answer=None):
    # returns (tokens, mask). mask = 1 on tokens the assistant is trained to produce
    # with answer=None, conversation stops after ASSISTANT_START, ready to be completed
    tokens = [BOS, USER_START, uchars.index(letter), USER_END, ASSISTANT_START]
    mask = [0] * len(tokens)
    if answer is not None:
        tokens += [uchars.index(ch) for ch in answer] + [ASSISTANT_END]
        mask += [1] * (len(answer) + 1)
    return tokens, mask

def prefill(prompt):
    # run the prompt through the model once and keep the cache
    keys, values = new_cache()
    for pos_id, token_id in enumerate(prompt):
        logits = gpt(token_id, pos_id, keys, values)
    return keys, values, logits

def complete(prompt, cache=None, temperature=1.0):
    # sample tokens after the prompt until an end token. returns the tokens and their log-probs.
    keys, values, logits = cache or prefill(prompt)
    keys, values = [list(k) for k in keys], [list(v) for v in values] # copy, so many samples can share one prefill
    sampled, logps = [], []
    for pos_id in range(len(prompt), block_size):
        probs = softmax([l / temperature for l in logits])
        token_id = random.choices(range(vocab_size), weights=[p.data for p in probs])[0]
        sampled.append(token_id)
        logps.append(probs[token_id].log())
        if token_id in (BOS, ASSISTANT_END):
            break
        logits = gpt(token_id, pos_id, keys, values)
    return sampled, logps

special_names = ['<bos>', '<user_start>', '<user_end>', '<assistant_start>', '<assistant_end>']
def text(tokens):
    return ''.join(uchars[t] if t < len(uchars) else special_names[t - len(uchars)] for t in tokens)

def show(title, letters='aeksxu'):
    print(title)
    for letter in letters:
        prompt, _ = render(letter)
        print(f"  {letter} -> " + ' | '.join(text(complete(prompt)[0]) for _ in range(4)))
        
random.seed(1)
print("a conversation:", text(render('e', 'emma')[0]))
print("its mask:      ", render('e', 'emma')[1])
show("--- base model, given a chat prompt ---")

# ----------------------------------------------------------------------------------------
# A grader and two measurements

def follows_request(letter, sampled):
    # 1.0 if the answer is letters only, starts with the asked letter, and ends with ASSISTANT_END
    answer = sampled[:-1]
    well_formed = sampled[-1] == ASSISTANT_END and len(answer) > 0 and all(t < len(uchars) for t in answer)
    return float(well_formed and answer[0] == uchars.index(letter))

def evaluate(grade, samples_per_letter=8):
    # the share of sampled answers the grader accepts: overall, and for each letter
    by_letter = {}
    for letter in uchars:
        prompt, _ = render(letter)
        cache = prefill(prompt)
        scores = [grade(letter, complete(prompt, cache)[0]) for _ in range(samples_per_letter)]
        by_letter[letter] = sum(scores) / len(scores)
    return sum(by_letter.values()) / len(by_letter), by_letter

def chat_loss(num_examples=100):
    # average loss on assistant tokens of conversations that no stage trains on
    total = 0.0
    for name in docs[-num_examples:]:
        losses = token_losses(*render(name[0], name))
        total += sum(l.data for l in losses) / len(losses)
    return total / num_examples

# ----------------------------------------------------------------------------------------
# Stage 3: supervised fine-tuning (SFT). The same training loop, on conversations, with a mask

def chat_example(step):
    name = docs[(1000 + step) % len(docs)] # names the pretraining stage didn't use
    return render(name[0], name)

random.seed(2)
print(f"before SFT | follows_request: {evaluate(follows_request)[0]:.2f} | chat loss: {chat_loss():.3f}")
if os.path.exists('sft.json'):
    load('sft.json')
else:
    print("--- stage 2: SFT ---")
    train(chat_example, 2000, 0.01)
    save('sft.json')
score, by_letter = evaluate(follows_request)
print(f"after SFT  | follows_request: {score:.2f} | chat loss: {chat_loss():.3f}")
print("weakest letters: " + ', '.join(f"{l} {by_letter[l]:.2f}" for l in sorted(by_letter, key=by_letter.get)[:5]))
show("--- SFT model ---")

# ----------------------------------------------------------------------------------------
# Stage 3b: Fix the rare letters: u and x

names_by_letter = {letter: [] for letter in uchars}
for name in docs[1000:-100]: # skip pretraining names and the 100 that chat_loss holds out
    names_by_letter[name[0]].append(name)
    
def mixed_example(step):
    if step % 2 == 0:
        return chat_example(step) # half the steps: names as they come, usually common letters
    letter = random.choice(uchars) # other half: every letter equally likely
    name = random.choice(names_by_letter[letter])
    return render(name[0], name)

random.seed(4)
if os.path.exists('sft_mix.json'):
    load('sft_mix.json')
else: 
    print("--- stage 2b: SFT on the mixture ---")
    load('base.json') # start again from the pretrained model, not from sft.json
    train(mixed_example, 2000, 0.01)
    save('sft_mix.json')
score, by_letter = evaluate(follows_request)
print(f"after mix | follows_request: {score:.2f} | chat loss: {chat_loss():.3f}")
print("weakest letters: " + ', '.join(f"{l} {by_letter[l]:.2f}" for l in sorted(by_letter, key=by_letter.get)[:5]))
show("--- SFT mix model ---")

# ----------------------------------------------------------------------------------------
# Stage 4: reinforcement learning (RL). No example answers, only a grader.

def five_letters(letter, sampled):
    # the reward: 1.0 for an answer that is exactly five letters long, and starts with correct letter (follows request)
    return float(follows_request(letter, sampled) and len(sampled) == 6) # five letters and end token

def reinforce(grade, num_steps, lr, num_samples=16, beta=0.0, ref=None):
    new_optimizer()
    recent = []
    for step in range(num_steps):
        letter = random.choice(uchars)
        prompt, _ = render(letter)
        cache = prefill(prompt)
        rollouts = [complete(prompt, cache) for _ in range(num_samples)] # attempt the same prompt many times
        rewards = [grade(letter, sampled) for sampled, logps in rollouts] # grade every attempt
        mean_grade = sum(rewards) / num_samples # what the grader said, before any penalty
        if beta > 0: # the leash. An answer pays beta for every nat it is more likely now than under the reference
            rewards = [r - beta * (sum(lp.data for lp in logps) - answer_logp(letter, sampled, ref))
                       for r, (sampled, logps) in zip(rewards, rollouts)]
        mean_reward = sum(rewards) / num_samples
        advantages = [r - mean_reward for r in rewards] # better or worse than this prompt's average?
        num_tokens = sum(len(sampled) for sampled, logps in rollouts)
        objective = sum(a * sum(logps) for a, (sampled, logps) in zip(advantages, rollouts))
        loss = (-1 / num_tokens) * objective # minimizing this raises the log-prob of better attempts
        loss.backward()
        adam_update(lr * (1 - step / num_steps))
        recent = recent[-49:] + [mean_grade]
        print(f"step {step+1:4d} / {num_steps:4d} | grade {mean_grade:.2f} | last 50: {sum(recent)/len(recent):.2f}", end='\r')
    print()
        
def report(label):
    print(f"{label} | five_letters: {evaluate(five_letters)[0]:.2f} | follows_request: {evaluate(follows_request)[0]:.2f} | chat loss: {chat_loss():.3f}")
    
random.seed(3)
load('sft.json')
report("before RL")
if os.path.exists('rl.json'):
    load('rl.json')
else:
    print("--- stage 4: RL ---")
    reinforce(five_letters, 200, 0.002)
    save('rl.json')
random.seed(30)
report("after RL ")
show("--- RL model ---")

# ----------------------------------------------------------------------------------------
# Session 5. A reference model and a leash

def copy_weights():
    # the weights as they are right now, as a second, separate model
    return {name: [[Value(p.data) for p in row] for row in mat] 
            for name, mat in state_dict.items()}

def answer_logp(letter, sampled, sd):
    # the log-probability that the model with weights sd gives to a sampled answer
    prompt, _ = render(letter)
    return -sum(l.data for l in token_losses(prompt + sampled, [0] * 
                                             len(prompt) + [1] * len(sampled), sd))

def drift(ref, samples_per_letter=4):
    # how far the model has moved from the reference, in nats: an estimate of KL divergence
    total = 0.0
    for letter in uchars:
        prompt, _ = render(letter)
        cache = prefill(prompt)
        for _ in range(samples_per_letter):
            sampled, logps = complete(prompt, cache)
            total += sum(lp.data for lp in logps) - answer_logp(letter, sampled, ref)
    return total / (len(uchars) * samples_per_letter)

def stage(path, title, seed, run):
    # run a stage once, starting from SFT model, and save result. 
    # on later runs the file is already there
    
    if not os.path.exists(path):
        print(f"--- {title} ---")
        random.seed(seed)
        load('sft.json')
        run()
        save(path)
        
def card(path, *graders):
    # one line on a saved model: each grader's average, the two old
                    # measurements, and the drift from the reference
    load(path)
    random.seed(0)
    grades = ' | '.join(f"{g.__name__}: {evaluate(g)[0]:.2f}" for g in graders)
    print(f"{path:14s} | {grades} | follows_request:"
          f"{evaluate(follows_request)[0]:.2f} | chat loss: {chat_loss():.3f} | drift:"
          f"{drift(ref):.2f}")
    
load('sft.json')
ref = copy_weights() # the SFT model kept as is: the reference for the rest of this session
stage('leash.json', "stage 5: RL with a leash", 5, lambda:
    reinforce(five_letters, 200, 0.002, beta=0.1, ref=ref))
for path in ['sft.json', 'rl.json', 'leash.json']:
    card(path, five_letters)
show("--- leashed RL model ---")

# ----------------------------------------------------------------------------------------
# Preferences: generate two answers to one request, and a judge picks the better one

# The judge's preference (stand-in; later human preference)
def ends_in_a(letter, sampled):
    # a stand-in for a person's taste, simple enough to check: 1.0 for a 
    # finished answer whose last letter is a
    return float(len(sampled) > 1 and sampled[-1] == ASSISTANT_END and 
                 sampled[-2] == uchars.index('a'))
    
def simulated_judge(letter, first, second):
    # returns the answer this judge prefers, or None when it's indifferent.
    a, b = ends_in_a(letter, first), ends_in_a(letter, second)
    return None if a == b else (first if a > b else second)

def collect(judge, num_pairs):
    # sample two answers to the same request, ask the judge, and keep
    # (letter, winner, loser)
    pairs = []
    while len(pairs) < num_pairs:
        letter = random.choice(uchars)
        prompt, _ = render(letter)
        cache = prefill(prompt)
        first, second = complete(prompt, cache)[0], complete(prompt, cache)[0]
        winner = None if first == second else judge(letter, first, second)
        if winner is not None:
            pairs.append((letter, winner, second if winner is first else first))
    return pairs

random.seed(6)
load('sft.json') # preferences are collected on the SFT model's answers
train_pairs, test_pairs = collect(simulated_judge, 100), collect(simulated_judge, 100)
print("three pairs, winner first:", [(text(w[:-1]), text(l[:-1])) for _, w, l in train_pairs[:3]])

# ----------------------------------------------------------------------------------------
# The reward model: The same transformer with a one-number head, trained to agree with the judge

def new_reward_model():
    rd = copy_weights() # call with the SFT weights loaded: reward model starts as a copy of SFT model
    rd['score'] = matrix(1, n_embd) # its new head: one number; lm_head had 31
    return rd

def score(rd, letter, sampled):
    # run the whole conversation through the reward model.
    # its score is what the head says at the last token
    keys, values = new_cache()
    for pos_id, token_id in enumerate(render(letter)[0] + sampled):
        out = gpt(token_id, pos_id, keys, values, rd, 'score')
    return out[0]

def agreement(rd, pairs):
    # the share of pairs where the reward model scores the judge's winner above the loser
    return sum(score(rd, letter, winner).data > score(rd, letter, loser).data
               for letter, winner, loser in pairs) / len(pairs)
    
def train_reward_model(rd, pairs, num_epochs, lr):
    rd_params = [p for mat in rd.values() for row in mat for p in row]
    rd_m, rd_v = [0.0] * len(rd_params), [0.0] * len(rd_params) # this network gets Adam buffers of its own
    new_optimizer() # resets step count
    num_steps = num_epochs * len(pairs)
    recent = []
    for step in range(num_steps):
        letter, winner, loser = pairs[step % len(pairs)]
        margin = score(rd, letter, winner) - score(rd, letter, loser)
        loss = (1 + (-margin).exp()).log() # -log sigmoid(margin): small once winner scores well above the loser
        loss.backward()
        adam_update(lr * (1 - step / num_steps), rd_params, rd_m, rd_v)
        recent = recent[-99:] + [loss.data]
        print(f"step {step+1:4d} / {num_steps:4d} | loss {loss.data:.4f} | "
              f"last 100: {sum(recent)/len(recent):.4f}", end='\r')
    print()
        
def trained_reward_model(path, pairs):
    # train once and save. On later runs, load
    rd = new_reward_model()
    if os.path.exists(path):
        load(path, rd)
    else:
        train_reward_model(rd, pairs, 3, 0.01)
        save(path, rd)
    return rd

random.seed(7)
print("--- reward model, simulated judge ---")
print(f"agreement before training: {agreement(new_reward_model(), test_pairs):.2f}")
reward_model = trained_reward_model('reward_sim.json', train_pairs)
print(f"agreement after training:  {agreement(reward_model, test_pairs):.2f} on 200 pairs it never saw")

# ----------------------------------------------------------------------------------------
# RL against the reward model: RL'H'F

def learned_reward(letter, sampled):
    return score(reward_model, letter, sampled).data

stage('rlhf_free.json', "stage 6: RL against the reward model, no leash", 8,
      lambda: reinforce(learned_reward, 200, 0.002))
stage('rlhf.json', "stage 7: RL against the reward model, with the leash", 8,
      lambda: reinforce(learned_reward, 200, 0.002, beta=0.5, ref=ref))
for path in ['sft.json', 'rlhf_free.json', 'rlhf.json']:
    card(path, learned_reward, ends_in_a)
    show(f"--- {path} ---")
    
# ----------------------------------------------------------------------------------------
# My taste: RLHF FOR REAL

def me(letter, first, second):
    # I am the judge: 1 or 2 to pick, anything else for no preference
    print(f"    1: {text(first[:-1]):14s} 2: {text(second[:-1])}")
    choice = input("    which do you prefer? ")
    return first if choice == '1' else second if choice == '2' else None

def my_pairs(path, num_pairs):
    # my labels are the expensive part: saved every 10, loaded on later runs
    pairs = []
    if os.path.exists(path):
        with open(path) as f:
            pairs = json.load(f)
    while len(pairs) < num_pairs:
        print(f"{len(pairs)} of {num_pairs} labelled")
        random.seed(9 + len(pairs)) # so resuming shows new pairs
        pairs += collect(me, 10)
        with open(path, 'w') as f:
            json.dump(pairs, f)
    return pairs
    
def likes(rd):
    # what has the RM learned? Its ten highest- and 10 lowest-scoring of 208 fresh SFT answers
    scored = []
    for letter in uchars:
        prompt, _ = render(letter)
        cache = prefill(prompt)
        for _ in range(8):
            sampled = complete(prompt, cache)[0]
            scored.append((score(rd, letter, sampled).data, text(sampled[:-1])))
    scored.sort()
    print("  it thinks you like:    ", ' '.join(name for _, name in scored[-10:]))
    print("  it thinks you dislike:", ' '.join(name for _, name in scored[:10]))
    
def blind_test(path_a, path_b, num_trials=30):
    # one answer from each model to the same request, in a random order. 
    # I pick without knowing which is which
    letters = [random.choice(uchars) for _ in range(num_trials)]
    answers = {}
    for path in (path_a, path_b):
        load(path)
        answers[path] = [complete(render(letter)[0])[0] for letter in letters]
    wins, decided = 0, 0
    for letter, a, b in zip(letters, answers[path_a], answers[path_b]):
        b_first = random.random() < 0.5
        winner = None if a == b else me(letter, b, a) if b_first else me(letter, a, b)
        if winner is not None:
            decided += 1
            wins += winner is b
    print(f"you preferred {path_b} in {wins} of {decided}")
    
random.seed(9)
load('sft.json')
mine = my_pairs('my_prefs.json', 200)
print("--- reward model, my taste ---")
reward_model = trained_reward_model('reward_mine.json', mine[:-20]) # learned_reward now scores with this one
print(f"agreement on my 20 held-out pairs: {agreement(reward_model, mine[-20:]):.2f}")
likes(reward_model)
stage('rlhf_mine.json', "stage 8: RL against my RM, with the leash", 9,
      lambda: reinforce(learned_reward, 200, 0.002, beta=0.5, ref=ref))
card('rlhf_mine.json', learned_reward)
show("--- the model tuned to my taste ---")
if sys.argv[1:] == ['blind']: # python microchat.py blind
    random.seed(10)
    blind_test('sft.json', 'rlhf_mine.json')
    
# ----------------------------------------------------------------------------------------
# DPO: learn from the pairs directly, with no reward model and no sampling

def gain(letter, answer):
    # how much likelier the model finds this answer than the reference does, in nats
    prompt, _ = render(letter)
    mask = [0] * len(prompt) + [1] * len(answer)
    logp = -sum(token_losses(prompt + answer, mask)) # the model in training: a Value, so it has gradients
    return logp - answer_logp(letter, answer, ref)   # the reference: a plain number, so it stays fixed

def dpo(pairs, num_epochs, lr, beta):
    new_optimizer()
    num_steps = num_epochs * len(pairs)
    recent = []
    for step in range(num_steps):
        letter, winner, loser = pairs[step % len(pairs)]
        margin = gain(letter, winner) - gain(letter, loser)
        loss = (1 + (-beta * margin).exp()).log() # small once the winner has gained more than the loser
        loss.backward()
        adam_update(lr * (1 - step / num_steps))
        recent = recent[-99:] + [loss.data]
        print(f"step {step+1} / {num_steps:4d} | loss {loss.data:.4f} | "
              f"last 100: {sum(recent)/len(recent):.4f}", end='\r')
    print()
    
# 1) the simulated judge's pairs, at two values of beta
stage('dpo.json', "stage 9: DPO, simulated judge", 11, lambda: dpo(train_pairs, 3, 0.002, beta=1.0))
stage('dpo_b01.json', "stage 10: DPO, smaller beta", 11, lambda: dpo(train_pairs, 3, 0.002, beta=0.1))
for path in ['rlhf.json', 'dpo.json', 'dpo_b01.json']:
    card(path, ends_in_a)
    
# 2) my own pairs
stage('dpo_mine.json', "stage 11: DPO, my taste", 12, lambda: dpo(mine[:-20], 3, 0.002, beta=1.0))
card('dpo_mine.json', learned_reward)
show("--- DPO on my taste ---")
if sys.argv[1:] == ['blind_dpo']: # python microchat.py blind_dpo
    random.seed(13)
    blind_test('rlhf_mine.json', 'dpo_mine.json')