# microgpt, then post-training

**microgpt, then post-training**: Karpathy's microgpt, a GPT trained and sampled in pure Python with no dependencies (its own scalar autograd, a one-layer transformer, Adam), typed as it stands, then grown into a tiny chat model: special tokens and a chat format, supervised fine-tuning, and reinforcement learning, each read beside the matching part of nanochat

**Sources:** [microgpt](https://karpathy.github.io/2026/02/12/microgpt/) (post) · [`microgpt.py`](https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95) (gist) · [nanochat](https://github.com/karpathy/nanochat)

`microgpt.py` is microgpt as written. `microchat.py` starts as a copy of it and adds the chat format, SFT and RL.

Credit: microgpt and nanochat are Andrej Karpathy's, and the design is his. nanochat is MIT-licensed.
