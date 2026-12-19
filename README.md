# workbench

Hand-built implementations of the ML and cognitive-modeling ideas I work with, one unit at a time.

I research cognitive architectures and AI as a Vector Institute scholar and a master's student in Cognitive Science at Carleton University (ANIMUS Lab). My research combines predictive processing, active inference and vector symbolic architectures, and I co-founded TLOL. In this repo I build the underlying tools and machinery myself, from an empty file, all hand-written.

## How this repo works

Every line of code here was typed by hand. Some units follow a tutorial closely, and those are credited below and in the unit's own README. The goal is to build understanding and familiarity with tools in ML and cognitive modelling.

Each unit folder has a short README covering what I built and the sources I followed. Units that follow one lecture series or worksheet share a parent folder, like `makemore/` or `bayesian_learning/`, with a README for the series.

## Tracks

| Track | Covers |
|---|---|
| A. ML core | Autograd, PyTorch, language modeling, transformers, finetuning, evals, agents |
| B. RL and planning | Tabular RL, deep RL (DQN, PPO), RL for LLMs, model-based planning |
| C. Probabilistic and cognitive modeling | Bayesian inference, probabilistic programs, predictive coding, discrete active inference, VSA/HRR, cognitive architectures |
| D. Neuro-symbolic | Program synthesis, proposer–verifier design |

## Units

| # | Unit | Tracks | Status |
|---|---|---|---|
| 01 | **micrograd**: a scalar autograd engine (`Value`, topological-sort `backward()`), then `Neuron`, `Layer` and `MLP` trained on a toy dataset | A | Done |
| 02 | **Gridworld, two agents**: a discrete active inference agent in plain numpy (A, B, C, D arrays, belief updates, expected free energy as risk plus ambiguity), then tabular Q-learning on the same world, compared | B, C | Done |
| 03 | **makemore 1, bigrams**: a character-level bigram language model over 32,033 names, first as a table of counts, then as a one-layer neural net trained by gradient descent to the same negative log-likelihood | A | Done |
| 04 | **makemore 2, MLP**: the MLP language model of Bengio et al. (2003), with learned character embeddings, a tanh hidden layer, minibatch training, a learning-rate sweep and train/dev/test splits | A | Done |
| 05 | **makemore 3, activations and BatchNorm**: diagnosing a deeper MLP's activations and gradients (initialization scale, tanh saturation, Kaiming init), adding batch normalization, and rewriting the network as PyTorch-style layers | A | Done |
| 06 | **makemore 4, backprop by hand**: manual backpropagation through the MLP's cross-entropy loss and output layer, one intermediate tensor at a time from the loss back to the hidden activations, each gradient matching PyTorch autograd exactly | A | Done |
| 07 | **makemore 5, WaveNet**: the MLP rebuilt from `torch.nn`-style modules (`Embedding`, `FlattenConsecutive`, `Sequential`), its context widened from 3 to 8 characters and fused two at a time in a WaveNet-style tree, with BatchNorm fixed for (B, T, C) tensors | A | Done |
| 08 | **GPT from scratch**: a character-level, decoder-only Transformer trained on Tiny Shakespeare, built up from a bigram baseline through masked self-attention, multi-head attention, feed-forward layers, residual connections, LayerNorm and dropout | A | Done |
| 09 | **GPT tokenizer**: byte-level byte-pair encoding from scratch, trained on UTF-8 bytes with encode and decode, then GPT-2's regex pre-split and special tokens, checked against tiktoken's GPT-2 and GPT-4 tokenizers and compared with SentencePiece | A | Done |
| 10 | **Bayesian linear regression**: a posterior over the weights of 20 Gaussian basis features, built in one batch or one look at a time, as a map of a toy one-dimensional world: its mean, its uncertainty band, and a normalised surprise ε² that reads true noise over assumed noise | C | Done |
| 11 | **Where to look, UCB**: the unit 10 map choosing its next look where μ + κσ is largest, scored by how many of 30 looks land on the object, against random, raster, greedy and uncertainty-only search and across a sweep of κ | B, C | Done |
| 12 | **Forgetting**: exponential forgetting in the unit 10 map, decaying toward zero or toward the prior: γ as a memory of 1/(1 − γ) looks, how fast the map drops a bump that vanishes, and what forgetting costs when nothing changes | C | Done |
| 13 | **GPT-2 reproduction**: GPT-2 (124M) rebuilt in PyTorch to load OpenAI's released weights, then trained from scratch with GPT-3's training setup (AdamW with weight decay, a cosine learning-rate schedule, gradient accumulation, mixed precision and flash attention) on FineWeb-Edu, and scored on HellaSwag | A | In progress |
| 14 | **microgpt, then post-training**: Karpathy's microgpt, a GPT trained and sampled in pure Python with no dependencies (its own scalar autograd, a one-layer transformer, Adam), typed as it stands, then grown into a tiny chat model: special tokens and a chat format, supervised fine-tuning, and reinforcement learning, each read beside the matching part of nanochat | A | In progress |

What's next: PPO on CartPole, a predictive coding network beside a backprop twin, an HRR capacity curve, an enumerative program synthesizer for a grid DSL, and an LLM agent loop with no framework.

## Credits

- **01 micrograd** follows Andrej Karpathy's [micrograd](https://github.com/karpathy/micrograd) and his [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) lecture. The design is his, and the original is MIT-licensed.
- **02 Gridworld** follows the ["Active inference from scratch" notebook](https://github.com/infer-actively/pymdp/blob/v0.0.7.1/docs/notebooks/active_inference_from_scratch.ipynb) from [pymdp](https://github.com/infer-actively/pymdp). The Q-learning agent is written from the pseudocode in Section 6.5 of Sutton and Barto's [*Reinforcement Learning: An Introduction*](http://incompleteideas.net/book/the-book-2nd.html) (2nd ed.).
- **03–07 makemore** follows parts 1–5 of the makemore lectures in Andrej Karpathy's [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html), and `names.txt` comes from his [makemore](https://github.com/karpathy/makemore) repo. The design is his, and the original is MIT-licensed.
- **08 GPT from scratch** follows Andrej Karpathy's [Let's build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY) lecture in [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html), and `input.txt` (Tiny Shakespeare) comes from his [char-rnn](https://github.com/karpathy/char-rnn) repo. The design is his.
- **09 GPT tokenizer** follows Andrej Karpathy's [Let's build the GPT Tokenizer](https://www.youtube.com/watch?v=zduSFxRajkE) lecture in [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) and his [minbpe](https://github.com/karpathy/minbpe) repo. The design is his, and minbpe is MIT-licensed.
- **10–12 Bayesian learning** follows Martin Krasser's [bayesian-machine-learning](https://github.com/krasserm/bayesian-machine-learning) notebooks on Bayesian linear regression and Bayesian optimization (Apache-2.0) and Apoorv Agnihotri and Nipun Batra's [*Exploring Bayesian Optimization*](https://distill.pub/2020/bayesian-optimization/) (Distill, 2020, CC BY 4.0), then my Bench worksheet for the steps past them.
- **13 GPT-2 reproduction** follows Andrej Karpathy's [Let's reproduce GPT-2 (124M)](https://www.youtube.com/watch?v=l8pRSuU81PU) lecture in [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) and his [build-nanogpt](https://github.com/karpathy/build-nanogpt) repo. The design is his, and build-nanogpt is MIT-licensed.
- **14 microgpt** follows Andrej Karpathy's [microgpt](https://karpathy.github.io/2026/02/12/microgpt/) post and [gist](https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95), and reads alongside his [nanochat](https://github.com/karpathy/nanochat) repo. The design is his, and nanochat is MIT-licensed.

## Contact

Theo Pana · [LinkedIn](https://www.linkedin.com/in/theo-pana/)
