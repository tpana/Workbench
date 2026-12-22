# GPT-2 reproduction

**GPT-2 reproduction**: GPT-2 (124M) rebuilt in PyTorch to load OpenAI's released weights, then trained from scratch with GPT-3's training setup (AdamW with weight decay, a cosine learning-rate schedule, gradient accumulation, mixed precision and flash attention) on FineWeb-Edu, and scored on HellaSwag

**Lecture:** [Let's reproduce GPT-2 (124M)](https://www.youtube.com/watch?v=l8pRSuU81PU) · [lecture code](https://github.com/karpathy/build-nanogpt) (`train_gpt2.py`, `fineweb.py`, `hellaswag.py`), with one commit per step of the lecture

Credit: this unit follows the lecture above from Andrej Karpathy's [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) and his [build-nanogpt](https://github.com/karpathy/build-nanogpt) repo. The model is Radford et al.'s [GPT-2](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (2019), trained with hyperparameters from Brown et al.'s [GPT-3 paper](https://arxiv.org/abs/2005.14165) (2020). The design is his, and build-nanogpt is MIT-licensed.

## Results

Trained from scratch on one RTX 3060 Ti (8 GB) under WSL2, Dec 17–19, 2026, in about 47 hours: 9,640 steps of 524,288 tokens, 5.05B tokens of FineWeb-Edu (about half the lecture's 10B), as 128 accumulated micro-batches of 4 × 1024 with torch.compile, bf16 and flash attention, at about 30,700 tokens/s. Checkpoints every 100 steps let the run resume after a crash.

| | This run | OpenAI GPT-2 (124M) |
|---|---|---|
| Val loss (the same 81,920 FineWeb-Edu val tokens) | 3.1411 | 3.2509 |
| HellaSwag acc_norm (10,042 val examples) | 0.2860 | 0.2957 |

![Train and val loss, and HellaSwag accuracy, over the run](results.png)

Val loss drops below GPT-2's from about step 5,750 (3.0B tokens), though GPT-2 never trained on FineWeb-Edu. HellaSwag climbs from chance (0.25) to 0.286, below GPT-2, and changes little over the last 2,000 steps. The original GitHub copy of HellaSwag is gone, so `hellaswag.py` downloads the same examples from Hugging Face ([Rowan/hellaswag](https://huggingface.co/datasets/Rowan/hellaswag)).
