# GPT-2 reproduction

**GPT-2 reproduction**: GPT-2 (124M) rebuilt in PyTorch to load OpenAI's released weights, then trained from scratch with GPT-3's training setup (AdamW with weight decay, a cosine learning-rate schedule, gradient accumulation, mixed precision and flash attention) on FineWeb-Edu, and scored on HellaSwag

**Lecture:** [Let's reproduce GPT-2 (124M)](https://www.youtube.com/watch?v=l8pRSuU81PU) · [lecture code](https://github.com/karpathy/build-nanogpt) (`train_gpt2.py`, `fineweb.py`, `hellaswag.py`), with one commit per step of the lecture

Credit: this unit follows the lecture above from Andrej Karpathy's [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) and his [build-nanogpt](https://github.com/karpathy/build-nanogpt) repo. The model is Radford et al.'s [GPT-2](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (2019), trained with hyperparameters from Brown et al.'s [GPT-3 paper](https://arxiv.org/abs/2005.14165) (2020). The design is his, and build-nanogpt is MIT-licensed.
