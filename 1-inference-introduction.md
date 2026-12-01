# LLM Inference: Study Notes

A living set of notes on how LLM inference and serving work, including the questions asked along the way and the corrections that came out of them. New articles and topics get added here, not in a new doc.

## Document coverage

This document covers:

- The main inference bottlenecks and the KV cache
- Tokenization and embedding lookup
- Prefill and decode phases
- Attention, Q/K/V vectors, and KV caching
- Capacity calculations for concurrent users
- The quality, latency, and throughput trade-off
- Static and continuous batching
- Weight quantization
- GQA and MLA attention architectures
- FlashAttention and memory traffic
- The distinction between model, serving, and scheduling optimizations

## 1. The problem

Running a 7B model for yourself feels fast. Behind an API with real traffic, three problems show up:

1. **Memory grows with every token.** Each request holds state that grows linearly with its context length.
2. **Slow time to first token (TTFT).** A 16K-token prompt must be fully processed before the first output token appears.
3. **Latency gets worse as concurrency rises.** The queue fills, everyone waits longer, and eventually the GPU runs out of memory.

All three come back to one data structure: the **KV cache**.

**Question: does problem 3 cause problem 2?** No. They are separate problems.

- Problem 2 happens even with **one user**: the long prompt itself takes time to process.
- Problem 3 only happens with **many users**, even if every prompt is short.
- They can **compound**: many long prompts means heavy prefill work and big caches, so the queue grows and TTFT rises for both reasons.

Restaurant analogy: one huge complicated dish is slow even in an empty restaurant (problem 2). Fifty customers at once make everyone wait (problem 3).

## 2. Tokens, the tokenizer and embeddings

The tokenizer does two jobs:

1. **Split** text into pieces (tokens). Rare or long words get split into smaller pieces, e.g. "unbelievable" becomes un | believ | able.
2. **Look up** each piece's number (token ID) in a fixed vocabulary (roughly 32,000 to 150,000 entries).

Its final output is the **list of IDs**. The pieces are only an intermediate step.

```
"The cat sat" -> ["The", " cat", " sat"] -> [464, 3797, 3332]
```

(IDs here are made up for illustration.)

- The tokenizer works both ways: **encode** (text to IDs, going in) and **decode** (IDs to text, coming out).
- The model is just math, so it never sees the word "cat", only the ID.
- Inside the model, the first layer swaps each ID for an **embedding**: a long list of numbers (e.g. 4096) from a lookup table. That vector is what flows through attention.

**Full pipeline:** text, tokens, token IDs, embeddings, attention (Q, K, V), next token ID, text.

## 3. The two phases of inference

The model writes **one token at a time**.

|  | Prefill | Decode |
| --- | --- | --- |
| What happens | Processes all prompt tokens **in parallel**, builds their KV cache, produces the first output token | Generates the remaining tokens **one by one**, reusing and extending the cache |
| Why not parallel | The whole prompt is already known | Token 2 depends on token 1, token 3 on token 2 |
| Cache | Built here | One entry added per step |
| Controls | TTFT | How fast the answer streams |

A 500-token answer = 1 prefill + 499 decode steps.

Prefill is like reading a whole question paper at once. Decode is like writing the answer word by word.

The transformer layers (about 32 in a 7B model) hold nearly all the compute, so that is where the cost lives.

## 4. Attention: Q, K, V

To understand context, each token looks back at all earlier tokens. This is **attention**. Each token produces three vectors:

- **Query (Q):** what am I looking for?
- **Key (K):** what do I contain? (a label)
- **Value (V):** what information do I offer?

**Q is for asking. K and V are for being asked.**

### Attention formula

\[
\mathrm{Attention}(Q, K, V)
=
\underbrace{
\operatorname{softmax}\left(
\frac{QK^{\top}}{\sqrt d}
\right)
}_{\text{attention weights}}
\underbrace{V}_{\text{values}}
\]

- **Attention weights:** determined by the similarity between \(Q\) and \(K\).
- **Values:** weighted and combined to produce the attention output.
- **Scaling:** dividing by \(\sqrt d\) prevents the scores from becoming excessively large.

- Q and K decide **who to listen to** (they produce the weights).
- V is **what they say** (the actual content).
- The output is a **weighted sum of the Values**.

### The KV cache idea

When generating token 101, the model needs K and V of tokens 1 to 100. They never change, so instead of recomputing them every step, **save them**. That saved pile is the KV cache. It makes generation fast but is large, grows with every token, and is needed for every user at once.

### Why scale by the square root of d (not d)

`d` is the length of the Q/K vectors (e.g. 128). **Correction:** it is divided by the **square root** of d, not by d.

- The score is a dot product: a sum of d terms. More terms means bigger totals (e.g. 20 or 30 instead of 1 or 2).
- Softmax uses exponentials, which blow up differences. Scores like 2, 1, 0 give a smooth spread (about 66%, 24%, 10%). Scores like 20, 10, 0 give basically 100% on one token.
- The sum of d random terms grows like the square root of d, so dividing by it brings scores back to a sensible range. Dividing by d would shrink them too much.

**Question: is this only for training?** No. The same formula runs at **inference** too:

- Without it, attention spikes onto one token and the model ignores useful context, so output quality drops.
- Large scores can **overflow** in fp16 and give infinities or NaNs. (Real code also subtracts the max score before the exponential for safety.)
- The model was **trained** with this scaling, so its weights expect scores in that range. Removing it at inference breaks the output.

### Two different softmaxes (and "creativity")

**Question: does a spiky softmax make the model uncreative at inference?** It depends which softmax.

|  | Attention softmax | Output (LM head) softmax |
| --- | --- | --- |
| Where | Inside every layer, every attention head | Once, at the very end |
| How many | Many (layers x heads) | One per generated token |
| Decides | Which earlier tokens to look at | Which token comes next |
| Controlled by | Scaled by sqrt(d) | Temperature |
| Runs at inference | Yes | Yes |

- A spiky **attention** softmax is not "uncreative", it is **broken**: poor context, repetition, wrong answers, NaNs.
- Creativity lives in the **output** softmax. Low temperature gives spiky probabilities (safe, predictable). High temperature gives flatter ones (varied, riskier). That is a deliberate choice.
- In training, the output softmax is used to compute the loss. At inference it is used to **pick the next token** (greedy, or sampled with temperature).

**Clarification on the word "head":** it means two things. **Attention heads** are the parallel sub-units inside every transformer layer (e.g. 32 per layer). The **output head / LM head** is the final layer that turns the last vector into a score for every word in the vocabulary. Both run at inference. The output softmax is the last step after all the attention softmaxes have gathered context.

### The weighted sum produces one vector

**Question: does the weighted sum give a single vector?** Yes. Weights are single numbers (one per earlier token). Values are vectors. Multiplying vectors by weights and adding them gives **one vector** of the same length as each V.

The attention weights are:

\[
w_{\text{cat}}=0.7,\qquad
w_{\text{sat}}=0.2,\qquad
w_{\text{on}}=0.1
\]

The corresponding value vectors are:

\[
V_{\text{cat}}=
\begin{bmatrix}1.0\\0.0\\2.0\end{bmatrix},\qquad
V_{\text{sat}}=
\begin{bmatrix}0.0\\3.0\\1.0\end{bmatrix},\qquad
V_{\text{on}}=
\begin{bmatrix}2.0\\1.0\\0.0\end{bmatrix}
\]

The weighted sum is:

\[
\begin{aligned}
\mathrm{output}
&=w_{\text{cat}}V_{\text{cat}}
+w_{\text{sat}}V_{\text{sat}}
+w_{\text{on}}V_{\text{on}}\\
&=0.7\begin{bmatrix}1.0\\0.0\\2.0\end{bmatrix}
+0.2\begin{bmatrix}0.0\\3.0\\1.0\end{bmatrix}
+0.1\begin{bmatrix}2.0\\1.0\\0.0\end{bmatrix}\\
&=
\begin{bmatrix}0.7\\0.0\\1.4\end{bmatrix}
+
\begin{bmatrix}0.0\\0.6\\0.2\end{bmatrix}
+
\begin{bmatrix}0.2\\0.1\\0.0\end{bmatrix}\\
&=
\boxed{\begin{bmatrix}0.9\\0.7\\1.6\end{bmatrix}}
\end{aligned}
\]

- This vector is the **new, context-aware representation** of the current token.
- It happens once per token being processed: one vector per step in decode, one per prompt token in prefill.
- It happens **separately in every head**. The head outputs are concatenated and passed through a final mixing step.

## 5. One decode step, exactly

**Question: in decode, do I multiply the token's number by the model weights, get Q, K, V, add to the cache, then compute attention?** Right shape, but some words needed fixing.

1. Take the newest token. Use its **vector**, not its ID. (The ID becomes an embedding; in deeper layers it is the previous layer's output vector.)
2. Multiply that vector by the model's fixed weight matrices to get Q, K, V:

```
Q = vector x W_Q     K = vector x W_K     V = vector x W_V
```

3. **Append K and V to the cache** (before attention, so the token can attend to itself). Q is used once and thrown away.
4. Compare Q against **all K's** in the cache, divide by sqrt(d), apply softmax to get attention weights.
5. Take the weighted sum of **all V's** to get the output vector.
6. Pass through the remaining layers, then the LM head, whose softmax picks the next token.
7. That token becomes the newest token and the loop repeats.

**Three things people call "weights" (keep them apart):**

| Name | What it is |
| --- | --- |
| Model weights (W\_Q, W\_K, W\_V, ...) | Fixed matrices learned in training, never change at inference |
| Q, K, V | Vectors made fresh from each token. Not weights |
| Attention weights | The softmax percentages (0.7, 0.2, 0.1) |

Only one token is computed fresh each step. Older K and V come from the cache. This happens in **every layer and every head**, each with its own cache, so the cache is really tokens x layers x heads.

**Why only the newest token needs a Q:** older tokens already had their turn, and each token only looks backward. So Q is not cached, but K and V are, because every future token needs them. That is why it is a **KV** cache, not a QKV cache.

## 6. The capacity equation

```
available KV memory  = GPU memory - weights - overhead
max concurrent users = available KV memory / (KV per token x context length)
```

**KV cache per token:**

```
bytes per token = 2 x layers x KV heads x head size x bytes per number
```

(2 for K and V; fp16 is 2 bytes per number.)

**Mistral 7B on one A100-80GB, 4K context (from the article):**

**Available KV-cache memory:**

\[
\begin{aligned}
M_{\text{available}}
&=M_{\text{GPU}}-M_{\text{weights}}-M_{\text{overhead}}\\
&=80.0\ \mathrm{GB}-14.5\ \mathrm{GB}-8.0\ \mathrm{GB}\\
&=\boxed{57.5\ \mathrm{GB}}
\end{aligned}
\]

**KV cache per user:**

\[
\begin{aligned}
M_{\text{per user}}
&=131\ \mathrm{KB/token}\times4096\ \mathrm{tokens}\\
&=536{,}576\ \mathrm{KB}\\
&\approx\boxed{537\ \mathrm{MB}}
\end{aligned}
\]

**Estimated concurrent-user capacity:**

\[
\begin{aligned}
N_{\text{users}}
&=\frac{M_{\text{available}}}{M_{\text{per user}}}\\
&=\frac{57.5\ \mathrm{GB}}{0.537\ \mathrm{GB}}\\
&\approx\boxed{107\ \mathrm{users}}
\end{aligned}
\]

- 14.5 GB is the fp16 weights (about 7.2B numbers x 2 bytes). 8 GB is overhead.
- **Why 131 KB per token:** Mistral uses **GQA** with 8 KV heads: 2 x 32 layers x 8 x 128 x 2 bytes = 131,072 bytes. With 32 KV heads (plain MHA) it would be about 0.5 MB per token, 4x bigger.
- At **16K context** each user's cache is 4x bigger (about 2.1 GB), so only about **26 users** fit. **Context length directly divides capacity.**

This is problem 1 (memory grows with tokens) turning into problem 3 (fewer users fit, others queue).

## 7. The trade-off triangle

You can fully optimize two of three: **Quality, Latency, Throughput**.

**Definitions (clarified):**

| Term | Question it answers | Example |
| --- | --- | --- |
| **Latency** | How long does one user wait? (TTFT plus streaming speed; teams often watch the slowest users, e.g. p95, not the average) | 2 s to first token |
| **Concurrency** | How many users are being served right now? | 100 users |
| **Throughput** | How much total output per second across all users? | 5,000 tokens/sec |

**Correction:** throughput is not "number of people served at once" (that is concurrency). It is tokens per second for the whole system. Restaurant version: latency is how long your table waits, concurrency is how many tables are seated, throughput is meals leaving the kitchen per hour.

**The three corners, defined by what you give up:**

| Corner | Setup | You give up | Example |
| --- | --- | --- | --- |
| Quality + Latency | Big model, small batches | Throughput (costly per user) | Premium chat |
| Quality + Throughput | Big model, large batches | Latency (users wait) | Offline batch jobs, async agents |
| Latency + Throughput | Small or quantized model, high concurrency | Quality | Autocomplete, free tier |

**Question: is latency + throughput achieved by continuous batching?** Not quite. Your observation is true (continuous batching improves both), but it is not how that corner is defined. The corner comes from **shrinking the model**. Continuous batching is not a corner at all: it is an optimization that **pushes the whole triangle outward** without sacrificing quality. Corners are choices; optimizations are free improvements.

## 8. Batching

**Why batching raises throughput:** each decode step must read all the model weights (14 GB) from memory, and that read is the slow part. Batch of 1: read 14 GB, make 1 token. Batch of 32: read 14 GB, make 32 tokens. The read is shared.

**Question: can big batches leave the GPU idle?** Yes, with **static batching**:

1. **Waiting to fill the batch** leaves the GPU idle and makes early users wait.
2. **Finished requests leave empty slots.** A 20-token answer finishes early but its slot sits unused until the longest request (say 500 tokens) is done.

**Continuous batching** changes the batch at every step: when a request finishes, a waiting one takes its slot immediately.

**Question: does continuous batching improve both throughput and latency?** Mostly yes:

- **Throughput:** slots never sit empty.
- **Latency:** finished requests are returned immediately instead of being held until the whole batch ends, and new requests start within a few steps instead of waiting for a full batch (better TTFT).
- **Small catch:** a new request's prefill is heavy and can briefly slow other users' streaming for that step.
- It is still capped by KV memory (the capacity equation) and by how much latency you accept.

## 9. Model-level optimizations

### Weight quantization

Store weights in fewer bits: FP16 (2 bytes), INT8 (1 byte), INT4 (0.5 byte).

```
Mistral 7B (7.2B weights): FP16 about 14.5 GB, INT8 about 7 GB, INT4 about 3.6 GB
```

- **More users:** every GB freed from weights becomes KV cache. (My rough estimate: about 107, 121 and 127 users for FP16, INT8, INT4.)
- **Faster decode:** fewer bytes to read per step (real speedup is a bit less than the size ratio).
- **Cost:** rounding errors. Like rounding 0.7234 to 0.72 or 0.7. Small per number, but they add up over billions. INT8 loses little, INT4 more, lower gets worse fast.
- It shrinks the **weights**, not the KV cache, and only helps the cache indirectly by freeing space.
- This is the Latency + Throughput corner: you give up some quality.

### Grouped-Query Attention (GQA)

GQA shrinks the KV cache by making groups of query heads **share** one K and V head. In normal attention (MHA) every head has its own Q, K and V. In GQA all the query heads stay, but there are fewer K/V heads.

**Mistral 7B example:** 32 query heads and 8 KV heads, so every 4 query heads share one K/V pair.

- Each query head still asks its own question (its own Q), so the heads can still look for different things.
- Only the **K and V** are shared, and K and V are exactly what gets cached. Fewer K/V heads means a smaller cache.

**The variants, for a 32-layer model with head size 128 in fp16:**

| Variant | Query heads | KV heads | Cache per token |
| --- | --- | --- | --- |
| MHA (baseline) | 32 | 32 | about 0.5 MB |
| **GQA** (Mistral 7B) | 32 | 8 | 131 KB (4x smaller) |
| MQA (extreme case) | 32 | 1 | about 16 KB (32x smaller) |

MQA (multi-query attention) shares a single K/V for all heads. It saves the most memory but loses the most quality. GQA is the middle ground.

**Why it matters (capacity equation):**

- Smaller KV per token means more users fit. With 32 KV heads, Mistral 7B on an A100-80GB at 4K context would fit only about 26 users instead of about 107.
- Decode also gets faster, because less cache has to be read from memory at every step.
- **Cost:** a slight quality loss, since heads no longer have their own K and V.
- It is decided when the model is designed and trained. You cannot switch a model to GQA at serving time.

### Multi-Head Latent Attention (MLA)

Introduced with DeepSeek-V2. Instead of caching big K and V, **cache one small compressed latent** and rebuild per-head K and V when needed.

```
MHA: token vector -> K (big), V (big) -> cache both
MLA: token vector -> latent (small, shared for K and V) -> cache only this
                       (when needed) rebuild K and V per head
```

- **Low-rank** means K and V across heads hold a lot of redundant information, so they can be described by far fewer numbers (like a recipe versus the full dish).
- Saving (DeepSeek-V2 config, approximate): MHA about 32,768 numbers per token per layer vs MLA about 576, a cache reduction of about 93%.
- The rebuild cost is kept low because the up-projection matrices can be merged into other matrices ahead of time, so attention works directly on the small latent.
- Comparison: **MHA** is the baseline; **GQA** shares K/V across heads (fewer of them, slight quality loss); **MLA** keeps all heads but stores a compressed latent (quality close to MHA).
- MLA must be built in at **training** time. You cannot switch Mistral to MLA when serving.

### FlashAttention

**Question: does FlashAttention ditch HBM and use SRAM?** Not quite. Everything still lives in HBM. FlashAttention uses SRAM much more and touches HBM much less.

|  | HBM | SRAM |
| --- | --- | --- |
| What | GPU main memory (the 80 GB) | Tiny on-chip memory (about 20 MB on an A100) |
| Speed | Slower | Much faster (roughly 10x or more) |
| Holds | Weights, KV cache, full Q, K, V | Only what is being worked on right now |

- **Normal attention:** compute the whole score matrix (Q.K^T), write it to HBM, read it back for softmax, write again, read again for the multiply by V. For 16K tokens that matrix is huge. Attention is limited by **memory traffic**, not math.
- **FlashAttention:** split Q, K, V into **tiles** that fit in SRAM. For each tile, compute scores, softmax and weighted sum inside SRAM, and write only the final output to HBM. The big score matrix is **never written to HBM**.
- Benefits: faster (mainly prefill) and far less temporary memory for long prompts.
- It does **not** shrink the KV cache. Same math, fewer slow memory trips.

**The challenge and its solution (corrected):** softmax needs every score in a row to normalize them, but a tile only holds some. Softmax is the **problem**, not the solution. The solution is **online softmax**: keep a running maximum, running total and running partial output per row, and rescale the old values whenever a new bigger maximum appears in a later tile. The result is **exactly** the same as normal attention, not an approximation. It uses the same subtract-the-max trick used for numerical safety.

## 10. Sorting the techniques

**Question: are these all model optimizations?** Better name: **inference / serving optimizations**. Only some change the model.

| Technique | Targets | Changes the model? |
| --- | --- | --- |
| Weight quantization | Model weights | Yes (rounds them) |
| GQA | KV cache size (fewer K/V heads) | Yes (built in at training) |
| MLA | KV cache size (compressed latent) | Yes (built in at training) |
| FlashAttention | Attention computation | No (exact same result) |
| Continuous batching | Request scheduling | No |

1. **Shrink the weights' footprint:** quantization.
2. **Shrink the KV cache:** GQA and MLA.
3. **Do the same work with less waste:** FlashAttention and continuous batching (no quality loss).

Groups 1 and 2 may cost a little quality. Group 3 is free. All of them push the triangle outward.

## 11. Serving-level optimizations (to be added)

Not read yet. Continuous batching (section 8) belongs here and will be expanded when this part is covered.

## 12. Sources read so far

- [LLM inference at scale](https://www.mohith.xyz/blog/llm-inference-at-scale) (mohith.xyz): covers the KV cache, the capacity equation, the trade-off triangle, weight quantization, MLA and FlashAttention.
