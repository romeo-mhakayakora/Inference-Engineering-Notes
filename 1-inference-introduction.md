# LLM Inference: Study Notes

A living set of notes on how LLM inference and serving work, including the questions asked along the way and the corrections that came out of them. New articles and topics get added here, not in a new doc.

## What this document covers

- **1. The problem:** memory growth, slow TTFT, latency under load, and why they all trace back to the KV cache
- **2. Tokens and embeddings:** the tokenizer, token IDs, embeddings
- **3. Prefill and decode:** the two phases of inference
- **4. Attention:** Q, K, V, the KV cache idea, scaling by the square root of d, the two softmaxes, the weighted sum
- **5. One decode step:** what happens, in order, for each new token
- **6. The capacity equation:** how many users fit on a GPU
- **7. The trade-off triangle:** quality, latency, throughput
- **8. Batching:** static versus continuous batching
- **9. Model-level optimizations:** weight quantization, GQA, MLA, FlashAttention
- **10. Sorting the techniques:** which ones change the model and which don't
- **11. Serving-level optimizations:** the KV cache itself, continuous batching, PagedAttention, prefix caching, RadixAttention, KV cache quantization, speculative decoding (in progress)
- **12. Sources read so far**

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

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d}}\right) V$$

The softmax part gives the **weights**, and $V$ holds the **values**.

- Q and K decide **who to listen to** (they produce the weights).
- V is **what they say** (the actual content).
- The output is a **weighted sum of the Values**.

### The KV cache idea

When generating token 101, the model needs K and V of tokens 1 to 100. They never change, so instead of recomputing them every step, **save them**. That saved pile is the KV cache. It makes generation fast but is large, grows with every token, and is needed for every user at once.

**Why it is worth it (the complexity point):** without the cache, every decode step recomputes K and V for all earlier tokens. Step 1 costs 1, step 2 costs 2, and so on, so generating $n$ tokens costs about $\frac{n^2}{2}$ computations, written $O(n^2)$. With the cache, each step computes K and V only for the new token, so the total is about $n$, written $O(n)$. Double the length: about 4x the work without the cache, 2x with it.

**Correction from my question:** it is quadratic becoming linear, not "non-linear to constrained linear". The cache **trades memory for compute**: the compute stopped being the problem and memory became the problem, which shows up in the capacity equation. One catch: attention still reads all cached K and V at every step, so that part keeps growing with length. The cache removes repeated **recomputing**, not **reading**.

### Why scale by the square root of d (not d)

$d$ is the length of the Q/K vectors (e.g. 128). **Correction:** it is divided by the **square root** of $d$, not by $d$.

- The score is a dot product, a sum of $d$ terms: $q_1 k_1 + q_2 k_2 + \cdots + q_d k_d$. More terms means bigger totals (e.g. 20 or 30 instead of 1 or 2).
- Softmax uses exponentials, which blow up differences. Scores like 2, 1, 0 give a smooth spread (about 66%, 24%, 10%). Scores like 20, 10, 0 give basically 100% on one token.
- The sum of $d$ random terms grows like $\sqrt{d}$, so dividing by $\sqrt{d}$ brings scores back to a sensible range. Dividing by $d$ would shrink them too much.

**Question: is this only for training?** No. The same formula runs at **inference** too:

- Without it, attention spikes onto one token and the model ignores useful context, so output quality drops.
- Large scores can **overflow** in fp16 and give infinities or NaNs. (Real code also subtracts the max score before the exponential for safety.)
- The model was **trained** with this scaling, so its weights expect scores in that range. Removing it at inference breaks the output.

### Two different softmaxes (and "creativity")

**Question: does a spiky softmax make the model uncreative at inference?** It depends which softmax.

|  | Attention softmax | Output (LM head) softmax |
| --- | --- | --- |
| Where | Inside every layer, every attention head | Once, at the very end |
| How many | Many (layers × heads) | One per generated token |
| Decides | Which earlier tokens to look at | Which token comes next |
| Controlled by | Scaled by $\sqrt{d}$ | Temperature |
| Runs at inference | Yes | Yes |

- A spiky **attention** softmax is not "uncreative", it is **broken**: poor context, repetition, wrong answers, NaNs.
- Creativity lives in the **output** softmax. Low temperature gives spiky probabilities (safe, predictable). High temperature gives flatter ones (varied, riskier). That is a deliberate choice.
- In training, the output softmax is used to compute the loss. At inference it is used to **pick the next token** (greedy, or sampled with temperature).

**Clarification on the word "head":** it means two things. **Attention heads** are the parallel sub-units inside every transformer layer (e.g. 32 per layer). The **output head / LM head** is the final layer that turns the last vector into a score for every word in the vocabulary. Both run at inference. The output softmax is the last step after all the attention softmaxes have gathered context.

### The weighted sum produces one vector

**Question: does the weighted sum give a single vector?** Yes. Weights are single numbers (one per earlier token). Values are vectors. Multiplying vectors by weights and adding them gives **one vector** of the same length as each V.

Weights: cat 0.7, sat 0.2, on 0.1.

$$V_{\text{cat}} = [1.0,\ 0.0,\ 2.0], \quad V_{\text{sat}} = [0.0,\ 3.0,\ 1.0], \quad V_{\text{on}} = [2.0,\ 1.0,\ 0.0]$$

$$\text{output} = 0.7\,V_{\text{cat}} + 0.2\,V_{\text{sat}} + 0.1\,V_{\text{on}} = [0.9,\ 0.7,\ 1.6]$$

- This vector is the **new, context-aware representation** of the current token.
- It happens once per token being processed: one vector per step in decode, one per prompt token in prefill.
- It happens **separately in every head**. The head outputs are concatenated and passed through a final mixing step.

## 5. One decode step, exactly

**Question: in decode, do I multiply the token's number by the model weights, get Q, K, V, add to the cache, then compute attention?** Right shape, but some words needed fixing.

1. Take the newest token. Use its **vector**, not its ID. (The ID becomes an embedding; in deeper layers it is the previous layer's output vector.)
2. Multiply that vector by the model's fixed weight matrices to get Q, K, V:

$$Q = x W_Q, \qquad K = x W_K, \qquad V = x W_V$$

Here $x$ is the token's vector.

3. **Append K and V to the cache** (before attention, so the token can attend to itself). Q is used once and thrown away.
4. Compare Q against **all K's** in the cache, divide by $\sqrt{d}$, apply softmax to get attention weights.
5. Take the weighted sum of **all V's** to get the output vector.
6. Pass through the remaining layers, then the LM head, whose softmax picks the next token.
7. That token becomes the newest token and the loop repeats.

**Three things people call "weights" (keep them apart):**

| Name | What it is |
| --- | --- |
| Model weights ($W_Q$, $W_K$, $W_V$, ...) | Fixed matrices learned in training, never change at inference |
| Q, K, V | Vectors made fresh from each token. Not weights |
| Attention weights | The softmax percentages (0.7, 0.2, 0.1) |

Only one token is computed fresh each step. Older K and V come from the cache. This happens in **every layer and every head**, each with its own cache, so the cache is really tokens × layers × heads.

**Why only the newest token needs a Q:** older tokens already had their turn, and each token only looks backward. So Q is not cached, but K and V are, because every future token needs them. That is why it is a **KV** cache, not a QKV cache.

## 6. The capacity equation

$$\text{available KV memory} = \text{GPU memory} - \text{weights} - \text{overhead}$$

$$\text{max concurrent users} = \frac{\text{available KV memory}}{\text{KV per token} \times \text{context length}}$$

**KV cache per token:**

$$\text{bytes per token} = 2 \times L \times H_{kv} \times d_h \times b$$

where $2$ is for K and V, $L$ is the number of layers, $H_{kv}$ is the number of KV heads, $d_h$ is the head size, and $b$ is bytes per number (2 for fp16).

**Mistral 7B on one A100-80GB, 4K context (from the article):**

$$\text{available} = 80 - 14.5 - 8 = 57.5\ \text{GB}$$

$$\text{per user} = 131\ \text{KB} \times 4096 \approx 537\ \text{MB}$$

$$\text{max users} = \frac{57.5\ \text{GB}}{537\ \text{MB}} \approx 107$$

- 14.5 GB is the fp16 weights (about $7.2\text{B} \times 2$ bytes). 8 GB is overhead.
- **Why 131 KB per token:** Mistral uses **GQA** with 8 KV heads: $2 \times 32 \times 8 \times 128 \times 2 = 131{,}072$ bytes. With 32 KV heads (plain MHA) it would be about 0.5 MB per token, 4x bigger.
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

- **Normal attention:** compute the whole score matrix ($QK^\top$), write it to HBM, read it back for softmax, write again, read again for the multiply by V. For 16K tokens that matrix is huge. Attention is limited by **memory traffic**, not math.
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

## 11. Serving-level optimizations

These techniques change how requests are scheduled, how cache memory is managed and how tokens are generated. They don't change the model itself. (KV cache quantization adds a little rounding error; the rest keep the output the same.)

### The KV cache itself

The article calls the cache the **first and biggest optimization**. Everything else in this section either shrinks it, manages its memory, reuses it or works around its cost. (The basics of what it stores are in section 4.)

- **What it stores:** the K and V of every token already processed, for every layer and head.
- **Without it:** each decode step recomputes K and V for every earlier token. That is $O(n)$ work per step and $O(n^2)$ over a whole generation.
- **With it:** each step computes K and V only for the new token, so the total projection work becomes $O(n)$.

For a 1,000-token answer:

$$\text{Without the cache: } 1 + 2 + \cdots + 1000 = \frac{1000 \times 1001}{2} \approx 500{,}000 \text{ K/V computations}$$

$$\text{With the cache: } 1 \times 1000 = 1000 \text{ K/V computations}$$

**The trade:** the cache swaps **memory for compute**. Compute stopped being the problem, and memory became the constraint. That is the capacity equation: each token has a fixed cache cost, each user holds many tokens, and the GPU only has so much memory left after the weights.

**Corrections to remember:**

- It is quadratic becoming linear, not "non-linear to constrained linear". Memory is the **cost** of the trade, not a constraint on the linearity.
- The article's claim is about the K/V **projection** work. Attention still reads all cached K and V at every step, so the cache removes repeated **recomputing**, not **reading**.

| Problem the cache creates | Technique that addresses it |
| --- | --- |
| Each entry is too big | GQA, MLA, KV cache quantization (sections 9 and below) |
| Memory is wasted around it | PagedAttention |
| Throwing it away repeats work | Prefix caching, RadixAttention |

### Continuous batching

Covered in section 8. The batch changes at every step: when a request finishes, a waiting one takes its slot immediately, so slots never sit empty.

### PagedAttention

Inspired by virtual memory in operating systems.

**The problem:** early systems reserved one contiguous chunk of memory per request, sized for the **maximum** possible output, because the answer length is unknown in advance. If the limit is 4,096 tokens and the answer is 300, the rest sits empty and nobody else can use it. Two kinds of waste:

- **Reserved but unused:** the empty part of each chunk.
- **Fragmentation:** gaps between chunks that are too split up to fit a new request.

The vLLM paper measured existing systems using as little as about 20% of their KV memory for real tokens, so about 80% was wasted. In the capacity equation, far fewer users fit than should.

**The idea (OS analogy):** a program thinks it has one continuous block of memory, but the OS splits it into small pages placed anywhere in RAM, with a page table remembering where. PagedAttention does the same for the KV cache:

1. Split the cache into small fixed-size **blocks** (e.g. 16 tokens).
2. **Allocate blocks on demand**, only when the current one fills up.
3. Keep a **block table per request** listing which physical blocks hold its tokens, in order. The blocks can be anywhere.

Example: a 40-token request needs 3 blocks (16, 16, 8). The only waste is the unfilled part of the last block, at most one block per request. When it finishes, its blocks return to the free pool.

**Why "Attention" is in the name:** attention normally expects K and V in one continuous array. With scattered blocks, the attention kernel has to look up the block table to find each piece.

**Results:** waste drops from about 80% to a few percent, more requests fit on the same GPU, and the vLLM authors report 2 to 4 times higher throughput.

| Technique | What it attacks |
| --- | --- |
| GQA and MLA | The **size of each token's** cache entry |
| PagedAttention | The **wasted space** around the cache |

They stack. PagedAttention does not change the model, and the output is identical.

### Prefix caching

In a multi-turn chat, every new turn resends the whole prior conversation, and many requests share the same system prompt. Prefix caching **keeps the KV cache for prompts it has already seen**, so a new request only needs prefill for the part that is new. This cuts compute and TTFT.

**Question: can KV caching cover a prompt plus its response, and also whole conversations?**

- **Within one request: always.** Prefill builds the cache for the prompt, decode extends it with each generated token.
- **Across a conversation: only if the server deliberately keeps it.** By default a chat is stateless: the app resends the full history each turn, and the cache of a finished request is thrown away to free memory.

```
Turn 1: prompt 1,000 + answer 200 -> cache holds 1,200 tokens
Turn 2: history 1,200 + new message 50 = 1,250 tokens
Without reuse: prefill all 1,250
With reuse:    reuse 1,200 cached, prefill only the new 50
```

**The catch: it must be an exact prefix.** A token's K and V depend on all tokens before it. If anything earlier changes, every K and V after that point is wrong. So only the **identical beginning** of the new prompt can be reused, up to the first difference. It helps for multi-turn chats, a long shared system prompt, and the same document asked about many times.

**Question: is keeping caches in memory worth it, if prefill isn't the main bottleneck?** It depends on the workload.

- For chat with short prompts and long answers, most time is **decode**, which prefix caching does not touch. Rough estimate for a 7B model on an A100 (my numbers, not the article's): prefill of 1,250 tokens about 0.1 s, decode of 200 tokens about 2 to 4 s.
- For **long prompts and short answers** (document Q&A, RAG, code assistants, agent loops), prefill dominates, and prefill grows faster than linearly with prompt length. A 16K prompt can take around 1.5 to 2 s or more. Prefill also delays other users' decode steps while it runs, so skipping it helps everyone's streaming.

| Metric | What dominates | Does prefix caching help? |
| --- | --- | --- |
| TTFT | Prefill | Yes, a lot |
| Streaming speed | Decode | No |
| Total throughput | Mix of both | Yes if prefill is a big share |

**The cost is memory:** a kept cache holds GPU memory while it waits, which comes out of the capacity equation. It is the same trade as the KV cache itself, memory for compute. Worth it when $P(\text{reuse}) \times t_{\text{saved}}$ beats the cost of the memory held, where $P(\text{reuse})$ is the chance the prefix is reused and $t_{\text{saved}}$ is the prefill time saved. Servers evict the least recently used caches when space runs out. Some systems move idle caches to CPU memory or disk (not verified, treat as a pointer). PagedAttention makes sharing cheaper, since requests with the same prefix can point to the **same blocks**.

### RadixAttention

SGLang generalizes prefix caching. It keeps cached KV for all requests in a **radix tree** keyed by token sequences. Shared beginnings are stored once, and the tree splits only where prompts differ.

```
root
 └─ [system prompt]              <- stored once, shared by all
      ├─ [question A]
      ├─ [question B]
      └─ [few-shot examples]
           └─ [question C]
```

1. A new prompt walks down the tree to find the **longest matching token prefix** already in memory.
2. It reuses that cached KV and computes only the rest, which is added as a new branch.
3. When memory is tight, the **least recently used** branches are evicted.

It pays off when requests share structure: common system prompts, few-shot examples, multi-turn chat, agent loops. The SGLang authors report up to about 5x higher throughput on these prefix-heavy workloads (their number, not a general promise). vLLM and SGLang are serving engines, the software that runs the model and does the batching and caching.

### KV cache quantization

Store the cache in FP8 instead of FP16. Same idea as weight quantization, aimed at a different target:

| Technique | What it shrinks |
| --- | --- |
| Weight quantization | The model's weights (the fixed part) |
| KV cache quantization | The cache (grows with every token and user) |

FP8 is 1 byte per number instead of 2, so each token's cache entry halves.

| Cache format | Per token | Per user at 4K | Users that fit |
| --- | --- | --- | --- |
| FP16 | 131 KB | about 537 MB | about 107 |
| FP8 | 65.5 KB | about 268 MB | about 214 |

(The 214 is my estimate from the article's 57.5 GB of free memory.) Decode also reads less cache per step. The cost is rounding error, which the article says is typically negligible; that depends on the model. It stacks with weight quantization.

### Speculative decoding

Decode is slow because it is sequential: one token per forward pass of the big model, and each pass must read all the weights from memory.

**Key insight: checking is cheaper than generating.** Generating 5 tokens needs 5 sequential passes. Checking 5 given tokens takes **one parallel pass**, like prefill. One pass over 5 tokens costs only slightly more than one over 1 token, since weight reading dominates.

| Model | Size | Job |
| --- | --- | --- |
| Draft | Small and fast (e.g. 1B) | Quickly **guess** the next several tokens |
| Target | Large, the one you want answers from (e.g. 70B) | **Check** the guesses in one parallel pass |

**One round, example.** Prompt: "The cat sat on the". The draft guesses `mat` `and` `purred` `loudly`. The target runs one pass over prompt plus guesses and works out what it would say at every position:

| Input token | Target would say next | Draft guessed | Match? |
| --- | --- | --- | --- |
| the (last prompt token) | mat | mat | yes |
| mat | and | and | yes |
| and | fell | purred | no |
| purred | (something) | loudly | ignored |

Keep the longest correct prefix (`mat`, `and`), use the target's own token (`fell`) at the first mismatch, and throw away everything after it. That is 3 tokens from one big-model pass. If all guesses match, the target adds a free bonus token. The worst case is still 1 token per pass, plus the draft's wasted work.

**Question: how does the big model compare the guesses without generating them the normal way?** It does generate, using its normal forward pass, but at **every position at once**. Attention is causal (each position only looks backward), so a pass already outputs "what comes next" at every position. In prefill we throw away all but the last. In normal decode the next input does not exist yet, so we must wait. The draft **supplies the missing inputs**, so the target can run one parallel pass. Outputs after the first mismatch are useless, since they were computed from a wrong history. The K and V for rejected tokens are discarded from the cache.

**When it pays off:** when the draft is usually right (predictable text like boilerplate, code, repeated phrases). When it is often wrong, there is little gain and the draft overhead can cost time.

**Still to cover:** the acceptance rule, which is why the article says the output distribution is **identical** to the target model alone.

## 12. Sources read so far

- [LLM inference at scale](https://www.mohith.xyz/blog/llm-inference-at-scale) (mohith.xyz): covers the KV cache, the capacity equation, the trade-off triangle, weight quantization, MLA and FlashAttention.
