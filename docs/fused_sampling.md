## Fused Sampling Overview

`use_fused_sampling` moves the sampling step's logits processing into the
compiled sampling graph. It covers repetition, frequency and presence penalties,
`logit_bias` and `min_p`.

### Fused penalties

Repetition, frequency and presence penalties and `logit_bias` only change the
logits of tokens a request has already seen or explicitly biased. Upstream vLLM
still applies them as a chain of eager ops over the whole `[batch, vocab]`
logits on every decode step. On RBLN that chain runs outside the compiled
sampler and dominates the step time once a request sets any of these
parameters.

With fused penalties enabled, the host tracks the touched tokens per request
and the compiled sampling graph rewrites only the vocab chunks that hold them,
right before temperature, softmax and top-k / top-p (or argmax).

Key components:

- `vllm_rbln.v1.fused_penalty` holds the shared request state, penalty plan,
  and device-side math.
- On the vLLM model path, `vllm_rbln.v1.sample.ops.fused_penalty` adapts
  `SamplingMetadata` to the shared planner. `RBLNSampler` asks for a plan each
  step, hands upstream `apply_logits_processors` the metadata without
  penalties and logit bias, and passes the plan to `sample()`. Its `warm_up()`
  compiles the fused graphs with the rest of the sampler.
- The Optimum V2 sampler builds the shared plan from the runner's CPU request
  state and sampling parameters.

## Enabling

| Flag | Default | Description |
| --- | --- | --- |
| `--rbln-use-fused-sampling` | `False` | Run penalties, logit bias and min_p inside the sampling graph. Requires `use_custom_sampler`. |

Fused sampling is disabled by default. On the vLLM model path or with the
Optimum V2 runner, enable it with `--rbln-use-fused-sampling`, or pass
`additional_config={"use_fused_sampling": True}` to `LLM(...)`.

Penalties and logit bias keep the existing path when a step runs a thinking
budget. A step also keeps the existing path when the sampler returns processed
logprobs, or when the vocab size is not a multiple of 128.

Under [speculative decoding](#speculative-decoding) the penalties run in the
rejection-sample graph, unless the step returns logprobs. Upstream vLLM rejects
logit bias and min_p there.

min_p also runs in a graph with this option on. A step with min_p applies the
penalties in a graph of their own first, since min_p reads the penalized
logits, then runs temperature, min_p and top-k / top-p as one graph. min_p is
checked as `logit >= max_logit + log(min_p)`, which needs no softmax. A step
with any other argmax-invariant logits processor keeps the existing path.

## How It Works

### One decode step

```
                 host                                         device
 ------------------------------------------------   ------------------------------
 model forward ---------------------------------->   logits [batch, vocab]
                                                              |
 RBLNSampler.forward                                          |
   FusedPenaltyState.plan()                                   |
     for each request in the batch:                           |
       new request    -> write its prompt (rep only),         |
                         logit_bias and outputs so far        |
                         into its lanes                       |
       known request  -> write only the outputs               |
                         added since the last step            |
     K = smallest bucket >= most slots any row uses           |
     copy out cidx [rows, K], lanes [rows, 3, K, 64]          |
          |                                                   v
          +------------------ upload --------------->   fused sampling graph
                                                          gather -> formula -> scatter
                                                          -> temperature -> softmax
                                                          -> top-k / top-p (or argmax)
                                                              |
 next step  <---------------------------------------   sampled tokens
```

The host work grows with the number of new tokens per step, not with the vocab
size. The device work grows with `K`, not with the vocab size.

### What each token gets

For a token `t` of a request, upstream applies, in this order:

```
l[t] += bias[t]
l[t]  = l[t] / rep  if l[t] > 0  else  l[t] * rep      (t in prompt or output)
l[t] -= freq * count[t] + pres                          (t in output)
```

Everything except the sign test depends only on the request's tokens and
sampling parameters, not on the logits. So the host precomputes three numbers
per token, and the device applies one expression:

```
add = bias[t]                      mul = rep if seen else 1
sub = freq * count[t] + pres if t in output else 0

v = l[t] + add
l[t] = (v / mul if v > 0 else v * mul) - sub
```

A token nobody touched has `(add, mul, sub) = (0, 1, 0)`, which leaves its logit
unchanged.

### Chunk layout

The logits are viewed as `[rows, vocab / 64, 64]`. A chunk is 64 consecutive
token ids, so token `t` sits in chunk `t // 64` at lane `t % 64`. A request
touches a few hundred tokens, so only a few hundred of the 2374 chunks of a
151936 vocab ever change.

A slot is one entry in a row's compact list of touched chunks. The first chunk a
request touches takes slot 0, the next new chunk takes slot 1, and so on. A token
in a chunk that already has a slot reuses that slot. For each row the host keeps:

- `cidx [rows, K]`: the chunk id held by each slot.
- `lanes [rows, 3, K, 64]`: `(add, mul, sub)` for every lane of each slot's
  chunk.

For example, with prompt tokens 5, 70 and 100 and a repetition penalty, token 5
takes slot 0 for chunk 0, token 70 takes slot 1 for chunk 1, and token 100 is
also in chunk 1 and reuses slot 1. So `cidx = [0, 1, ...]`, slot 0 holds
`mul = rep` at lane 5, and slot 1 holds it at lanes 6 and 36. Every other lane
stays at identity.

`K` is the number of slots a graph is compiled for. It is fixed per graph so the
shapes stay static, and a row usually uses fewer slots than `K`. Unused slots
repeat slot 0 (same chunk id, same lanes), so the gather and scatter always see
`K` chunks and duplicate scatter targets write the same values.

The same example drawn out, with `K = 4` to keep it small (real buckets start
at 256):

```
 logits row, viewed as chunks of 64 lanes
   chunk 0              chunk 1                   chunk 2   ...   chunk 2373
 [ ....5.......... ] [ ......6.....36...... ] [ ........ ] ... [ ........ ]

 host state for this row
   slot      0    1    2    3
   cidx    [ 0 ,  1 ,  0 ,  0 ]        slots 2, 3 are unused and repeat slot 0
   lanes   [ L0,  L1,  L0,  L0 ]       L0: mul = rep at lane 5
                                       L1: mul = rep at lanes 6, 36
                                       every other lane: (add, mul, sub) = (0, 1, 0)

 device graph
   1. gather    v = logits[cidx]                     [K, 64]: chunks 0, 1, 0, 0
   2. formula   v = v + add
                v = v / mul  if v > 0  else  v * mul
                v = v - sub                          identity lanes keep their value
   3. scatter   logits[cidx] = v                     chunk 0 gets the same values 3 times
                                                     chunks 2 .. 2373 are never read or written
   4. temperature -> softmax -> top-k / top-p (or argmax) on the full row
```

In tensor form, for all rows at once:

```
v   = gather(logits_view, cidx) + add          # [rows, K, 64]
v   = where(v > 0, v / mul, v * mul) - sub
out = scatter(logits_view, cidx, v)
-> temperature -> softmax -> top-k / top-p   (or argmax)
```

### Incremental host updates

- A new request is filled from its prompt, its output so far and its
  `logit_bias`.
- After that, each step adds only the output tokens produced since the last
  step. A token is penalized once, however often it repeats. Its frequency term
  is updated on every occurrence.
- Requests are keyed by request id, so new and reordered rows need no special
  handling. A request's state is dropped when it finishes, not when a step
  leaves it out: a prefill step lists only the new request. Padded rows of the
  batch bucket stay at identity.
- The prompt is written into the lanes only with a repetition penalty. Frequency and
  presence read output tokens only, so they never take slots for the prompt.
- Each request stores only its used slots. The tail that repeats slot 0 is
  filled when the step's buffer is assembled.
- A batch of one is laid out as two half-vocab rows.

### Speculative decoding

Each row of a rejection-sampling step is penalized for its own history, as
upstream does:

```
 outputs o, drafts d0 d1 d2

 target 0   o
 target 1   o + d0
 target 2   o + d0 + d1
 bonus      o + d0 + d1 + d2
```

A draft's penalty goes into the step's buffer only, so a rejected draft leaves
the request's lanes unchanged.

One plan covers the target rows, then the bonus rows. Its buffers are two
optional inputs of the rejection-sample graph, which adds two graphs per `K`:
greedy and random.

### Shapes and compilation

A fused graph is keyed by its kind (greedy, top-k / top-p, or penalties only
for min_p steps),
the number of rows, the row vocab size and `K`. Penalty values, bias values,
temperature, top-k and top-p are tensor data, so changing them never
recompiles. An unused top-k or top-p enters as `vocab size` or `1.0`, so every
filter combination takes the same graph.

`K` comes from a fixed set per row size: 256, 512, 1024 and a cap, the largest
multiple of 64 within the row's chunk count (1152 for the half rows of a batch of
one and 2368 for full rows, with a 151936 vocab). Each step uses the smallest
`K` that fits the live requests, so it drops back once a long request leaves.
Every sampler graph key has its own code object, and warm-up compiles every `K`,
so serving never compiles a new graph.

A request that touches more chunks than the cap takes the existing path for that
step.

## Limitations

- Lane parameters are uploaded as fp16.
- The vocab size must be a multiple of 128 and at least 8192.
