# Speed: what was measured, what was tried

Rule: nothing goes in as an optimization without a number before and after, and nothing that a test
could not revert. A negative result is written down too.

## Where the time goes

`usaf.train` on a 4-layer model, local CPU, 40 steps:

| Slice | Time | Share |
|---|---|---|
| backward | 24.47 s | 76% |
| full forward | 5.72 s | 18% |
| `torch.nn.functional.linear` alone | 4.02 s | 12% |
| rest (I/O, setup, imports) | about 2.0 s | 6% |

That is 5.4 backward-engine calls per step. Each trainable layer runs its forward without a graph and
is replayed on the way back, with one `out.backward(g)` per layer. This is what allows the expert cache
to be emptied after every layer, so memory stays at one layer instead of the whole model. A single
backward over the whole graph would be faster and would not fit.

## Tried

| Change | Outcome |
|---|---|
| Pinned host memory and asynchronous copy of expert weights | **In** (commit 56142bc). The speed gain on a GPU was not measured |
| Reusing destination tensors between layers | **Rejected.** Parameter names repeat across layers, so a buffer per name would overwrite a previous layer's weights with no error. The same mistake was made once in the pinned-tensor cache (keyed by parameter name only) and a test caught it |
| Removing a redundant mask in `dequantize_4bit` | **Rejected by measurement:** 17.36 ms against 17.14 ms on 16.7M elements (1.01x). A first measurement showing 1.55x was warm-up and run order |

## Not done

- **Batched matmul on CUDA.** Every family uses the forward written for DirectML, which slices each
  expert into a 2-D matrix and runs them one by one. On CUDA a `bmm` over the stacked experts could do
  the same work with far fewer kernel launches. It must produce identical sparse gradients, element by
  element, because the method depends on them.
- **Prefetching the next layer's experts** while the current one runs.
- **Emptying the CUDA cache less often**, watching `torch.cuda.max_memory_allocated()`.
- **Preallocating the expert output** instead of building stacks on each call (0.167 s over 344 calls on CPU).

## Not a pending optimization

Using a second GPU. The forward loop calls the layers directly and never goes through
`DataParallel`, so only device 0 works. Using two would mean sharding layers across devices, which is
a redesign.
