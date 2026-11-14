# Diagnosing host-memory OOM kills

The user learned that an apparent Ubuntu restart can be the Linux OOM killer terminating Python after host RAM and swap are exhausted. Kernel evidence such as `Out of memory: Killed process ... (python)` and a large `anon-rss` value distinguishes this from a GPU VRAM error.

The user now has two safety concepts for IH-10K experiments: set `DATALOADER.NUM_WORKERS` to `0` to avoid extra loader processes, and evaluate in bounded chunks so accumulated prediction results are released between processes. A short stable diagnostic should precede the 75-epoch run.

This builds on the prior lesson: `backward()` computes gradients, while `optimizer.step()` updates parameters. The next useful topic is how data-loader workers and result accumulation affect process memory.
