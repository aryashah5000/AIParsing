# Backward computes gradients; step updates parameters

The user correctly explained that `backward()` computes gradients while `optimizer.step()` uses those gradients to update model parameters; removing `step()` prevents learning even though gradients are calculated. This establishes the basic training-loop contract and unlocks lessons on gradient accumulation, `zero_grad()`, optimizer state, and learning rates.
