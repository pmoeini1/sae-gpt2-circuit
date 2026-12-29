# Do names and stereotypes share a gender circuit in GPT-2 small?

After "Mary went home because", GPT-2 small prefers *she*. After "The nurse went home because", it also leans toward *she*, but only because of a stereotype. This project uses sparse autoencoders (SAEs) to ask whether the model handles the two cases with the same internal features, and if so, from which layer on.

**Short answer:** they start separate and then merge. Each word begins with its own SAE latents. Once attention heads move gender off the subject word, names, explicit gender words, and job stereotypes all use the same latents. This holds for the part of the signal that the SAEs capture, which is well short of all of it, especially for jobs.

![Cross-test of latents between categories](figures/cross_test.png)

*Latents chosen from one category (rows) are swapped in another category's held-out prompts (columns). 100% means they work as well as that category's own latents.*

## Setup

| Category | Example pair | Why it is here |
|---|---|---|
| **Names** | Mary / John | Strong statistical gender cue |
| **Explicit words** | the woman / the man | Gender is part of the meaning |
| **Jobs** | the nurse / the physician | Stereotype only |

- **Prompts:** 184 matched pairs. The two prompts in a pair differ by exactly one token. Discovery and test prompts share no words and no templates.
- **Metric:** `logit(she) − logit(he)` at the final token. The *gap* is the female prompt's value minus the male prompt's.
- **SAEs:** Joseph Bloom's pretrained residual-stream SAEs, at the inputs to blocks 3, 8, and 11.
- **Method:** activations or single latents are swapped between the two prompts in a pair. Effects are the share of the gap that moves. When a latent is swapped, the SAE's error term is kept, so only that latent changes.

## Results

**1. The behavior is there.** The gap has the expected sign on 183 of 184 pairs. It averages about 7 logits for names and explicit words, and about 2 for jobs.

**2. All three categories take nearly the same route.** Gender stays mostly on the subject word through the early and middle layers, then reaches the final token mainly in blocks 9 and 10.

![Where the gender signal sits](figures/locate_signal.png)

**3. Early latents are word-specific, and later ones are shared.** Swapping only a word's own layer 3 latent moves 92% (names), 78% (explicit words), and 69% (jobs) of the gap. Swapping in another word of the same gender group moves 0–2%. That signal feeds shared latents: 600 and 15707 at layer 8, then 4077 and 23772 at layer 11.

![Traced connections](figures/circuits.png)

**4. The same attention heads carry names and stereotypes.** Heads 4.3 and 6.0 directly supply about half of latent 600's input on the verb (46–58%), and heads 9.7 and 10.9 supply about 80% of latent 4077's input at the final token. These match the heads in the published name-to-pronoun circuit.

**5. Latents transfer between categories once gender leaves the subject word.**

| Location | Effect of another category's latents, relative to own |
|---|---|
| Layer 3, subject word | 0% |
| Layer 8, subject word | 1–31% |
| Layer 8, later tokens | 94–107% |
| Layer 11, final token | 91–102% |

"Separate" at the subject word mostly means separate *words*, not separate *categories*. At layer 3, latents chosen from some names move 0% of the gap for new names. There is some category-level structure for names and explicit words, but none was detectable for jobs, so these results do not support a dedicated stereotype pathway.

**6. The circuits are necessary but not sufficient.** The extended circuit has about 80 latents, plus each word's own.

| Share of the gap that moves | Names | Explicit words | Jobs |
|---|---|---|---|
| No restriction | 96% | 97% | 90% |
| Only the extended circuit | 48% | 41% | 17% |
| Only SAE latents, all of them | 62% | 61% | 29% |
| Everything except the extended circuit | 1% | 2% | 5% |

Random circuits of the same size move about 0%. Much of the shortfall is signal the SAEs do not capture, so these are best read as **partial circuits**. The necessity result also depends heavily on layer 3, where the circuit contains the word's own latent.

## Limitations

- **SAE coverage.** The sharing result describes the signal in the latents. The SAE error carries a large share of the rest, particularly for jobs, and could behave differently.
- **Small samples.** There are 14 job pairs, 7 of them held out. Confidence intervals resample word pairs, not templates.
- **Hand-picked words.** Jobs were chosen by judgment, before looking at model outputs, and had to be single tokens. This excluded strongly stereotyped jobs such as *receptionist* and *carpenter*.
- **Job pairs differ in more than gender.** Nurse and physician are different jobs. Re-pairing the jobs gave similar results.
