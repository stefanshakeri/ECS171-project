## Preliminary Findings (Smoke Test)

We ran a smoke test to check the full pipeline before the main experiment. It covered every method on both datasets: one seed, 3 trials per run, 1 training epoch per trial, on the full 50k training split. That makes 8 runs and 24 trials. These results check that the pipeline works; they do not compare the methods.

**Table 1.** Best validation accuracy after 3 trials, and test accuracy of that configuration (seed 0, 1 epoch).

| Method | MNIST val | MNIST test | Fashion-MNIST val | Fashion-MNIST test |
|---|---|---|---|---|
| Random search | **0.946** | **0.950** | 0.778 | 0.777 |
| LLM, error feedback | 0.935 | 0.937 | **0.837** | **0.831** |
| LLM, failed flag | 0.928 | 0.933 | **0.837** | **0.831** |
| LLM, blind | 0.935 | 0.942 | 0.836 | 0.828 |

**The pipeline works end to end.**
- All 18 LLM calls returned valid JSON within the search-space bounds, so no trials were lost to invalid proposals.
- Test accuracy stayed within 0.01 of validation accuracy in every run, so the validation set is a reliable stand-in for model selection.

**The LLM proposes conventional settings.**
- Every LLM proposal used tanh, batch size 20 and no L2 penalty.
- Learning rates ranged only from 0.01 to 0.3, and hidden units from 256 to 1024.
- The first proposal was nearly identical in every condition (learning rate 0.1, 512 hidden units), which is a textbook default.
- This starting point paid off on Fashion-MNIST, where the LLM beat random search by about 6 points (0.837 vs. 0.778).
- On MNIST, random search came out ahead. Its best trial used a learning rate of 1.08, batch size 100 and only 51 hidden units, a region the LLM never tried.
- With one seed and three trials the comparison is anecdotal. Still, it shows the trade-off the full study will measure: an LLM can start strong from prior knowledge, but it may explore less than random search.

**The original failure rule missed failed trials.**
- Under the proposal's rule (NaN loss or chance-level accuracy), none of the 24 trials failed. Yet one LLM trial (tanh, learning rate 0.3, 1024 hidden units) ended with a training loss of 5.32, worse than uniform guessing (ln 10 ≈ 2.30). It still scored 79% validation accuracy.
- Saturating activations at high learning rates blow up without producing NaN. We therefore added the rule that a trial also fails when its final training loss is above ln 10.

**Cost.**
- Each LLM call used about 770–1,060 input tokens and 44–312 output tokens. That puts the full experiment at about **$2.88** in API cost.
- The bigger cost is compute. The LLM always chose batch size 20, which made its trials 3–4× slower than a batch-size-100 trial (17–24 s vs. 5.5 s per epoch). As a result, each LLM run took roughly twice as long as a random-search run (82–95 s vs. 41–47 s).
- For the full runs we plan to train on a 10k-image subsample of the training set to keep the 300-trial-per-method grid feasible.
