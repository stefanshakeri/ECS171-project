## Literature Review

**Random and model-based search.** Bergstra and Bengio [1] showed that random search finds hyper-parameters at least as good as grid search with far fewer trials. Their explanation is that only a few hyper-parameters matter for any given dataset ("low effective dimensionality"), and a grid wastes most of its trials varying the rest. Sequential model-based methods make the search adaptive: they fit a model of the trial results so far and use it to choose the next trial. The Tree-structured Parzen Estimator (TPE) [2] and Gaussian-process Bayesian optimization [3] both outperform random search when trials are expensive. Hyperband [4] cuts the cost of each trial by stopping weak configurations early, and BOHB [5] combines this with model-based proposals. Feurer and Hutter [6] survey the field. None of these methods gets to use prior knowledge of how neural networks behave. Each starts from no knowledge and learns from trial scores alone.

**LLMs as optimizers.** Yang et al. [7] (OPRO) frame optimization as prompting: the LLM sees past solutions with their scores and proposes better ones. Zhang et al. [8] applied this idea to hyper-parameter optimization and found that, under small trial budgets, LLM proposers match or beat random search and Bayesian optimization. LLAMBO [9] places an LLM inside the Bayesian optimization loop, where it generates candidates and predicts their scores, and it is strongest in the first few trials.

**Gap.** Prior work scores LLM proposers mainly on final accuracy. Our study instead compares an LLM with random search on two questions: how quickly each finds a good configuration, and whether feedback about failed trials helps the LLM avoid regions that fail, such as learning rates that cause divergence. We use the MNIST [10] and Fashion-MNIST [11] benchmarks.

### References
[1] J. Bergstra and Y. Bengio, "Random search for hyper-parameter optimization," *JMLR*, vol. 13, pp. 281–305, 2012.
[2] J. Bergstra, R. Bardenet, Y. Bengio, and B. Kégl, "Algorithms for hyper-parameter optimization," in *NeurIPS*, 2011.
[3] J. Snoek, H. Larochelle, and R. P. Adams, "Practical Bayesian optimization of machine learning algorithms," in *NeurIPS*, 2012.
[4] L. Li, K. Jamieson, G. DeSalvo, A. Rostamizadeh, and A. Talwalkar, "Hyperband: A novel bandit-based approach to hyperparameter optimization," *JMLR*, vol. 18, no. 185, 2018.
[5] S. Falkner, A. Klein, and F. Hutter, "BOHB: Robust and efficient hyperparameter optimization at scale," in *ICML*, 2018.
[6] M. Feurer and F. Hutter, "Hyperparameter optimization," in *Automated Machine Learning*, F. Hutter, L. Kotthoff, and J. Vanschoren, Eds. Springer, 2019.
[7] C. Yang, X. Wang, Y. Lu, H. Liu, Q. V. Le, D. Zhou, and X. Chen, "Large language models as optimizers," in *ICLR*, 2024.
[8] M. R. Zhang, N. Desai, J. Bae, J. Lorraine, and J. Ba, "Using large language models for hyperparameter optimization," arXiv:2312.04528, 2023.
[9] T. Liu, N. Astorga, N. Seedat, and M. van der Schaar, "Large language models to enhance Bayesian optimization," in *ICLR*, 2024.
[10] Y. LeCun, L. Bottou, Y. Bengio, and P. Haffner, "Gradient-based learning applied to document recognition," *Proc. IEEE*, vol. 86, no. 11, pp. 2278–2324, 1998.
[11] H. Xiao, K. Rasul, and R. Vollgraf, "Fashion-MNIST: A novel image dataset for benchmarking machine learning algorithms," arXiv:1708.07747, 2017.
