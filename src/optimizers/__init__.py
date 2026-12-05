from functools import partial

from .bayes_opt import BayesOpt
from .llm_optimizer import LLMOptimizer
from .random_search import RandomSearch

METHODS = {
    "random": RandomSearch,
    "bo_tpe": BayesOpt,
    "llm_flag": partial(LLMOptimizer, mode="flag"),
    "llm_error": partial(LLMOptimizer, mode="error"),
    "llm_blind": partial(LLMOptimizer, mode="blind"),
}
