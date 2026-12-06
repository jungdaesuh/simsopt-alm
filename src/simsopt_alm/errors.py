"""Error contract shared by physics evaluators and their solver clients."""


class UnusableEvaluation(ValueError):
    """Physics is undefined at these coordinates; a solver may try another point.

    Legacy ALM backtracks on this signal. Adaptive ALM and boxed SQP reject
    trials when the evaluator raises this exception, RuntimeError or
    FloatingPointError. A plain evaluator ValueError, initial evaluator
    failures and schema errors in returned physics propagate.
    """
