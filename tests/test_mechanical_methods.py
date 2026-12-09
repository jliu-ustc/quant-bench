"""Exercise the public mechanical methods with the same offline interpreter as research runs."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
import pandas as pd

from quant_bench.baselines import factor, prediction
from quant_bench.evaluation.factor.expressions import syntax_tree
from quant_bench.research.runtime import container


@unittest.skipUnless(os.environ.get("QUANT_BENCH_DOCKER_TESTS") == "1", "requires Docker")
class MechanicalMethods(unittest.TestCase):
    def test_search_train_and_infer(self):
        rng = np.random.default_rng(22)
        dates = pd.bdate_range("2020-01-02", periods=260)
        symbols = [f"S{n:02d}" for n in range(12)]
        index = pd.MultiIndex.from_product([dates,symbols], names=["date","symbol"])
        close = rng.uniform(8,14,len(index))
        bars = pd.DataFrame(dict(close=close, open=close*rng.uniform(.97,1.03,len(index)),
                                 high=close*1.04, low=close*.96, volume=rng.uniform(800,2000,len(index)),
                                 vwap=close*rng.uniform(.99,1.01,len(index)), y=rng.normal(0,.01,len(index))),index=index)
        with tempfile.TemporaryDirectory() as tmp:
            train = Path(tmp)
            train.chmod(0o755)
            bars.to_csv(train/"bars.csv")
            bars.assign(ROC5=bars.groupby(level="symbol").close.pct_change(5)).to_csv(train/"features.csv")
            image = os.environ.get("QUANT_BENCH_IMAGE_V2","quant-bench-research:2")
            with container(image, 900, [(train, "/data/train")]) as name:
                def execute(program):
                    return subprocess.run(["docker","exec","-i",name,"python","-I","-"], input=program,
                                          capture_output=True,text=True,check=True,timeout=180).stdout
                for method in factor.METHODS:
                    with self.subTest(search=method):
                        output = execute(factor.search_script(method))
                        formulas = json.loads(output.strip().splitlines()[-1])
                        self.assertGreater(len(formulas), 0)
                        self.assertLessEqual(len(formulas), 5)
                        for expression in formulas:
                            syntax_tree(expression)
                for method in prediction.METHODS:
                    with self.subTest(predictor=method):
                        output = execute(prediction.training_script(method) + """
import json
import pandas as pd
import numpy as np
history = pd.read_csv('/data/train/features.csv', parse_dates=['date']).drop(columns='y')
as_of = history.date.max()
symbols = sorted(history.symbol.unique())
pred = runpy.run_path(str(p/'predict.py'))['predict'](history, as_of, symbols)
assert set(pred) == set(symbols) and np.isfinite(list(pred.values())).all()
print(json.dumps(len(pred)))
""")
                        self.assertEqual(json.loads(output.strip().splitlines()[-1]), len(symbols))
