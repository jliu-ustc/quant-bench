import os
from pathlib import Path
import tempfile
import unittest

import pandas as pd
from qlib.contrib.data.loader import Alpha158DL

from quant_bench.contracts import Task
from quant_bench.data.session import Session
from quant_bench.evaluation.factor.expressions import formula
from quant_bench.factor_library import FactorLibrary, POLICY, definition, read, save
from quant_bench.report import fingerprint, summarize_usage
from quant_bench.runner import Run
from test_benchmark import ROOT, public_tools, sample
from test_continuous_history import Bars, gap_task
from test_factor_library import SignalSkill, SOURCE, task as mining_task


class FeatureLibraryTests(unittest.TestCase):
    def test_alpha158_three_stages_equal_legacy_with_gaps(self):
        config = gap_task("prediction").model_dump()
        path = ROOT / "factor-library/alpha158.json"
        current = Task.model_validate(dict(config, factor_library_path=path))
        legacy = Task.model_validate(dict(config, prediction_inputs="alpha158"))
        formulas, names = Alpha158DL.get_feature_config()
        self.assertEqual(list(current.feature_library.columns.items()), list(zip(names, formulas)))
        self.assertEqual(current.feature_library.digest, legacy.feature_library.digest)
        left, right = (Session(t, Bars(), lambda *a, **kw: None) for t in (current, legacy))
        for stage in current.periods:
            pd.testing.assert_frame_equal(left.prediction_features(stage), right.prediction_features(stage),
                                          check_exact=True)

    def test_custom_vwap_requires_snapshot_support(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "vwap.json"
            save(path, {"schema_version": 1, "selected_through": "2023-12-01",
                        "factors": [{"name": "relative", "source": "$vwap/$close-1"}]})
            task = Task.model_validate(dict(gap_task("prediction").model_dump(),
                                            factor_library_path=path, prediction_inputs="bars"))
            self.assertTrue(task.feature_library.needs_vwap)
            session = Session(task, Bars(), lambda *a, **kw: None)
            result = session.prediction_features("validation")
            self.assertTrue(result.relative.notna().any())

    def test_custom_file_cutoff_order_and_pinning(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "custom.json"
            rows = [{"name": "last_close", "source": "Ref($close, 1)"},
                    {"name": "fit", "source": "Rsquare($close, 5)"}]
            doc = {"schema_version": 1, "selected_through": "2023-12-01", "factors": rows}
            save(path, doc)
            config = gap_task("prediction").model_dump(mode="json", exclude={"prediction_inputs"})
            # JSON is a YAML subset.
            taskfile = root / "fixture.yaml"
            save(taskfile, dict(config, factor_library_path="custom.json"))
            task = Task.load(taskfile)
            self.assertNotIn(str(root), str(task.public_config()))
            self.assertEqual(set(public_tools(task)), {"run_python", "trial", "submit_final", "get_market_bars",
                                                     "get_trading_calendar", "summarize_market_bars", "compute_result",
                                                     "aggregate_result"})
            save(path, dict(doc, factors=list(reversed(rows))))
            session = Session(task, Bars(), lambda *a, **kw: None)
            result = session.prediction_features("validation")
            self.assertEqual(list(result), ["last_close", "fit"])
            reference = formula("Ref($close, 1)", session.history("validation"))
            pd.testing.assert_frame_equal(result.last_close.unstack("symbol"),
                                          reference.rename_axis(columns="symbol"))
            self.assertNotEqual(Task.load(taskfile).feature_library.digest, task.feature_library.digest)
            for changes in ({"selected_through": "2024-03-01"}, {"selected_through": None},
                            {"factors": rows + rows}, {"factors": [dict(rows[0], name="y")]},
                            {"factors": [dict(rows[0], source="Ref($close,-1)")]}):
                save(path, {**doc, **changes})
                with self.assertRaises(ValueError):
                    Task.load(taskfile)

    def test_mixed_prediction_score_groups_in_either_order(self):
        for digests in (["a", "b", "a", None], [None, "a", "b", "a"]):
            with self.subTest(digests=digests), tempfile.TemporaryDirectory() as tmp:
                for i, digest in enumerate(digests):
                    row = {"status": "scored", "task_id": "t", "evaluator": "v", "metrics": {"mse": 0.25}}
                    if digest:
                        row["feature_library_hash"] = digest
                    save(Path(tmp)/str(i)/"result.json", row)
                result = summarize_usage(Path(tmp), include_scores=True)
                group = result["scores_by_task_and_evaluator"]["t"]["v"]
                self.assertEqual(group["runs"], 1)
                self.assertEqual(group["by_feature_library"]["a"]["runs"], 2)
                self.assertEqual(group["by_feature_library"]["b"]["metrics"]["mse"]["mean"], 0.25)

    def test_migrate_legacy_snapshot_idempotently(self):
        with tempfile.TemporaryDirectory() as tmp:
            lib = FactorLibrary(tmp)
            seeds = [definition(r["source"], name=r["name"]) for r in read(ROOT/"src/quant_bench/factor_seeds.json")]
            keys = sorted(f["id"] for f in seeds)
            for f in seeds:
                save(lib.root/"factors"/(f["id"]+".json"), f)
            manifest = dict(parent=None, members=keys, selected_through=None, policy=POLICY, added=keys, removed=[])
            old = fingerprint(manifest)
            legacy = lib.root/"versions"/(old+".json")
            save(legacy, manifest)
            save(lib.root/"catalog.json", {"heads": {"smoke-hfq": old}, "published": {}})
            index = lib.migrate()
            path = lib.root/index["smoke-hfq"][old]
            self.assertEqual(set(keys), {r["id"] for r in read(path)["factors"]})
            self.assertEqual(read(legacy), manifest)
            self.assertEqual(index, lib.migrate())
            self.assertEqual(keys, lib.snapshot(old)["members"])
            self.assertTrue(Task.model_validate(dict(sample("prediction").model_dump(),
                                                     factor_library_path=path)).feature_library)

    @unittest.skipUnless(os.environ.get("QUANT_BENCH_DOCKER_TESTS") == "1", "requires research image")
    def test_publish_then_train_validate_freeze_and_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = FactorLibrary(root / "library")
            skill = SignalSkill()
            run = Run(mining_task(), skill, root, factor_batch="mine", library_dir=store.root)
            try:
                run.dispatch("submit_final", {"source": SOURCE}, "freeze")
                run.finish("completed")
            finally:
                run.close()
            receipt = store.publish("mine", skill)
            path = store.root / receipt["snapshot_path"]
            self.assertEqual(path.stem, "2024-06-30_" + receipt["version"])
            self.assertEqual(len(read(path)["factors"]), 7)
            config = dict(sample("prediction").model_dump(), factor_library_path=path,
                          train=("2024-06-01","2024-06-30"), validation=("2024-07-03","2024-07-10"),
                          test=("2024-07-15","2024-07-25"))
            model = Run(Task.model_validate(config), skill, root)
            self.addCleanup(model.close)
            name = definition(SOURCE)["name"]
            frame = model.session.prediction_features("train")
            expected = formula(SOURCE, model.session.history("train")).rename_axis(columns="symbol")
            pd.testing.assert_frame_equal(frame[name].unstack("symbol"), expected)
            model_code = f"""from pathlib import Path
def predict(history, as_of, symbols):
    assert history.date.max() == as_of and 'y' not in history
    assert {name!r} in history
    value = float(Path(__file__).with_name('mean').read_text())
    return dict.fromkeys(symbols, value)
"""
            training = f"""from pathlib import Path
import pandas as pd
frame = pd.read_csv('/data/train/features.csv')
assert {name!r} in frame and frame.date.max() <= '2024-06-30'
out = Path('model')
out.mkdir()
(out/'mean').write_text(str(frame.y.mean()))
(out/'predict.py').write_text({model_code!r})
"""
            self.assertEqual(model.dispatch("run_python", {"source":training}, "train")["exit_code"], 0)
            trial = model.dispatch("trial", {"bundle_dir": "model"}, "trial")
            self.assertEqual(trial["status"], "ok", trial)
            model.dispatch("submit_final", {"candidate":trial["candidate"]}, "freeze")
            result = model.finish("completed")
            self.assertEqual(result["status"], "submitted", result)
            from quant_bench.evaluation.prediction import score_bundle
            metrics = score_bundle(model.task, model.session, model.report.path / "submission", model.research.image, "test", 90)
            self.assertGreater(metrics["pairs"], 0)
            self.assertEqual(model.task.feature_library.digest, receipt["version"])
            self.assertEqual(model.task.feature_library.document, read(path))
