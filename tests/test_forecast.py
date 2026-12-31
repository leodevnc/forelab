import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

import forecast


class ForecastTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.checkpoint = Path(tmp.name) / "head.safetensors"
        self.values = 50 + np.sin(np.arange(96) / 2)
        self.events = []

    def fit(self, values=None, **kwargs):
        config = dict(
            context=32, horizon=8, epochs=2, lr=0.0001, batch=16,
            output=self.checkpoint, progress=lambda p, text: self.events.append(p),
        )
        config.update(kwargs)
        return forecast.run(self.values if values is None else values, **config)

    def test_fit_and_reload(self):
        result = self.fit()
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["windows"], 96 - 32 - 2 * 8 + 1)
        self.assertEqual(len(result["losses"]), 2)
        self.assertEqual(self.events, sorted(self.events))
        self.assertEqual((self.events[0], self.events[-1]), (1, 98))
        for key in ("validation", "future"):
            prediction = result[key]
            self.assertEqual(set(prediction), {"base", "tuned", "lower", "upper"})
            self.assertTrue(all(len(p) == 8 for p in prediction.values()))
            self.assertNotEqual(prediction["tuned"], prediction["base"])
            self.assertTrue(np.all(np.less_equal(prediction["lower"], prediction["tuned"])))
            self.assertTrue(np.all(np.less_equal(prediction["tuned"], prediction["upper"])))
        loaded = forecast.predict(
            self.values[-32:], context=32, horizon=8, checkpoint=self.checkpoint
        )
        self.assertEqual(loaded, result["future"])
        self.assertEqual(
            load_file(self.checkpoint).keys(),
            forecast._model().output_patch_embedding.state_dict().keys(),
        )

    def test_holdout_has_no_effect_on_training_or_validation_forecast(self):
        first = self.fit()
        changed = self.values.copy()
        changed[-8:] += 100
        second = self.fit(changed)
        self.assertEqual(first["validation"], second["validation"])
        self.assertEqual(first["losses"], second["losses"])
        self.assertNotEqual(first["future"]["tuned"], second["future"]["tuned"])

    def test_cached_loss_and_baseline_match_native_chronos(self):
        model = forecast._model()
        data = torch.tensor(self.values, dtype=torch.float32)
        x, y = data[:64].reshape(2, 32), data[64:].reshape(2, 16)
        expected = model(context=x, target=y)
        vectors, stats = forecast._features(model, x)
        target, _ = model.instance_norm(y, stats)
        loss = forecast._loss(model.output_patch_embedding(vectors), target, model.quantiles)
        torch.testing.assert_close(loss, expected.loss)
        native_base = model(context=data[None, -40:-8]).quantile_preds[0, 4, :8]
        np.testing.assert_allclose(self.fit()["validation"]["base"], native_base.numpy())

    def test_boundaries(self):
        result = self.fit(np.ones(18), context=16, horizon=1)
        self.assertEqual(result["windows"], 1)
        json.dumps(result, allow_nan=False)
        wide = self.fit(np.arange(2176), context=2048, horizon=64, epochs=1)
        self.assertEqual(len(wide["future"]["tuned"]), 64)
        capped = self.fit(np.arange(1000), epochs=1, batch=64)
        self.assertEqual(capped["windows"], 512)

    def test_cancel_before_save(self):
        def cancel(percent, message):
            if percent >= 40:
                raise InterruptedError

        with self.assertRaises(InterruptedError):
            self.fit(progress=cancel)
        self.assertFalse(self.checkpoint.exists())

    def test_invalid_inputs(self):
        for args in [
            {"values": np.ones(47)}, {"values": np.full(96, np.nan)},
            {"values": np.ones((96, 2))}, {"batch": 3}, {"context": 15},
            {"horizon": 65}, {"epochs": 0}, {"lr": 0.01},
        ]:
            with self.subTest(keys=list(args)), self.assertRaises(ValueError):
                self.fit(**args)
        self.assertFalse(self.checkpoint.exists())


if __name__ == "__main__":
    unittest.main()
