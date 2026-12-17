"""Проверка API без отдельного процесса Uvicorn."""

import unittest

import numpy as np
from fastapi.testclient import TestClient

from api import app

MODEL = "/v2/models/mosaic"


class TestMosaicAPI(unittest.TestCase):
    def setUp(self):
        self.client = self.enterContext(TestClient(app))
        self.metadata = self.client.get(MODEL).json()
        self.input = self.metadata["inputs"][0]

    def test_metadata_and_health(self):
        self.assertEqual(self.client.get("/v2").json()["extensions"], [])
        self.assertTrue(self.client.get("/v2/health/live").json()["live"])
        self.assertTrue(self.client.get("/v2/health/ready").json()["ready"])
        self.assertEqual(
            self.client.get(f"{MODEL}/ready").json(), {"name": "mosaic", "ready": True}
        )
        self.assertEqual(self.input["shape"], [1, 3, 224, 224])
        self.assertEqual(self.input["datatype"], "FP32")
        self.assertEqual(self.metadata["platform"], "onnx_onnxv1")

    def test_inference_from_metadata(self):
        # Как и автопроверка, строим запрос по описанию, полученному от сервера.
        image = np.random.default_rng(42).integers(0, 256, size=self.input["shape"])
        output = self.metadata["outputs"][0]
        request = {
            "id": "test",
            "inputs": [{**self.input, "data": image.ravel().tolist()}],
            "outputs": [{"name": output["name"]}],
        }
        response = self.client.post(f"{MODEL}/infer", json=request)
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["model_name"], self.metadata["name"])
        self.assertEqual(body["model_version"], self.metadata["versions"][0])
        self.assertEqual(body["id"], "test")
        result = body["outputs"][0]
        values = result.pop("data")
        self.assertEqual(result, output)
        self.assertEqual(len(values), image.size)
        self.assertTrue(np.isfinite(values).all())

        # Тот же рисунок в виде вложенных списков должен дать тот же результат.
        response = self.client.post(
            f"{MODEL}/versions/1/infer",
            json={"inputs": [{**self.input, "data": image.tolist()}]},
        )
        self.assertEqual(response.status_code, 200)
        np.testing.assert_allclose(response.json()["outputs"][0]["data"], values)

    def test_invalid_requests(self):
        tensor = {**self.input, "data": [0] * int(np.prod(self.input["shape"]))}
        cases = {
            "missing inputs": {},
            "no inputs": {"inputs": []},
            "extra input": {"inputs": [tensor, tensor]},
            "length": {"inputs": [{**tensor, "data": [0]}]},
            "shape": {"inputs": [{**tensor, "shape": [1]}]},
            "datatype": {"inputs": [{**tensor, "datatype": "INT32"}]},
            "name": {"inputs": [{**tensor, "name": "unknown"}]},
            "output": {"inputs": [tensor], "outputs": [{"name": "unknown"}]},
        }
        for case, request in cases.items():
            with self.subTest(case=case):
                response = self.client.post(f"{MODEL}/infer", json=request)
                self.assertEqual(response.status_code, 400)
                self.assertIsInstance(response.json()["error"], str)

        response = self.client.get("/v2/models/unknown")
        self.assertEqual(response.status_code, 404)
        self.assertIn("error", response.json())
        self.assertEqual(self.client.get(f"{MODEL}/ready").status_code, 200)
