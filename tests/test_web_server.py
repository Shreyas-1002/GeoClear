"""Unit and deployment regression test suite for GeoClear FastAPI web server and REST APIs."""

import os
import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient

from server import app, state


class TestGeoClearWebServer(unittest.TestCase):
    """Test suite verifying FastAPI endpoints, data ingestion, security guards, and workflows."""

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_01_index_html_served(self):
        """GET / must serve the single-page HTML interface containing GeoClear branding."""
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn("GeoClear", res.text)
        self.assertIn("Multimodal Satellite Cloud Removal", res.text)

    def test_02_status_and_healthz_endpoints(self):
        """GET /healthz and GET /api/status must return operational status & capabilities."""
        hz = self.client.get("/healthz")
        self.assertEqual(hz.status_code, 200)
        self.assertEqual(hz.json()["status"], "ok")
        self.assertTrue(hz.json()["demo_available"])

        res = self.client.get("/api/status")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["status"], "ready")
        self.assertIn("selected_model_id", data)
        self.assertIn("live_inference_enabled", data)
        self.assertIn("max_upload_mb", data)

    def test_03_models_endpoint_returns_two_operational_models(self):
        """GET /api/models must return only ECRformer-Light and DSen2-CR."""
        res = self.client.get("/api/models")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        model_ids = [m["model_id"] for m in data["models"]]
        self.assertEqual(set(model_ids), {"ecrformer", "dsen2_cr"})
        self.assertNotIn("diffcr", model_ids)
        self.assertNotIn("cloudgan", model_ids)

    def test_04_model_selection(self):
        """POST /api/models/select must switch the active model."""
        res = self.client.post("/api/models/select", data={"model_id": "dsen2_cr"})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(state.selected_model_id, "dsen2_cr")

        # Switch back to ecrformer
        res = self.client.post("/api/models/select", data={"model_id": "ecrformer"})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(state.selected_model_id, "ecrformer")

    def test_05_data_declaration(self):
        """POST /api/declare must evaluate input compatibility against operational models."""
        res = self.client.post(
            "/api/declare",
            data={
                "has_s1": True,
                "has_s2": True,
                "optical_bands": "13",
                "sar_vv": True,
                "sar_vh": True,
                "temporal_count": 1,
                "has_reference": True,
                "height": 256,
                "width": 256,
            },
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["compatible_count"], 2)
        compat_ids = [m["model_id"] for m in data["compatible"]]
        self.assertIn("ecrformer", compat_ids)
        self.assertIn("dsen2_cr", compat_ids)

    def test_06_inspect_local_patch(self):
        """POST /api/ingest/inspect_local must validate data/real_patch non-destructively."""
        res = self.client.post("/api/ingest/inspect_local", data={"folder_path": "data/real_patch"})
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertTrue(data["is_valid"])
        self.assertEqual(data["sar_file"], "s1_sar.tif")
        self.assertEqual(data["opt_file"], "s2_cloudy.tif")
        self.assertIsNotNone(data["manifest"])
        self.assertIn("Mumbai", data["manifest"]["dataset_name"])

    def test_07_load_local_patch(self):
        """POST /api/ingest/load_local must load arrays into server memory and generate previews."""
        res = self.client.post("/api/ingest/load_local", data={"folder_path": "data/real_patch"})
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["status"], "success")
        self.assertEqual(data["sar_shape"], [2, 256, 256])
        self.assertEqual(data["opt_shape"], [13, 256, 256])
        self.assertTrue(data["cloudy_preview"].startswith("data:image/png;base64,"))
        self.assertTrue(data["sar_preview"].startswith("data:image/png;base64,"))

    def test_08_reconstruction_and_evaluation(self):
        """POST /api/reconstruct must execute forward pass on CPU and return previews & metrics."""
        self.client.post("/api/ingest/load_local", data={"folder_path": "data/real_patch"})

        res = self.client.post("/api/reconstruct", data={"model_id": "ecrformer"})
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["status"], "success")
        self.assertEqual(data["model_id"], "ecrformer")
        self.assertTrue(data["finite_valid"])
        self.assertGreater(data["latency_ms"], 0)
        self.assertTrue(data["reconstructed_preview"].startswith("data:image/png;base64,"))

        if data["metrics"] is not None:
            self.assertIn("mae", data["metrics"])
            self.assertIn("rgb_psnr", data["metrics"])
            self.assertIn("rgb_ssim", data["metrics"])
            self.assertEqual(len(data["metrics"]["per_band_mae"]), 13)

    def test_09_multispectral_band_explorer(self):
        """GET /api/bands must return all 13 spectral band previews and metadata."""
        res = self.client.get("/api/bands")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(len(data["bands"]), 13)
        self.assertEqual(data["bands"][0]["band_code"], "B1")
        self.assertEqual(data["bands"][10]["band_code"], "B10")
        self.assertTrue(data["bands"][0]["image"].startswith("data:image/png;base64,"))

    def test_10_historical_benchmarks(self):
        """GET /api/benchmarks/munich and /api/benchmarks/mumbai must return verified results."""
        res_munich = self.client.get("/api/benchmarks/munich")
        self.assertEqual(res_munich.status_code, 200)
        data_m = res_munich.json()
        self.assertIn("Munich", data_m["city"])
        self.assertEqual(data_m["models"]["ecrformer"]["rgb_psnr"], 32.95)

        res_mumbai = self.client.get("/api/benchmarks/mumbai")
        self.assertEqual(res_mumbai.status_code, 200)
        data_mum = res_mumbai.json()
        self.assertIn("Mumbai", data_mum["city"])
        self.assertEqual(data_mum["models"]["ecrformer"]["rgb_psnr"], 29.62)

    def test_11_export_endpoints(self):
        """GET /api/export/* must return valid file downloads."""
        res_npz = self.client.get("/api/export/npz")
        self.assertEqual(res_npz.status_code, 200)
        self.assertGreater(len(res_npz.content), 100)

        res_png = self.client.get("/api/export/png")
        self.assertEqual(res_png.status_code, 200)
        self.assertGreater(len(res_png.content), 100)

    def test_12_security_path_traversal_blocked(self):
        """Arbitrary filesystem paths outside data/ must be blocked with HTTP 403."""
        for bad_path in ("../", "../../etc", "/etc", "models/ECRformer", "geoclear"):
            with self.subTest(bad_path=bad_path):
                res_insp = self.client.post("/api/ingest/inspect_local", data={"folder_path": bad_path})
                self.assertEqual(res_insp.status_code, 403)
                res_load = self.client.post("/api/ingest/load_local", data={"folder_path": bad_path})
                self.assertEqual(res_load.status_code, 403)

    def test_13_session_isolation(self):
        """Two distinct X-GeoClear-Session IDs must maintain isolated states."""
        h_a = {"X-GeoClear-Session": "test-session-alpha"}
        h_b = {"X-GeoClear-Session": "test-session-beta"}

        self.client.post("/api/models/select", data={"model_id": "dsen2_cr"}, headers=h_a)
        self.client.post("/api/models/select", data={"model_id": "ecrformer"}, headers=h_b)

        st_a = self.client.get("/api/status", headers=h_a).json()
        st_b = self.client.get("/api/status", headers=h_b).json()
        self.assertEqual(st_a["selected_model_id"], "dsen2_cr")
        self.assertEqual(st_b["selected_model_id"], "ecrformer")

    def test_14_precomputed_demo_mode_munich_and_mumbai(self):
        """Precomputed demonstration endpoints must serve genuine Munich & Mumbai 13-band data, metrics, and exports."""
        lst = self.client.get("/api/demo/list")
        self.assertEqual(lst.status_code, 200)
        cities = {d["city_id"] for d in lst.json()["demonstrations"]}
        self.assertEqual(cities, {"munich", "mumbai"})

        headers = {"X-GeoClear-Session": "test-demo-session"}
        for city, mid, expected_psnr in [
            ("munich", "ecrformer", 32.95),
            ("munich", "dsen2_cr", 31.99),
            ("mumbai", "ecrformer", 29.62),
            ("mumbai", "dsen2_cr", 29.08),
        ]:
            with self.subTest(city=city, model=mid):
                res = self.client.post("/api/demo/load", data={"city": city, "model_id": mid}, headers=headers)
                self.assertEqual(res.status_code, 200)
                data = res.json()
                self.assertTrue(data["is_precomputed_demo"])
                self.assertEqual(data["metrics"]["rgb_psnr"], expected_psnr)
                self.assertTrue(data["reconstructed_preview"].startswith("data:image/png;base64,"))
                self.assertTrue(data["cloudy_preview"].startswith("data:image/png;base64,"))
                self.assertTrue(data["sar_preview"].startswith("data:image/png;base64,"))
                self.assertTrue(data["ref_preview"].startswith("data:image/png;base64,"))

                bands = self.client.get("/api/bands", headers=headers)
                self.assertEqual(bands.status_code, 200)
                self.assertEqual(len(bands.json()["bands"]), 13)

                npz_dl = self.client.get("/api/export/npz", headers=headers)
                self.assertEqual(npz_dl.status_code, 200)
                self.assertGreater(len(npz_dl.content), 1000)

                rep_dl = self.client.get("/api/export/report", headers=headers)
                self.assertEqual(rep_dl.status_code, 200)
                self.assertIn("Precomputed Experimental Benchmark", rep_dl.text)

    def test_15_demo_only_mode_blocks_live_inference_honestly(self):
        """When GEOCLEAR_DEMO_ONLY is enabled, /api/reconstruct must return 503 instead of mocking results."""
        headers = {"X-GeoClear-Session": "test-demo-only"}
        self.client.post("/api/ingest/synthetic", headers=headers)
        with patch("server.GEOCLEAR_DEMO_ONLY", True):
            res = self.client.post("/api/reconstruct", data={"model_id": "ecrformer"}, headers=headers)
            self.assertEqual(res.status_code, 503)
            self.assertIn("Demonstration-Only", res.json()["detail"])

    def test_16_upload_size_limit_enforced(self):
        """Uploads exceeding GEOCLEAR_MAX_UPLOAD_BYTES must fail with HTTP 413."""
        headers = {"X-GeoClear-Session": "test-upload-limit"}
        with patch("server.GEOCLEAR_MAX_UPLOAD_BYTES", 1024):
            res = self.client.post(
                "/api/ingest/upload",
                headers=headers,
                files={
                    "sar_file": ("sar.npy", b"0" * 2048, "application/octet-stream"),
                    "opt_file": ("opt.npy", b"0" * 512, "application/octet-stream"),
                },
            )
            self.assertEqual(res.status_code, 413)


if __name__ == "__main__":
    unittest.main()
