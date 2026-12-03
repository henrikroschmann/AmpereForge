import tempfile
import unittest
from pathlib import Path

from gpu_calibration import parse_sample, Recorder
from gpu_acceptance import local_endpoint, stages, idle


class CalibrationTest(unittest.TestCase):
    def test_single_card_and_unknown_telemetry(self):
        row = parse_sample("GPU-test, NVIDIA GeForce RTX 3090, 24576, 22200, 2376, 90, N/A, 62")
        self.assertEqual(row["used_mib"], 22200)
        self.assertIsNone(row["power_w"])

    def test_wrong_hardware_and_invalid_memory(self):
        line = "GPU-test, NVIDIA GeForce RTX 3090, 24576, 22200, 2376, 90, 250, 62"
        for value in ("", line + "\n" + line, line.replace("3090", "4060"),
                      line.replace("3090", "3090 Ti"), line.replace("22200", "NaN")):
            with self.assertRaises(ValueError):
                parse_sample(value)

    def test_recorder_writes_samples(self):
        import time
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gpu.jsonl"
            sample = parse_sample("GPU-test, RTX 3090, 24576, 22200, 2376, 90, 250, 62")
            r = Recorder(path, interval=0.2, sampler=lambda: sample)
            r.mark("test")
            r.start()
            for _ in range(100):
                if path.exists() and path.stat().st_size:
                    break
                time.sleep(0.01)
            result = r.stop()
            self.assertTrue(result["complete"])
            self.assertEqual(result["phases"]["test"]["sampled_peak_gpu_used_mib"], 22200)
            self.assertFalse(result["automatic_pool_recommendation"])

    def test_runner_plan(self):
        smoke = stages(Path("/tmp/example"), False, False)
        self.assertEqual([x[0] for x in smoke], ["vision", "agent-smoke"])
        full = stages(Path("/tmp/example"), True, True)
        self.assertIn("queue-175000", [x[0] for x in full])
        self.assertIn("175000", next(x[1] for x in full if x[0] == "agent-long"))

    def test_loopback_and_idle(self):
        self.assertTrue(local_endpoint("http://127.0.0.1:18020"))
        self.assertFalse(local_endpoint("http://example.com"))
        self.assertFalse(local_endpoint("http://127.0.0.1:18020/other"))
        self.assertFalse(idle({}))
        self.assertTrue(idle({"vllm:num_requests_running": 0, "vllm:num_requests_waiting": 0}))


if __name__ == "__main__":
    unittest.main()
