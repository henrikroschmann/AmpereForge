import unittest

from gateway.telemetry import parse_gpu_csv


class TelemetryTest(unittest.TestCase):
    def test_parse_ampere(self):
        rows = parse_gpu_csv("0, GPU-abc, NVIDIA GeForce RTX 3090, 24576, 22200, 2376, 90, 62, 249.5")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["total_mib"], 24576)
        self.assertEqual(rows[0]["power_w"], 249.5)

    def test_unknown_not_zero(self):
        row = parse_gpu_csv("0, GPU-abc, RTX 3090, 24576, N/A, N/A, [Not Supported], NaN, -1")[0]
        self.assertIsNone(row["used_mib"])
        self.assertIsNone(row["utilization_pct"])
        self.assertIsNone(row["temperature_c"])
        self.assertIsNone(row["power_w"])

    def test_missing_and_malformed(self):
        for text in ("", "0, GPU-abc", "x, GPU-abc, RTX 3090, 24576, 1, 2, 3, 4, 5"):
            with self.assertRaises(ValueError):
                parse_gpu_csv(text)


if __name__ == "__main__":
    unittest.main()
