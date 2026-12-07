"""Check periodic allocator maintenance without requiring a local GPU."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

from molgen.config import load_config, validate_config
from molgen.training.runner import _maybe_empty_cuda_cache, _training_identity


class CudaCacheTests(unittest.TestCase):
    def test_config_and_checkpoint_identity(self):
        project = Path(__file__).resolve().parents[1]
        config = load_config(project / "configs/train_uniform.json")
        self.assertEqual(config["training"]["empty_cache_interval"], 100)
        old_config = deepcopy(config)
        del old_config["training"]["empty_cache_interval"]
        old_config = validate_config(old_config)
        self.assertEqual(old_config["training"]["empty_cache_interval"], 0)
        self.assertEqual(_training_identity(config), _training_identity(old_config))
        for invalid in (-1, 1.5, True):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                config["training"]["empty_cache_interval"] = invalid
                validate_config(config)

    def test_cuda_round_boundaries_and_logs(self):
        device = SimpleNamespace(type="cuda")
        cuda, progress = MagicMock(), Mock()
        cuda.memory_allocated.side_effect = [5 * 2**20] * 4
        cuda.memory_reserved.side_effect = [12 * 2**20, 6 * 2**20] * 2
        with patch.dict("sys.modules", torch=SimpleNamespace(cuda=cuda)):
            for current in (1, 99, 100, 101, 199, 200, 201):
                _maybe_empty_cuda_cache(device, current, 100, progress)
        self.assertEqual(cuda.empty_cache.call_count, 2)
        self.assertEqual(cuda.device.call_count, 2)
        self.assertEqual(progress.message.call_count, 2)
        for call, expected_round in zip(progress.message.call_args_list, (100, 200)):
            line = call.args[0]
            self.assertIn(f"round={expected_round} |", line)
            self.assertIn("allocated_MiB=5.00->5.00", line)
            self.assertIn("reserved_MiB=12.00->6.00", line)
            self.assertIn("seconds=", line)

    def test_cpu_and_disabled_cuda_skip_all_allocator_calls(self):
        cuda, progress = MagicMock(), Mock()
        with patch.dict("sys.modules", torch=SimpleNamespace(cuda=cuda)):
            _maybe_empty_cuda_cache(SimpleNamespace(type="cuda"), 100, 0, progress)
            _maybe_empty_cuda_cache(SimpleNamespace(type="cpu"), 100, 100, progress)
        self.assertEqual(cuda.mock_calls, [])
        progress.message.assert_not_called()
