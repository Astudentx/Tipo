"""Fast tests for release wrappers; they never import the PyTorch model."""

from __future__ import annotations

import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from tipo import __version__
from tipo.cli import main
from tipo.release import MODEL_DIR_ENV, MODEL_FILENAMES, default_model_dir, resource_status


class ReleaseMetadataTests(unittest.TestCase):
    def test_version_matches_release(self):
        self.assertEqual(__version__, "1.0.0")

    def test_environment_model_dir_has_priority(self):
        with patch.dict(os.environ, {MODEL_DIR_ENV: "/tmp/tipo-models"}, clear=False):
            self.assertEqual(default_model_dir(), Path("/tmp/tipo-models"))

    def test_resource_status_reports_each_required_file(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            model_dir = Path(temporary_directory)
            (model_dir / MODEL_FILENAMES[0]).touch()
            self.assertEqual(
                resource_status(model_dir),
                {MODEL_FILENAMES[0]: True, MODEL_FILENAMES[1]: False},
            )


class CliTests(unittest.TestCase):
    def test_predict_forwards_legacy_arguments_without_importing_model(self):
        with patch("tipo.cli._forward_to_legacy", return_value=0) as forwarded:
            status = main(["predict", "-i", "sample.fna", "-o", "out.json"])

        self.assertEqual(status, 0)
        forwarded.assert_called_once()
        self.assertEqual(
            forwarded.call_args.args,
            ("pre", ["-i", "sample.fna", "-o", "out.json", "--model-dir", str(default_model_dir())]),
        )

    def test_doctor_reports_missing_model_without_loading_torch(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output = io.StringIO()
            with redirect_stdout(output):
                status = main(["doctor", "--model-dir", temporary_directory])

        self.assertEqual(status, 1)
        self.assertIn("Model directory:", output.getvalue())
        self.assertIn("Status: not ready", output.getvalue())


if __name__ == "__main__":
    unittest.main()
