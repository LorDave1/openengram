"""Automated tests for the Cejnek EEG research loader."""

import csv
import io
import json
from unittest.mock import patch
import tempfile
import unittest

from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path

import numpy as np
from scipy.io import savemat

from modules.eeg_dementia.src.cejnek_loader import (
    Recording,
    parse_sampling_rates,
    discover_recordings,
    inspect_recording,
    inspect_spectrum,
    generate_audit_csv,
    summarize_spectra,
    main,
)


class CejnekLoaderTests(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

        self.base = Path(self.temp.name)
        self.root = self.base / "dataset"

        for directory in (
            "AD/AD1",
            "AD/AD35",
            "MCI/MCI1",
            "CONTROL/normal1",
        ):
            (self.root / directory).mkdir(
                parents=True
            )

        self.readme = self.root / "readme.txt"

        self.readme.write_text(
            "256 AD1\n"
            "128 AD35\n"
            "256 MCI1\n"
            "128 normal1\n"
            "128 *fir.mat\n",
            encoding="utf-8"
        )

        rng = np.random.default_rng(42)

        self.signal = rng.normal(
            size=(19, 2048)
        )

        savemat(
            self.root / "AD/AD1/1.mat",
            {"export": self.signal.T}
        )

        savemat(
            self.root / "AD/AD1/2.mat",
            {"export": self.signal.T}
        )

        savemat(
            self.root / "AD/AD35/1.mat",
            {"export": self.signal}
        )

        savemat(
            self.root / "MCI/MCI1/1.mat",
            {"export": self.signal}
        )

        savemat(
            self.root / "CONTROL/normal1/1.mat",
            {"export": self.signal}
        )

        control = np.vstack([
            self.signal,
            np.zeros((3, 2048))
        ])

        savemat(
            self.root / "CONTROL/10057fir.mat",
            {"segmenty": control}
        )

    def make_recording(
        self,
        data,
        variable="export",
        rate=128
    ):
        path = self.base / "synthetic.mat"

        savemat(path, {variable: data})

        return Recording(
            path=path,
            relative_path="synthetic.mat",
            subject="A_TEST",
            group="A",
            documented_sfreq=rate,
            identity_status="folder_based",
        )

    # Metadata tests

    def test_sampling_rate_parser(self):
        rates = parse_sampling_rates(self.root)

        self.assertEqual(rates["AD1"], 256)
        self.assertEqual(rates["AD35"], 128)
        self.assertEqual(rates["*fir.mat"], 128)

    def test_missing_readme(self):
        self.readme.unlink()

        with self.assertRaises(FileNotFoundError):
            parse_sampling_rates(self.root)

    def test_conflicting_sampling_rates(self):
        with self.readme.open("a") as handle:
            handle.write("128 AD1\n")

        with self.assertRaises(ValueError):
            parse_sampling_rates(self.root)

    def test_empty_sampling_metadata(self):
        self.readme.write_text(
            "No sampling metadata",
            encoding="utf-8"
        )

        with self.assertRaises(ValueError):
            parse_sampling_rates(self.root)

    # Discovery and subject mapping tests

    def test_recording_discovery(self):
        recordings = discover_recordings(self.root)

        self.assertEqual(len(recordings), 6)

        self.assertEqual(
            len({r.relative_path for r in recordings}),
            6
        )

    def test_subject_grouping(self):
        recordings = discover_recordings(self.root)

        subject_ids = {
            r.subject for r in recordings
        }

        self.assertEqual(len(subject_ids), 5)

        ad1 = [
            r for r in recordings
            if r.subject == "A_AD1"
        ]

        self.assertEqual(len(ad1), 2)

    def test_provisional_control_identity(self):
        recordings = discover_recordings(self.root)

        control = next(
            r for r in recordings
            if r.subject == "C_10057"
        )

        self.assertEqual(control.group, "C")

        self.assertEqual(
            control.identity_status,
            "provisional"
        )

    def test_unexpected_file_layout(self):
        savemat(
            self.root / "AD/unexpected.mat",
            {"export": self.signal}
        )

        with self.assertRaises(ValueError):
            discover_recordings(self.root)

    def test_missing_group_directory(self):
        (self.root / "MCI").rename(
            self.root / "MCI_missing"
        )

        with self.assertRaises(FileNotFoundError):
            discover_recordings(self.root)

    def test_missing_subject_sampling_rate(self):
        self.readme.write_text(
            "256 AD1\n",
            encoding="utf-8"
        )

        with self.assertRaises(ValueError):
            discover_recordings(self.root)

    # Signal inspection tests

    def test_valid_signal(self):
        recording = self.make_recording(self.signal)

        result = inspect_recording(recording)

        self.assertEqual(
            result["audit_status"], "inspected"
        )

        self.assertEqual(
            result["provisional_channels"], 19
        )

        self.assertEqual(result["samples"], 2048)

    def test_transposed_signal(self):
        recording = self.make_recording(
            self.signal.T
        )

        result = inspect_recording(recording)

        self.assertEqual(
            result["audit_status"], "inspected"
        )

        self.assertEqual(
            result["provisional_channels"], 19
        )

        self.assertEqual(result["samples"], 2048)

    def test_nan_rejected(self):
        data = self.signal.copy()
        data[0, 0] = np.nan

        result = inspect_recording(
            self.make_recording(data)
        )

        self.assertEqual(result["audit_status"], "error")
        self.assertEqual(result["nan_count"], 1)

    def test_infinity_rejected(self):
        data = self.signal.copy()
        data[0, 0] = np.inf

        result = inspect_recording(
            self.make_recording(data)
        )

        self.assertEqual(result["audit_status"], "error")
        self.assertEqual(result["inf_count"], 1)

    def test_constant_rows_detected(self):
        data = np.vstack([
            self.signal,
            np.zeros((3, 2048))
        ])

        result = inspect_recording(
            self.make_recording(data, "segmenty")
        )

        self.assertEqual(
            result["audit_status"], "inspected"
        )

        self.assertEqual(
            result["constant_rows"], "20;21;22"
        )

    def test_all_constant_signal_rejected(self):
        result = inspect_recording(
            self.make_recording(
                np.zeros((19, 2048))
            )
        )

        self.assertEqual(result["audit_status"], "error")

    def test_square_matrix_rejected(self):
        result = inspect_recording(
            self.make_recording(np.eye(19))
        )

        self.assertEqual(result["audit_status"], "error")

    def test_unknown_matlab_variable(self):
        result = inspect_recording(
            self.make_recording(
                self.signal,
                variable="unknown"
            )
        )

        self.assertEqual(result["audit_status"], "error")

    def test_complex_signal_rejected(self):
        result = inspect_recording(
            self.make_recording(
                self.signal.astype(complex) + 1j
            )
        )

        self.assertEqual(result["audit_status"], "error")

    # Spectral inspection tests

    def test_spectral_inspection(self):
        result = inspect_spectrum(
            self.make_recording(self.signal)
        )

        self.assertEqual(result["status"], "inspected")

        self.assertTrue(
            np.isfinite(result["line_nearby_ratio"])
        )

        self.assertTrue(
            np.isnan(result["above64_ratio"])
        )

    def test_256_hz_high_frequency_power(self):
        result = inspect_spectrum(
            self.make_recording(
                self.signal,
                rate=256
            )
        )

        self.assertEqual(result["status"], "inspected")

        self.assertTrue(
            np.isfinite(result["above64_ratio"])
        )

        self.assertGreater(
            result["above64_ratio"], 0
        )

    def test_50_hz_interference_detection(self):
        rng = np.random.default_rng(42)

        t = np.arange(2048) / 128

        noise = rng.normal(
            scale=0.1,
            size=(19, 2048)
        )

        baseline = inspect_spectrum(
            self.make_recording(noise)
        )

        signal = noise + np.sin(
            2 * np.pi * 50 * t
        )

        interference = inspect_spectrum(
            self.make_recording(signal)
        )

        self.assertEqual(baseline["status"], "inspected")

        self.assertEqual(
            interference["status"], "inspected"
        )

        self.assertGreater(
            interference["line_nearby_ratio"],
            baseline["line_nearby_ratio"] * 10
        )

    def test_short_spectrum_rejected(self):
        result = inspect_spectrum(
            self.make_recording(
                self.signal[:, :100]
            )
        )

        self.assertEqual(result["status"], "error")

    def test_spectral_summary(self):
        result = summarize_spectra(self.root)

        self.assertEqual(result["total_recordings"], 6)
        self.assertEqual(result["inspected"], 6)
        self.assertEqual(result["error_count"], 0)

        self.assertFalse(
            result["device_identity_verified"]
        )

        self.assertFalse(
            result["evaluation_authorized"]
        )

    # CSV generation tests

    def test_csv_generation(self):
        output = self.base / "audit.csv"

        result = generate_audit_csv(
            self.root,
            output
        )

        self.assertTrue(output.is_file())
        self.assertEqual(result["total_recordings"], 6)
        self.assertEqual(result["errors"], 0)
        self.assertEqual(result["potential_subjects"], 5)

        with output.open(
            encoding="utf-8",
            newline=""
        ) as handle:
            rows = list(csv.DictReader(handle))

        self.assertEqual(len(rows), 6)

    def test_csv_reproducibility(self):
        first = self.base / "first.csv"
        second = self.base / "second.csv"

        generate_audit_csv(self.root, first)
        generate_audit_csv(self.root, second)

        self.assertEqual(
            first.read_bytes(),
            second.read_bytes()
        )

    def test_csv_overwrite_protection(self):
        output = self.base / "audit.csv"

        output.write_text(
            "preserve this",
            encoding="utf-8"
        )

        with self.assertRaises(FileExistsError):
            generate_audit_csv(self.root, output)

        self.assertEqual(
            output.read_text(encoding="utf-8"),
            "preserve this"
        )

    def test_csv_inside_dataset_rejected(self):
        output = self.root / "audit.csv"

        with self.assertRaises(ValueError):
            generate_audit_csv(self.root, output)

        self.assertFalse(output.exists())

    def test_invalid_output_extension(self):
        with self.assertRaises(ValueError):
            generate_audit_csv(
                self.root,
                self.base / "audit.txt"
            )

    # CLI tests

    def test_cli_audit(self):
        output = self.base / "cli.csv"
        stdout = io.StringIO()

        with redirect_stdout(stdout):
            exit_code = main([
                "audit",
                "--data", str(self.root),
                "--output", str(output),
            ])

        self.assertEqual(exit_code, 0)

        result = json.loads(stdout.getvalue())

        self.assertEqual(result["inspected"], 6)
        self.assertEqual(result["evaluation_ready"], 0)

    def test_cli_spectra(self):
        stdout = io.StringIO()

        with redirect_stdout(stdout):
            exit_code = main([
                "spectra",
                "--data", str(self.root),
            ])

        self.assertEqual(exit_code, 0)

        result = json.loads(stdout.getvalue())

        self.assertEqual(result["inspected"], 6)

        self.assertFalse(
            result["evaluation_authorized"]
        )

    def test_cli_missing_dataset(self):
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as error:
                main([
                    "spectra",
                    "--data",
                    str(self.base / "missing"),
                ])

        self.assertEqual(error.exception.code, 1)

    # Scientific safety tests

    def test_unverified_signal_safety(self):
        result = inspect_recording(
            self.make_recording(self.signal)
        )

        self.assertFalse(result["evaluation_ready"])
        self.assertFalse(result["channel_order_verified"])
        self.assertFalse(result["stored_sfreq_verified"])

        self.assertEqual(
            result["amplitude_units"], "unknown"
        )

        self.assertEqual(result["reference"], "unknown")
        self.assertEqual(result["device"], "unverified")

    def test_unverified_spectrum_safety(self):
        result = inspect_spectrum(
            self.make_recording(self.signal)
        )

        self.assertFalse(result["evaluation_ready"])
        self.assertFalse(result["device_verified"])
        self.assertFalse(result["stored_sfreq_verified"])

    def test_corrupted_matlab_file(self):
        recording = self.make_recording(self.signal)

        recording.path.write_bytes(b"invalid MATLAB file")

        result = inspect_recording(recording)

        self.assertEqual(result["audit_status"], "error")
        self.assertFalse(result["evaluation_ready"])

    def test_multiple_matlab_variables_rejected(self):
        recording = self.make_recording(self.signal)

        savemat(recording.path, {
            "export": self.signal,
            "segmenty": self.signal,
        })

        self.assertEqual(
            inspect_recording(recording)["audit_status"],
            "error"
        )

        self.assertEqual(
            inspect_spectrum(recording)["status"],
            "error"
        )

    def test_empty_matrix_rejected(self):
        recording = self.make_recording(
            np.empty((19, 0))
        )

        result = inspect_recording(recording)

        self.assertEqual(result["audit_status"], "error")

    def test_spectrum_nonfinite_signal_rejected(self):
        data = self.signal.copy()
        data[0, 0] = np.nan

        result = inspect_spectrum(
            self.make_recording(data)
        )

        self.assertEqual(result["status"], "error")
        self.assertFalse(result["evaluation_ready"])

    def test_unsupported_spectral_rate(self):
        recording = self.make_recording(
            self.signal,
            rate=100
        )

        result = inspect_spectrum(recording)

        self.assertEqual(result["status"], "error")

    def test_csv_inside_repository_rejected(self):
        repository = Path(__file__).resolve().parents[3]

        output = repository / "unsafe_test_audit.csv"

        with self.assertRaisesRegex(
            ValueError,
            "outside the repository"
        ):
            generate_audit_csv(self.root, output)

    def test_cli_audit_reports_corrupted_recording(self):
        corrupted = self.root / "AD/AD1/1.mat"
        corrupted.write_bytes(b"invalid MATLAB file")

        output = self.base / "failed_audit.csv"
        stdout = io.StringIO()

        with redirect_stdout(stdout):
            exit_code = main([
                "audit",
                "--data", str(self.root),
                "--output", str(output),
            ])

        result = json.loads(stdout.getvalue())

        self.assertEqual(exit_code, 1)
        self.assertEqual(result["errors"], 1)
        self.assertEqual(result["inspected"], 5)
        self.assertEqual(result["evaluation_ready"], 0)

    def test_cli_spectra_reports_corrupted_recording(self):
        corrupted = self.root / "AD/AD1/1.mat"
        corrupted.write_bytes(b"invalid MATLAB file")

        stdout = io.StringIO()

        with redirect_stdout(stdout):
            exit_code = main([
                "spectra",
                "--data", str(self.root),
            ])

        result = json.loads(stdout.getvalue())

        self.assertEqual(exit_code, 1)
        self.assertEqual(result["error_count"], 1)
        self.assertEqual(result["inspected"], 5)
        self.assertFalse(result["evaluation_authorized"])

    def test_unsupported_sampling_rate_rejected(self):
        with self.readme.open("a") as handle:
            handle.write("512 AD1\n")

        with self.assertRaisesRegex(
            ValueError,
            "Unsupported sampling rate"
        ):
            parse_sampling_rates(self.root)

    def test_invalid_sampling_rate_rejected(self):
        with self.readme.open("a") as handle:
            handle.write("unknown AD1\n")

        with self.assertRaisesRegex(
            ValueError,
            "Invalid sampling rate"
        ):
            parse_sampling_rates(self.root)

    def test_duplicate_consistent_rate_allowed(self):
        with self.readme.open("a") as handle:
            handle.write("256 AD1\n")

        rates = parse_sampling_rates(self.root)

        self.assertEqual(rates["AD1"], 256)

    def test_unrelated_readme_text_ignored(self):
        with self.readme.open("a") as handle:
            handle.write("128 unrelated_text\n")
            handle.write("Dataset documentation\n")

        rates = parse_sampling_rates(self.root)

        self.assertEqual(len(rates), 5)
        self.assertNotIn("unrelated_text", rates)

    def test_linked_recording_rejected(self):
        target = next((self.root / "AD").rglob("*.mat"))
        link = target.parent / "linked.mat"

        try:
            link.symlink_to(target)
        except (OSError, NotImplementedError):
            self.skipTest("Symbolic links unavailable")

        with self.assertRaisesRegex(ValueError, "Symbolic link"):
            discover_recordings(self.root)

    def test_linked_directory_rejected(self):
        target = self.root / "AD" / "AD1"
        link = self.root / "AD" / "linked_subject"

        try:
            link.symlink_to(target, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("Symbolic links unavailable")

        with self.assertRaisesRegex(ValueError, "Symbolic link"):
            discover_recordings(self.root)

    def test_linked_dataset_root_rejected(self):
        link = self.root.parent / "linked_dataset"

        try:
            link.symlink_to(self.root, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("Symbolic links unavailable")

        try:
            with self.assertRaisesRegex(ValueError, "Linked dataset"):
                discover_recordings(link)
        finally:
            link.unlink()

    def test_linked_readme_rejected(self):
        original = self.root / "original_readme.txt"
        self.readme.rename(original)

        try:
            self.readme.symlink_to(original)
        except (OSError, NotImplementedError):
            original.rename(self.readme)
            self.skipTest("Symbolic links unavailable")

        with self.assertRaisesRegex(ValueError, "Symbolic link"):
            discover_recordings(self.root)

    def test_junction_rejected(self):
        target = (self.root / "AD").resolve()
        path_type = type(target)
        original = path_type.is_junction

        def simulated_junction(path):
            if path == target:
                return True
            return original(path)

        with patch.object(
            path_type,
            "is_junction",
            simulated_junction
        ):
            with self.assertRaisesRegex(
                ValueError,
                "junction"
            ):
                discover_recordings(self.root)

    def test_subject_id_collision_rejected(self):
        folder = self.root / "CONTROL" / "10057"
        folder.mkdir()

        savemat(
            folder / "recording.mat",
            {"export": np.ones((19, 2048))}
        )

        with patch(
            "modules.eeg_dementia.src.cejnek_loader.parse_sampling_rates",
            return_value={
                "AD1": 256,
                "AD35": 128,
                "MCI1": 256,
                "normal1": 128,
                "10057": 128,
                "*fir.mat": 128,
            }
        ):
            with self.assertRaisesRegex(
                ValueError,
                "Subject ID collision"
            ):
                discover_recordings(self.root)

    def test_shared_validation_unsupported_rate(self):
        recording = self.make_recording(
            np.ones((19, 2048)),
            rate=100
        )

        audit = inspect_recording(recording)
        spectrum = inspect_spectrum(recording)

        self.assertEqual(audit["audit_status"], "error")
        self.assertEqual(spectrum["status"], "error")
        self.assertIn("Unsupported documented sampling rate", audit["error"])
        self.assertEqual(audit["error"], spectrum["error"])

    def test_shared_validation_nonfinite_signal(self):
        data = np.ones((19, 2048))
        data[0, 0] = np.nan
        data[1, 0] = np.inf

        recording = self.make_recording(data)

        audit = inspect_recording(recording)
        spectrum = inspect_spectrum(recording)

        self.assertEqual(audit["audit_status"], "error")
        self.assertEqual(spectrum["status"], "error")
        self.assertEqual(audit["nan_count"], 1)
        self.assertEqual(audit["inf_count"], 1)
        self.assertEqual(audit["error"], spectrum["error"])

    def test_shared_validation_orientation(self):
        rng = np.random.default_rng(42)
        data = rng.normal(size=(2048, 19))

        recording = self.make_recording(data)

        audit = inspect_recording(recording)
        spectrum = inspect_spectrum(recording)

        self.assertEqual(audit["audit_status"], "inspected")
        self.assertEqual(spectrum["status"], "inspected")
        self.assertEqual(audit["provisional_channels"], 19)
        self.assertEqual(spectrum["provisional_channels"], 19)
        self.assertEqual(audit["samples"], 2048)
        self.assertFalse(audit["evaluation_ready"])
        self.assertFalse(spectrum["evaluation_ready"])

    def test_audit_numerical_overflow_rejected(self):
        data = np.full((19, 2048), 1e308)
        data[:, ::2] = -1e308

        recording = self.make_recording(data)
        result = inspect_recording(recording)

        self.assertEqual(result["audit_status"], "error")
        self.assertTrue(result["error"])
        self.assertFalse(result["evaluation_ready"])

    def test_spectrum_numerical_overflow_rejected(self):
        data = np.full((19, 2048), 1e308)
        data[:, ::2] = -1e308

        recording = self.make_recording(data)
        result = inspect_spectrum(recording)

        self.assertEqual(result["status"], "error")
        self.assertTrue(result["error"])
        self.assertFalse(result["evaluation_ready"])

    def test_audit_extreme_variance_rejected(self):
        rng = np.random.default_rng(42)
        data = rng.normal(size=(19, 2048)) * 1e200

        recording = self.make_recording(data)
        result = inspect_recording(recording)

        self.assertEqual(result["audit_status"], "error")
        self.assertTrue(result["error"])
        self.assertFalse(result["evaluation_ready"])

    def test_spectrum_extreme_power_rejected(self):
        rng = np.random.default_rng(42)
        data = rng.normal(size=(19, 2048)) * 1e200

        recording = self.make_recording(data)
        result = inspect_spectrum(recording)

        self.assertEqual(result["status"], "error")
        self.assertTrue(result["error"])
        self.assertFalse(result["evaluation_ready"])

    def test_subject_level_equal_weighting(self):
        recordings = [
            Recording(
                path=Path(f"synthetic_{i}.mat"),
                relative_path=f"synthetic_{i}.mat",
                subject="A_AD1" if i < 5 else "A_AD2",
                group="A",
                documented_sfreq=128,
                identity_status="folder_based",
            )
            for i in range(6)
        ]

        def fake_spectrum(recording):
            value = 10.0 if recording.subject == "A_AD1" else 30.0

            return {
                "file": recording.relative_path,
                "subject": recording.subject,
                "group": recording.group,
                "documented_sfreq": 128,
                "variable": "export",
                "provisional_channels": 19,
                "line_relative_power": value / 100,
                "line_nearby_ratio": value,
                "high_frequency_ratio": value / 100,
                "above64_ratio": np.nan,
                "status": "inspected",
                "error": "",
            }

        module = summarize_spectra.__module__

        with patch(
            f"{module}.discover_recordings",
            return_value=recordings
        ), patch(
            f"{module}.inspect_spectrum",
            side_effect=fake_spectrum
        ):
            result = summarize_spectra(self.root)

        summary = result["format_groups"][0]

        self.assertEqual(summary["recordings"], 6)
        self.assertEqual(summary["potential_subjects"], 2)

        self.assertAlmostEqual(
            summary["recording_level"]["line_nearby_ratio"]["median"],
            10.0
        )

        self.assertAlmostEqual(
            summary["subject_level"]["line_nearby_ratio"]["median"],
            20.0
        )

        self.assertEqual(
            summary["subject_level_counts"]["line_nearby_ratio"],
            2
        )

    def test_subject_level_missing_frequency_metric(self):
        result = summarize_spectra(self.root)

        groups = [
            group for group in result["format_groups"]
            if group["documented_sfreq"] == 128
        ]

        self.assertTrue(groups)

        for group in groups:
            self.assertIsNone(
                group["subject_level"]["above64_ratio"]
            )

            self.assertEqual(
                group["subject_level_counts"]["above64_ratio"],
                0
            )

    def test_subject_level_provisional_identity_tracking(self):
        result = summarize_spectra(self.root)

        self.assertGreater(result["provisional_subjects"], 0)

        self.assertFalse(
            result["aggregation_method"]["identity_verified"]
        )

        self.assertFalse(
            result["aggregation_method"]["format_groups_are_independent"]
        )

        self.assertFalse(result["device_identity_verified"])
        self.assertFalse(result["evaluation_authorized"])

    def test_subject_level_cross_format_tracking(self):
        recordings = [
            Recording(
                path=Path(f"synthetic_{i}.mat"),
                relative_path=f"synthetic_{i}.mat",
                subject="A_AD1",
                group="A",
                documented_sfreq=128,
                identity_status="folder_based",
            )
            for i in range(2)
        ]

        def fake_spectrum(recording):
            channels = (
                19 if recording.relative_path == "synthetic_0.mat"
                else 18
            )

            return {
                "file": recording.relative_path,
                "subject": recording.subject,
                "group": recording.group,
                "documented_sfreq": 128,
                "variable": "export",
                "provisional_channels": channels,
                "line_relative_power": 0.01,
                "line_nearby_ratio": 1.0,
                "high_frequency_ratio": 0.1,
                "above64_ratio": np.nan,
                "status": "inspected",
                "error": "",
            }

        module = summarize_spectra.__module__

        with patch(
            f"{module}.discover_recordings",
            return_value=recordings
        ), patch(
            f"{module}.inspect_spectrum",
            side_effect=fake_spectrum
        ):
            result = summarize_spectra(self.root)

        self.assertEqual(result["total_recordings"], 2)
        self.assertEqual(result["potential_subjects"], 1)
        self.assertEqual(result["inspected_potential_subjects"], 1)
        self.assertEqual(len(result["format_groups"]), 2)

        self.assertEqual(
            result["subjects_in_multiple_formats"],
            ["A_AD1"]
        )

        for group in result["format_groups"]:
            self.assertEqual(group["potential_subjects"], 1)

            self.assertEqual(
                group["subjects_in_multiple_formats"],
                ["A_AD1"]
            )

        self.assertFalse(
            result["aggregation_method"]["format_groups_are_independent"]
        )

    def test_audit_linked_root_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            linked_root = base / "linked_dataset"
            output = base / "audit.csv"

            try:
                linked_root.symlink_to(
                    self.root.resolve(),
                    target_is_directory=True
                )
            except (OSError, NotImplementedError):
                self.skipTest("Symbolic links unavailable")

            with self.assertRaisesRegex(
                ValueError,
                "Linked dataset directory"
            ):
                generate_audit_csv(linked_root, output)

            self.assertFalse(output.exists())

    def test_audit_junction_root_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            linked_root = base / "junction_dataset"
            linked_root.mkdir()

            output = base / "audit.csv"

            path_type = type(linked_root)
            original_resolve = path_type.resolve
            original_is_junction = path_type.is_junction

            def fake_resolve(path, *args, **kwargs):
                if path == linked_root:
                    return self.root.resolve()

                return original_resolve(
                    path, *args, **kwargs
                )

            def fake_is_junction(path):
                if path == linked_root:
                    return True

                return original_is_junction(path)

            with patch.object(
                path_type,
                "resolve",
                fake_resolve
            ), patch.object(
                path_type,
                "is_junction",
                fake_is_junction
            ):
                with self.assertRaisesRegex(
                    ValueError,
                    "Linked dataset directory"
                ):
                    generate_audit_csv(linked_root, output)

            self.assertFalse(output.exists())

if __name__ == "__main__":
    unittest.main()
