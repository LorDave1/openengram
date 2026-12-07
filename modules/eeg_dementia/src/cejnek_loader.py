"""Cejnek EEG dataset discovery and metadata auditing.

Dataset DOI: 10.6084/m9.figshare.5450293

Research use only. Channel order, signal units, reference
montage and recording device identities remain unverified.
"""

from dataclasses import dataclass
from pathlib import Path
import csv
import argparse
import json
from collections import defaultdict
from scipy.signal import welch
import re
import numpy as np
from scipy.io import loadmat


DATASET_DOI = "10.6084/m9.figshare.5450293"

GROUP_MAP = {
    "AD": "A",
    "MCI": "M",
    "CONTROL": "C",
}

VALID_SAMPLING_RATES = {128, 256}

CONTROL_FILE_PATTERN = re.compile(r"\d+fir\.mat")


@dataclass(frozen=True)
class Recording:
    """Metadata for one MATLAB recording."""

    path: Path
    relative_path: str
    subject: str
    group: str
    documented_sfreq: int
    identity_status: str


def parse_sampling_rates(root: Path) -> dict[str, int]:
    """Read documented sampling rates from the dataset README."""

    readme = root / "readme.txt"

    if not readme.is_file():
        raise FileNotFoundError(
            f"Dataset README not found: {readme}"
        )

    rates = {}

    for line in readme.read_text(
        encoding="utf-8-sig"
    ).splitlines():

        parts = line.split()

        if len(parts) < 2:
            continue

        subject = parts[-1]

        if not re.fullmatch(
            r"(?:AD\d+|MCI\d+|normal\d+|\*fir\.mat)",
            subject
        ):
            continue

        try:
            rate = int(parts[-2])
        except ValueError as exc:
            raise ValueError(
                f"Invalid sampling rate for {subject}"
            ) from exc

        if rate not in VALID_SAMPLING_RATES:
            raise ValueError(
                f"Unsupported sampling rate for {subject}: {rate}"
            )

        if subject in rates and rates[subject] != rate:
            raise ValueError(
                f"Conflicting sampling rates for {subject}"
            )

        rates[subject] = rate

    if not rates:
        raise ValueError(
            "No documented sampling rates found"
        )

    return rates


def discover_recordings(root: Path) -> list[Recording]:
    """Discover recordings and assign provisional subject IDs safely."""

    root = Path(root).absolute()

    def validate_path(path: Path) -> None:
        """Reject linked paths and paths outside the dataset."""

        if path.is_symlink() or path.is_junction():
            raise ValueError(
                f"Symbolic link or junction not allowed: {path}"
            )

        if not path.resolve().is_relative_to(root):
            raise ValueError(
                f"Path outside dataset directory: {path}"
            )

    if root.is_symlink() or root.is_junction():
        raise ValueError(
            f"Linked dataset directory not allowed: {root}"
        )

    root = root.resolve()

    if not root.is_dir():
        raise FileNotFoundError(
            f"Dataset directory not found: {root}"
        )

    validate_path(root / "readme.txt")

    rates = parse_sampling_rates(root)

    recordings = []
    subject_sources = {}

    for directory, group in GROUP_MAP.items():

        group_path = root / directory

        validate_path(group_path)

        if not group_path.is_dir():
            raise FileNotFoundError(
                f"Missing group directory: {group_path}"
            )

        pending = [group_path]
        candidates = []

        while pending:
            current = pending.pop()

            validate_path(current)

            for path in sorted(current.iterdir()):

                validate_path(path)

                if path.is_dir():
                    pending.append(path)

                elif path.suffix.lower() == ".mat":

                    if not path.is_file():
                        raise ValueError(
                            f"Invalid recording file: {path}"
                        )

                    candidates.append(path)

        for path in sorted(candidates):

            relative = path.relative_to(group_path)

            if len(relative.parts) == 2:

                subject = relative.parts[0]
                rate_key = subject
                identity_status = "folder_based"
                source = path.parent

            elif (
                len(relative.parts) == 1
                and directory == "CONTROL"
                and CONTROL_FILE_PATTERN.fullmatch(path.name)
            ):

                subject = path.stem.removesuffix("fir")
                rate_key = "*fir.mat"
                identity_status = "provisional"
                source = path

            else:
                raise ValueError(
                    f"Unexpected recording layout: {relative}"
                )

            rate = rates.get(rate_key)

            if rate not in VALID_SAMPLING_RATES:
                raise ValueError(
                    f"Missing or invalid sampling rate: {rate_key}"
                )

            subject_id = f"{group}_{subject}"

            previous_source = subject_sources.get(subject_id)

            if (
                previous_source is not None
                and previous_source != source
            ):
                raise ValueError(
                    f"Subject ID collision: {subject_id}"
                )

            subject_sources[subject_id] = source

            recordings.append(
                Recording(
                    path=path,
                    relative_path=path.relative_to(root).as_posix(),
                    subject=subject_id,
                    group=group,
                    documented_sfreq=rate,
                    identity_status=identity_status,
                )
            )

    if not recordings:
        raise ValueError("No MATLAB recordings found")

    return recordings

def _load_validated_signal(
    recording: Recording,
    result: dict
) -> np.ndarray:
    """Load and validate a MATLAB signal without assuming electrode identities."""

    mat = loadmat(recording.path)

    keys = [
        key for key in ("export", "segmenty")
        if key in mat
    ]

    if len(keys) != 1:
        raise ValueError(
            "Expected exactly one supported MATLAB variable"
        )

    key = keys[0]
    raw = np.asarray(mat[key])

    result["variable"] = key

    if "original_shape" in result:
        result["original_shape"] = str(raw.shape)

    if "dtype" in result:
        result["dtype"] = str(raw.dtype)

    if raw.ndim != 2 or raw.size == 0:
        raise ValueError("Invalid signal matrix")

    if raw.dtype.kind not in {"i", "u", "f"}:
        raise ValueError("Unsupported signal data type")

    if raw.shape[0] == raw.shape[1]:
        raise ValueError("Ambiguous matrix orientation")

    data = raw.astype(np.float64)

    # Provisional orientation only.
    if data.shape[0] > data.shape[1]:
        data = data.T

    channels, samples = data.shape

    if samples < 2:
        raise ValueError("Insufficient signal samples")

    result["provisional_channels"] = channels

    if "samples" in result:
        result["samples"] = samples

    if "nan_count" in result:
        result["nan_count"] = int(np.isnan(data).sum())

    if "inf_count" in result:
        result["inf_count"] = int(np.isinf(data).sum())

    if not np.isfinite(data).all():
        raise ValueError("Nonfinite signal values")

    if recording.documented_sfreq not in VALID_SAMPLING_RATES:
        raise ValueError("Unsupported documented sampling rate")

    return data

@np.errstate(over="raise", divide="raise", invalid="raise")
def inspect_recording(recording: Recording) -> dict:
    """Inspect a recording without assuming electrode identities.

    Numerical properties are descriptive only. They do not
    establish signal units, preprocessing or device identity.
    """

    result = {
        "file": recording.relative_path,
        "subject": recording.subject,
        "group": recording.group,
        "identity_status": recording.identity_status,
        "documented_sfreq": recording.documented_sfreq,
        "stored_sfreq_verified": False,
        "variable": "",
        "original_shape": "",
        "dtype": "",
        "provisional_channels": "",
        "samples": "",
        "estimated_duration_seconds": "",
        "amplitude_min": "",
        "amplitude_max": "",
        "amplitude_units": "unknown",
        "nan_count": "",
        "inf_count": "",
        "constant_rows": "",
        "integer_valued": "",
        "median_channel_std": "",
        "median_relative_mean": "",
        "median_linear_trend": "",
        "possible_zscored": "",
        "possible_detrended": "",
        "channel_order_verified": False,
        "reference": "unknown",
        "device": "unverified",
        "evaluation_ready": False,
        "audit_status": "pending",
        "error": "",
    }

    try:
        data = _load_validated_signal(recording, result)

        channels, samples = data.shape

        result["estimated_duration_seconds"] = round(
            samples / recording.documented_sfreq, 6
        )

        result["amplitude_min"] = float(data.min())
        result["amplitude_max"] = float(data.max())

        constant = np.flatnonzero(
            np.ptp(data, axis=1) == 0
        )

        result["constant_rows"] = ";".join(
            str(i + 1) for i in constant
        )

        result["integer_valued"] = bool(
            np.all(data == np.round(data))
        )

        stds = data.std(axis=1)

        result["median_channel_std"] = float(
            np.median(stds)
        )

        active = data[stds > 0]

        if active.size == 0:
            raise ValueError("All signal rows are constant")

        means = active.mean(axis=1)
        active_stds = active.std(axis=1)

        relative_mean = np.abs(means) / active_stds

        t = np.linspace(-1, 1, samples)

        centered = active - means[:, None]

        trend = np.abs(
            (centered @ t) /
            (
                np.linalg.norm(centered, axis=1)
                * np.linalg.norm(t)
            )
        )

        result["median_relative_mean"] = float(
            np.median(relative_mean)
        )

        result["median_linear_trend"] = float(
            np.median(trend)
        )

        # Exploratory indicators, not preprocessing proof.
        result["possible_zscored"] = bool(
            np.all(np.abs(means) < 0.01)
            and np.all(np.abs(active_stds - 1) < 0.05)
            and len(constant) == 0
        )

        result["possible_detrended"] = bool(
            np.all(relative_mean < 0.001)
            and np.all(trend < 0.001)
        )

        numerical_fields = (
            "estimated_duration_seconds",
            "amplitude_min",
            "amplitude_max",
            "median_channel_std",
            "median_relative_mean",
            "median_linear_trend",
        )

        for field in numerical_fields:
            if not np.isfinite(result[field]):
                raise ValueError(
                    f"Nonfinite numerical result: {field}"
                )


        result["audit_status"] = "inspected"

    except Exception as exc:
        result["audit_status"] = "error"
        result["error"] = str(exc)

    return result
def generate_audit_csv(
    root: Path,
    output: Path,
) -> dict:
    """Generate a reproducible per-recording audit CSV.

    Existing output files are not overwritten.
    Audit results do not authorize model evaluation.
    """

    root = Path(root)
    resolved_root = root.resolve()
    output = Path(output).resolve()

    if output.suffix.lower() != ".csv":
        raise ValueError("Output must be a CSV file")

    if output.is_relative_to(resolved_root):
        raise ValueError(
            "Audit output must be outside the dataset directory"
        )

    repository = Path(__file__).resolve().parents[3]

    if output.is_relative_to(repository):
        raise ValueError(
            "Audit output must be outside the repository"
        )

    if output.exists():
        raise FileExistsError(
            f"Output already exists: {output}"
        )

    recordings = discover_recordings(root)

    results = [
        inspect_recording(recording)
        for recording in recordings
    ]

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with output.open(
        "x",
        newline="",
        encoding="utf-8"
    ) as handle:

        writer = csv.DictWriter(
            handle,
            fieldnames=list(results[0])
        )

        writer.writeheader()
        writer.writerows(results)

    return {
        "output": str(output),
        "total_recordings": len(results),
        "inspected": sum(
            r["audit_status"] == "inspected"
            for r in results
        ),
        "errors": sum(
            r["audit_status"] == "error"
            for r in results
        ),
        "potential_subjects": len({
            r["subject"] for r in results
        }),
        "evaluation_ready": sum(
            r["evaluation_ready"]
            for r in results
        ),
    }
def band_power(freq, psd, low, high):
    """Integrate spectral power within a frequency band."""

    mask = (freq >= low) & (freq < high)

    if mask.sum() < 2:
        return np.full(psd.shape[0], np.nan)

    return np.trapezoid(
        psd[:, mask],
        freq[mask],
        axis=1
    )


def median_ratio(numerator, denominator):
    """Calculate the median valid channel-level power ratio."""

    valid = (
        np.isfinite(numerator)
        & np.isfinite(denominator)
        & (denominator > 0)
    )

    if not valid.any():
        return np.nan

    return float(np.median(
        numerator[valid] / denominator[valid]
    ))

@np.errstate(over="raise", divide="raise", invalid="raise")
def inspect_spectrum(recording: Recording) -> dict:
    """Inspect spectral characteristics for confounding research.

    Frequencies are conditional on documented sampling rates.
    No electrode mapping or device identity is established.
    """

    result = {
        "file": recording.relative_path,
        "subject": recording.subject,
        "group": recording.group,
        "documented_sfreq": recording.documented_sfreq,
        "variable": "",
        "provisional_channels": "",
        "active_rows": "",
        "line_relative_power": np.nan,
        "line_nearby_ratio": np.nan,
        "high_frequency_ratio": np.nan,
        "above64_ratio": np.nan,
        "stored_sfreq_verified": False,
        "device_verified": False,
        "evaluation_ready": False,
        "status": "pending",
        "error": "",
    }

    try:
        data = _load_validated_signal(recording, result)
        # Remove constant rows for descriptive analysis only.
        data = data[np.ptp(data, axis=1) > 0]

        if data.size == 0:
            raise ValueError("No nonconstant rows")

        result["active_rows"] = data.shape[0]

        sfreq = recording.documented_sfreq


        nperseg = min(4 * sfreq, data.shape[1])

        if nperseg < 2 * sfreq:
            raise ValueError("Insufficient spectral resolution")

        freq, psd = welch(
            data,
            fs=sfreq,
            nperseg=nperseg,
            detrend="constant",
            axis=1
        )

        if not np.isfinite(freq).all():
            raise ValueError("Nonfinite spectral frequencies")

        if not np.isfinite(psd).all():
            raise ValueError("Nonfinite spectral power")

        if np.any(psd < 0):
            raise ValueError("Negative spectral power")
        total = band_power(freq, psd, 1, 60)

        line = band_power(freq, psd, 49, 51)

        nearby = (
            band_power(freq, psd, 46, 48)
            + band_power(freq, psd, 52, 54)
        ) / 2

        high = band_power(freq, psd, 40, 60)

        result["line_relative_power"] = median_ratio(
            line, total
        )

        result["line_nearby_ratio"] = median_ratio(
            line, nearby
        )

        result["high_frequency_ratio"] = median_ratio(
            high, total
        )

        if sfreq == 256:

            above64 = band_power(freq, psd, 64, 120)

            broad = band_power(freq, psd, 1, 120)

            result["above64_ratio"] = median_ratio(
                above64, broad
            )

        required = [
            result["line_relative_power"],
            result["line_nearby_ratio"],
            result["high_frequency_ratio"],
        ]

        if sfreq == 256:
            required.append(result["above64_ratio"])

        if not np.isfinite(required).all():
            raise ValueError("Undefined spectral power ratios")

        result["status"] = "inspected"

    except Exception as exc:
        result["status"] = "error"
        result["error"] = str(exc)

    return result
def summarize_spectra(root: Path) -> dict:
    """Summarize recording-level and subject-level spectral signatures."""

    recordings = discover_recordings(root)

    groups = defaultdict(list)
    subject_formats = defaultdict(set)
    provisional_subjects = set()
    errors = []

    for recording in recordings:

        if recording.identity_status == "provisional":
            provisional_subjects.add(recording.subject)

        result = inspect_spectrum(recording)

        if result["status"] != "inspected":
            errors.append({
                "file": result["file"],
                "error": result["error"],
            })
            continue

        key = (
            result["group"],
            result["documented_sfreq"],
            result["variable"],
            result["provisional_channels"],
        )

        groups[key].append(result)
        subject_formats[recording.subject].add(key)

    summaries = []

    metrics = (
        "line_relative_power",
        "line_nearby_ratio",
        "high_frequency_ratio",
        "above64_ratio",
    )

    def describe(values):
        values = np.asarray(values, dtype=np.float64)
        values = values[np.isfinite(values)]

        if not values.size:
            return None

        with np.errstate(
            over="raise",
            divide="raise",
            invalid="raise"
        ):
            stats = {
                "median": float(np.median(values)),
                "q1": float(np.percentile(values, 25)),
                "q3": float(np.percentile(values, 75)),
            }

        if not np.isfinite(list(stats.values())).all():
            raise ValueError("Nonfinite aggregate statistics")

        return stats

    for key, records in sorted(groups.items()):

        group, rate, variable, channels = key

        by_subject = defaultdict(list)

        for record in records:
            by_subject[record["subject"]].append(record)

        subject_ids = set(by_subject)

        summary = {
            "group": group,
            "documented_sfreq": rate,
            "variable": variable,
            "provisional_channels": channels,
            "recordings": len(records),
            "potential_subjects": len(subject_ids),
            "provisional_subjects": len(
                subject_ids & provisional_subjects
            ),
            "subjects_in_multiple_formats": sorted(
                subject for subject in subject_ids
                if len(subject_formats[subject]) > 1
            ),
            "recording_level": {},
            "subject_level": {},
            "subject_level_counts": {},
        }

        for metric in metrics:

            recording_values = [
                record[metric] for record in records
            ]

            recording_stats = describe(recording_values)

            # Preserve existing output fields for compatibility.
            summary[metric] = recording_stats

            summary["recording_level"][metric] = (
                recording_stats
            )

            subject_values = []

            for subject in sorted(by_subject):

                values = np.asarray([
                    record[metric]
                    for record in by_subject[subject]
                ], dtype=np.float64)

                values = values[np.isfinite(values)]

                if values.size:
                    with np.errstate(
                        over="raise",
                        divide="raise",
                        invalid="raise"
                    ):
                        subject_value = float(
                            np.median(values)
                        )

                    if not np.isfinite(subject_value):
                        raise ValueError(
                            "Nonfinite subject-level statistic"
                        )

                    subject_values.append(subject_value)

            summary["subject_level"][metric] = describe(
                subject_values
            )

            summary["subject_level_counts"][metric] = len(
                subject_values
            )

        summaries.append(summary)

    return {
        "total_recordings": len(recordings),
        "inspected": len(recordings) - len(errors),
        "error_count": len(errors),
        "errors": errors,
        "potential_subjects": len({
            recording.subject for recording in recordings
        }),
        "inspected_potential_subjects": len(subject_formats),
        "provisional_subjects": len(provisional_subjects),
        "subjects_in_multiple_formats": sorted(
            subject
            for subject, formats in subject_formats.items()
            if len(formats) > 1
        ),
        "aggregation_method": {
            "recording_level": (
                "Statistics across individual recordings"
            ),
            "subject_level": (
                "Median within each subject, followed by "
                "statistics across subjects within each format group"
            ),
            "identity_verified": False,
            "format_groups_are_independent": False,
        },
        "format_groups": summaries,
        "device_identity_verified": False,
        "evaluation_authorized": False,
    }


def main(argv=None) -> int:
    """Run dataset auditing from the command line."""

    parser = argparse.ArgumentParser(
        description=(
            "Cejnek EEG dataset research audit. "
            "Not authorized for model evaluation."
        )
    )

    commands = parser.add_subparsers(
        dest="command",
        required=True
    )

    audit = commands.add_parser(
        "audit",
        help="Generate per-recording audit CSV"
    )

    audit.add_argument(
        "--data",
        type=Path,
        required=True
    )

    audit.add_argument(
        "--output",
        type=Path,
        required=True
    )

    spectra = commands.add_parser(
        "spectra",
        help="Summarize spectral confounding indicators"
    )

    spectra.add_argument(
        "--data",
        type=Path,
        required=True
    )

    args = parser.parse_args(argv)

    try:

        if args.command == "audit":

            result = generate_audit_csv(
                args.data,
                args.output
            )

            exit_code = 1 if result["errors"] else 0

        else:

            result = summarize_spectra(args.data)

            exit_code = 1 if result["error_count"] else 0

    except (OSError, ValueError, FloatingPointError) as exc:

        parser.exit(
            status=1,
            message=f"Error: {exc}\n"
        )

    print(json.dumps(
        result,
        indent=2,
        allow_nan=False
    ))

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
