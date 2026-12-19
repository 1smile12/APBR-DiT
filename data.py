
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
data.py
=======

Convert BraTS 3D NIfTI volumes into split-organized HDF5 slice datasets.

Supported BraTS suffixes:
    T1CE  : -t1c.nii / -t1c.nii.gz
    T1    : -t1n.nii / -t1n.nii.gz
    FLAIR : -t2f.nii / -t2f.nii.gz
    T2    : -t2w.nii / -t2w.nii.gz
    SEG   : -seg.nii / -seg.nii.gz

Important:
    Exact suffix matching is used. Substring matching is prohibited.

Optional:
    --manifest_csv split_manifest.csv

Manifest columns:
    case_id, patient_id, split

Recommended split values:
    train, valid, test

The manifest is authoritative when provided.
"""

import argparse
import os
import sys
import warnings
from pathlib import Path

import h5py
import nibabel as nib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from skimage.transform import resize
from tqdm import tqdm


# ============================================================
# 1. Modality definitions
# ============================================================

DEFAULT_MODALITIES = ("flair", "t1", "t1ce", "t2")

MODALITY_SUFFIXES = {
    "flair": ("-t2f.nii.gz", "-t2f.nii"),
    "t1":    ("-t1n.nii.gz", "-t1n.nii"),
    "t1ce":  ("-t1c.nii.gz", "-t1c.nii"),
    "t2":    ("-t2w.nii.gz", "-t2w.nii"),
    "seg":   ("-seg.nii.gz", "-seg.nii"),
}

SPLIT_ALIASES = {
    "train": "train",
    "training": "train",
    "valid": "valid",
    "validation": "valid",
    "val": "valid",
    "test": "test",
    "testing": "test",
}


# ============================================================
# 2. Utility functions
# ============================================================

def normalize_split_name(value):
    """Normalize split labels."""
    value = str(value).strip().lower()

    if value not in SPLIT_ALIASES:
        raise ValueError(
            f"Unsupported split label: {value}. "
            f"Expected train/valid/test."
        )

    return SPLIT_ALIASES[value]


def normalize_case_id(value):
    """Normalize case ID without changing its actual identity."""
    return str(value).strip()


def normalize_volume(
    volume,
    percentiles=(0.5, 99.5),
    zero_threshold=1e-6,
):
    """
    Percentile normalization within the nonzero foreground.

    Background remains zero.
    Normalization is performed on the complete 3D volume,
    not independently on each 2D slice.
    """

    volume = np.asarray(volume, dtype=np.float32)

    volume = np.nan_to_num(
        volume,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    mask = np.abs(volume) > zero_threshold

    if not np.any(mask):
        return np.zeros_like(volume, dtype=np.float32)

    fg_values = volume[mask]

    low, high = np.percentile(
        fg_values,
        percentiles,
    )

    scale = float(high - low)

    normalized = np.zeros_like(
        volume,
        dtype=np.float32,
    )

    if scale > 1e-6:
        normalized[mask] = (
            np.clip(fg_values, low, high) - low
        ) / scale

    return normalized.astype(np.float32)


def load_nifti(path):
    """Load a NIfTI volume as float32."""
    img = nib.load(str(path))

    data = np.asarray(
        img.dataobj,
        dtype=np.float32,
    )

    data = np.squeeze(data)

    if data.ndim != 3:
        raise ValueError(
            f"Expected a 3D NIfTI volume, "
            f"got shape={data.shape}: {path}"
        )

    return img, data


# ============================================================
# 3. Exact modality file matching
# ============================================================

def find_modality_file(case_dir, case_id, target_modality):
    """
    Find a modality using an exact case-specific suffix.

    This function deliberately does NOT use substring matching.

    Examples:
        t1    -> CASE-t1n.nii.gz
        t1ce  -> CASE-t1c.nii.gz
        flair -> CASE-t2f.nii.gz
        t2    -> CASE-t2w.nii.gz
    """

    if target_modality not in MODALITY_SUFFIXES:
        raise ValueError(
            f"Unknown modality: {target_modality}"
        )

    case_dir = Path(case_dir)

    suffixes = MODALITY_SUFFIXES[target_modality]

    matches = []

    for suffix in suffixes:
        candidate = case_dir / f"{case_id}{suffix}"

        if candidate.is_file():
            matches.append(candidate.resolve())

    # Also detect unexpected duplicate representations,
    # such as both .nii and .nii.gz being present.
    if len(matches) > 1:
        raise RuntimeError(
            f"Multiple files found for {case_id}, "
            f"modality={target_modality}: "
            f"{[str(x) for x in matches]}"
        )

    if len(matches) == 0:
        # Do not silently select a file with a similar name.
        raise FileNotFoundError(
            f"Cannot find exact file for "
            f"case={case_id}, modality={target_modality}, "
            f"directory={case_dir}, suffixes={suffixes}"
        )

    return str(matches[0])


def validate_unique_modality_files(file_map, case_id):
    """Ensure each modality resolves to a different physical file."""

    paths = [
        os.path.realpath(path)
        for path in file_map.values()
    ]

    if len(paths) != len(set(paths)):
        duplicated = pd.Series(paths).value_counts()
        duplicated = duplicated[duplicated > 1]

        raise RuntimeError(
            f"Modality file collision detected for {case_id}:\n"
            f"{duplicated.to_string()}"
        )


# ============================================================
# 4. Spatial consistency checks
# ============================================================

def validate_volume_geometry(
    image_info,
    case_id,
    affine_atol=1e-4,
):
    """
    Check that all modalities have compatible array dimensions
    and affine matrices.

    This check does not perform registration.
    """

    reference_modality = next(iter(image_info))

    ref_img, ref_data = image_info[reference_modality]

    ref_shape = ref_data.shape
    ref_affine = ref_img.affine

    for modality, (img, data) in image_info.items():

        if data.shape != ref_shape:
            raise ValueError(
                f"Volume shape mismatch for {case_id}: "
                f"{reference_modality}={ref_shape}, "
                f"{modality}={data.shape}"
            )

        if not np.allclose(
            img.affine,
            ref_affine,
            atol=affine_atol,
            rtol=0,
        ):
            raise ValueError(
                f"Affine mismatch for {case_id}: "
                f"{reference_modality} vs {modality}\n"
                f"{img.affine}\n"
                f"{ref_affine}"
            )


# ============================================================
# 5. Slice resizing
# ============================================================

def resize_slice(slice_2d, target_size):
    """Resize a 2D slice using cubic interpolation."""

    if tuple(slice_2d.shape) == tuple(target_size):
        return np.asarray(
            slice_2d,
            dtype=np.float32,
        )

    result = resize(
        slice_2d,
        target_size,
        order=3,
        preserve_range=True,
        anti_aliasing=True,
    )

    return result.astype(np.float32)


# ============================================================
# 6. Process one 3D case
# ============================================================

def process_case(
    case_dir,
    case_id,
    modalities=DEFAULT_MODALITIES,
    target_size=(256, 256),
    slice_axis=2,
    zero_threshold=1e-6,
    foreground_ratio_thresh=0.01,
):
    """
    Convert one case into aligned 2D samples.

    Returns
    -------
    samples:
        float32 array, shape (N, C, H, W)

    slice_indices:
        int32 array, original slice indices along slice_axis

    source_files:
        dict mapping modality to exact NIfTI path
    """

    case_dir = Path(case_dir)

    image_info = {}
    source_files = {}

    # --------------------------------------------------------
    # 6.1 Resolve all source files first
    # --------------------------------------------------------

    for modality in modalities:

        nii_path = find_modality_file(
            case_dir=case_dir,
            case_id=case_id,
            target_modality=modality,
        )

        source_files[modality] = nii_path

    validate_unique_modality_files(
        source_files,
        case_id,
    )

    # --------------------------------------------------------
    # 6.2 Load original NIfTI volumes
    # --------------------------------------------------------

    for modality, nii_path in source_files.items():

        img, volume = load_nifti(nii_path)

        image_info[modality] = (img, volume)

    # --------------------------------------------------------
    # 6.3 Validate spatial geometry
    # --------------------------------------------------------

    validate_volume_geometry(
        image_info,
        case_id,
    )

    # --------------------------------------------------------
    # 6.4 Normalize and move slice axis
    # --------------------------------------------------------

    volumes = {}

    num_slices_list = []

    for modality in modalities:

        img, volume = image_info[modality]

        volume = normalize_volume(
            volume,
            zero_threshold=zero_threshold,
        )

        volume = np.moveaxis(
            volume,
            slice_axis,
            0,
        )

        volumes[modality] = volume

        num_slices_list.append(
            volume.shape[0]
        )

    if len(set(num_slices_list)) != 1:
        raise ValueError(
            f"Slice counts mismatch for {case_id}: "
            f"{dict(zip(modalities, num_slices_list))}"
        )

    num_slices = num_slices_list[0]

    # --------------------------------------------------------
    # 6.5 Construct aligned samples
    # --------------------------------------------------------

    kept_samples = []
    kept_slice_indices = []

    for slice_idx in range(num_slices):

        channel_slices = []
        foreground_union = None

        for modality in modalities:

            slice_2d = volumes[modality][slice_idx]

            slice_2d = resize_slice(
                slice_2d,
                target_size,
            )

            channel_slices.append(slice_2d)

            current_fg = (
                np.abs(slice_2d) > zero_threshold
            )

            if foreground_union is None:
                foreground_union = current_fg.copy()
            else:
                foreground_union |= current_fg

        foreground_ratio = float(
            foreground_union.mean()
        )

        if foreground_ratio < foreground_ratio_thresh:
            continue

        sample = np.stack(
            channel_slices,
            axis=0,
        )

        # ----------------------------------------------------
        # Critical check:
        # Do not allow duplicated channels to pass silently.
        # ----------------------------------------------------

        for i in range(len(modalities)):
            for j in range(i + 1, len(modalities)):

                if np.array_equal(
                    sample[i],
                    sample[j],
                ):
                    warnings.warn(
                        f"Identical channels detected: "
                        f"{case_id}, slice={slice_idx}, "
                        f"{modalities[i]} == {modalities[j]}. "
                        f"Check original source images."
                    )

        kept_samples.append(sample)

        kept_slice_indices.append(slice_idx)

    if not kept_samples:
        warnings.warn(
            f"No usable slices found for {case_id}."
        )

        return None, None, source_files

    samples = np.stack(
        kept_samples,
        axis=0,
    ).astype(np.float32)

    slice_indices = np.asarray(
        kept_slice_indices,
        dtype=np.int32,
    )

    skipped = num_slices - len(kept_samples)

    print(
        f"  {case_id}: kept={len(kept_samples)}, "
        f"skipped={skipped}, "
        f"channels={list(modalities)}"
    )

    return samples, slice_indices, source_files


# ============================================================
# 7. HDF5 initialization
# ============================================================

def init_h5(
    output_path,
    modalities,
    target_size,
    slice_axis,
    foreground_ratio_thresh,
):
    """Create an HDF5 file with traceable metadata."""

    output_dir = os.path.dirname(
        os.path.abspath(output_path)
    )

    os.makedirs(
        output_dir,
        exist_ok=True,
    )

    str_dtype = h5py.string_dtype(
        encoding="utf-8"
    )

    h5_file = h5py.File(
        output_path,
        "w",
    )

    h5_file.create_dataset(
        "images",
        shape=(
            0,
            len(modalities),
            target_size[0],
            target_size[1],
        ),
        maxshape=(
            None,
            len(modalities),
            target_size[0],
            target_size[1],
        ),
        chunks=(
            1,
            len(modalities),
            target_size[0],
            target_size[1],
        ),
        dtype=np.float32,
        compression="gzip",
    )

    h5_file.create_dataset(
        "slice_idx",
        shape=(0,),
        maxshape=(None,),
        dtype=np.int32,
    )

    h5_file.create_dataset(
        "case_id",
        shape=(0,),
        maxshape=(None,),
        dtype=str_dtype,
    )

    h5_file.create_dataset(
        "patient_id",
        shape=(0,),
        maxshape=(None,),
        dtype=str_dtype,
    )

    # One source-file record per modality per slice.
    for modality in modalities:
        h5_file.create_dataset(
            f"source_file_{modality}",
            shape=(0,),
            maxshape=(None,),
            dtype=str_dtype,
        )

    h5_file.attrs["modality_order"] = np.asarray(
        modalities,
        dtype=str_dtype,
    )

    h5_file.attrs["target_size"] = np.asarray(
        target_size,
        dtype=np.int32,
    )

    h5_file.attrs["slice_axis"] = int(
        slice_axis
    )

    h5_file.attrs["foreground_ratio_thresh"] = float(
        foreground_ratio_thresh
    )

    h5_file.attrs["normalization"] = (
        "3D foreground percentile normalization, "
        "percentiles=(0.5,99.5)"
    )

    h5_file.attrs["modality_matching"] = (
        "Exact case-specific suffix matching"
    )

    return h5_file


# ============================================================
# 8. Append samples to HDF5
# ============================================================

def append_to_h5(
    h5_file,
    samples,
    case_id,
    patient_id,
    slice_indices,
    source_files,
    modalities,
):
    """Append samples and provenance metadata."""

    if samples is None or samples.shape[0] == 0:
        return

    num_new = samples.shape[0]

    images_ds = h5_file["images"]
    slice_idx_ds = h5_file["slice_idx"]
    case_id_ds = h5_file["case_id"]
    patient_id_ds = h5_file["patient_id"]

    start = images_ds.shape[0]
    end = start + num_new

    images_ds.resize(
        (end,) + images_ds.shape[1:]
    )

    slice_idx_ds.resize((end,))
    case_id_ds.resize((end,))
    patient_id_ds.resize((end,))

    images_ds[start:end] = samples

    slice_idx_ds[start:end] = slice_indices

    case_id_ds[start:end] = [
        case_id
    ] * num_new

    patient_id_ds[start:end] = [
        patient_id
    ] * num_new

    for modality in modalities:

        source_ds = h5_file[
            f"source_file_{modality}"
        ]

        source_ds.resize((end,))

        source_ds[start:end] = [
            source_files[modality]
        ] * num_new


# ============================================================
# 9. Discover case directories
# ============================================================

def find_case_directories(root_dir):
    """
    Discover case folders under recognized split folders.

    Unlike the previous implementation, this function does not
    return immediately after finding the first split directory.

    Returns:
        dict: case_id -> case_dir
    """

    root_dir = Path(root_dir)

    if not root_dir.is_dir():
        raise NotADirectoryError(root_dir)

    split_dir_names = [
        "train",
        "training",
        "valid",
        "validation",
        "val",
        "test",
        "testing",
    ]

    case_dirs = {}

    existing_split_dirs = []

    for split_name in split_dir_names:

        split_path = root_dir / split_name

        if split_path.is_dir():
            existing_split_dirs.append(split_path)

    if existing_split_dirs:

        candidate_dirs = []

        for split_path in existing_split_dirs:

            for child in sorted(split_path.iterdir()):

                if child.is_dir():
                    candidate_dirs.append(child)

    else:

        candidate_dirs = [
            child
            for child in sorted(root_dir.iterdir())
            if child.is_dir()
        ]

    for case_path in candidate_dirs:

        case_id = normalize_case_id(
            case_path.name
        )

        has_nifti = any(
            fname.lower().endswith(
                (".nii", ".nii.gz")
            )
            for fname in os.listdir(case_path)
        )

        if not has_nifti:
            continue

        if case_id in case_dirs:
            raise RuntimeError(
                f"Duplicate case directory detected: "
                f"{case_id}\n"
                f"{case_dirs[case_id]}\n"
                f"{case_path}"
            )

        case_dirs[case_id] = str(
            case_path.resolve()
        )

    return case_dirs


# ============================================================
# 10. Manifest-based split
# ============================================================

def load_manifest(
    manifest_csv,
    case_dirs,
):
    """
    Read the authoritative case/patient/split manifest.

    Required columns:
        case_id, patient_id, split

    The manifest controls the split assignment.
    """

    df = pd.read_csv(
        manifest_csv,
        dtype=str,
    )

    required = {
        "case_id",
        "patient_id",
        "split",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Manifest missing columns: {sorted(missing)}"
        )

    df = df[
        ["case_id", "patient_id", "split"]
    ].copy()

    df["case_id"] = df["case_id"].map(
        normalize_case_id
    )

    df["patient_id"] = df["patient_id"].astype(
        str
    ).str.strip()

    df["split"] = df["split"].map(
        normalize_split_name
    )

    if df["case_id"].duplicated().any():
        duplicates = df.loc[
            df["case_id"].duplicated(keep=False),
            "case_id",
        ].tolist()

        raise ValueError(
            f"Duplicate case_id in manifest: {duplicates[:20]}"
        )

    if (
        df["patient_id"].eq("").any()
        or df["patient_id"].isna().any()
    ):
        raise ValueError(
            "Manifest contains empty patient_id."
        )

    # One patient must belong to only one split.
    patient_split_counts = (
        df.groupby("patient_id")["split"]
        .nunique()
    )

    leakage_patients = patient_split_counts[
        patient_split_counts > 1
    ]

    if len(leakage_patients):
        raise ValueError(
            "Patient-level split leakage detected:\n"
            f"{leakage_patients.to_string()}"
        )

    manifest_cases = set(df["case_id"])
    available_cases = set(case_dirs)

    missing_dirs = sorted(
        manifest_cases - available_cases
    )

    extra_dirs = sorted(
        available_cases - manifest_cases
    )

    if missing_dirs:
        raise RuntimeError(
            "Manifest cases missing from data root: "
            f"{missing_dirs[:30]}"
        )

    if extra_dirs:
        warnings.warn(
            f"{len(extra_dirs)} case directories are not "
            f"in the manifest and will be ignored. "
            f"Examples: {extra_dirs[:10]}"
        )

    entries = {
        "train": [],
        "valid": [],
        "test": [],
    }

    for row in df.itertuples(index=False):

        case_id = row.case_id
        patient_id = row.patient_id
        split = row.split

        entries[split].append({
            "case_id": case_id,
            "patient_id": patient_id,
            "case_dir": case_dirs[case_id],
        })

    print("\nManifest audit:")

    for split, items in entries.items():

        patients = {
            x["patient_id"]
            for x in items
        }

        print(
            f"  {split}: "
            f"{len(items)} examinations, "
            f"{len(patients)} patients"
        )

    return entries


# ============================================================
# 11. Random split fallback
# ============================================================

def random_split_cases(
    case_dirs,
    val_ratio,
    test_ratio,
    seed,
):
    """
    Fallback split when no manifest is supplied.

    This fallback splits cases, not patients.
    For patient-level studies, use --manifest_csv.
    """

    case_ids = sorted(case_dirs)

    if not case_ids:
        raise RuntimeError("No cases found.")

    if val_ratio < 0 or test_ratio < 0:
        raise ValueError("Split ratios cannot be negative.")

    if val_ratio + test_ratio >= 1:
        raise ValueError(
            "val_ratio + test_ratio must be less than 1."
        )

    if test_ratio == 0 and val_ratio == 0:
        train_ids = case_ids
        valid_ids = []
        test_ids = []

    elif test_ratio == 0:
        train_ids, valid_ids = train_test_split(
            case_ids,
            test_size=val_ratio,
            random_state=seed,
        )
        test_ids = []

    elif val_ratio == 0:
        train_ids, test_ids = train_test_split(
            case_ids,
            test_size=test_ratio,
            random_state=seed,
        )
        valid_ids = []

    else:
        train_ratio = 1.0 - val_ratio - test_ratio

        train_temp, test_ids = train_test_split(
            case_ids,
            test_size=test_ratio,
            random_state=seed,
        )

        val_fraction = (
            val_ratio /
            (train_ratio + val_ratio)
        )

        train_ids, valid_ids = train_test_split(
            train_temp,
            test_size=val_fraction,
            random_state=seed,
        )

    def make_entries(ids):
        return [
            {
                "case_id": case_id,
                "patient_id": case_id,
                "case_dir": case_dirs[case_id],
            }
            for case_id in ids
        ]

    return {
        "train": make_entries(train_ids),
        "valid": make_entries(valid_ids),
        "test": make_entries(test_ids),
    }


# ============================================================
# 12. Build one HDF5 split
# ============================================================

def build_split(
    output_path,
    case_list,
    args,
):
    """Build one split-level HDF5 dataset."""

    if not case_list:
        print(
            f"No cases assigned to {output_path}; skipping."
        )
        return 0

    total_samples = 0

    target_size = tuple(args.target_size)

    with init_h5(
        output_path=output_path,
        modalities=args.modalities,
        target_size=target_size,
        slice_axis=args.slice_axis,
        foreground_ratio_thresh=args.foreground_ratio_thresh,
    ) as h5_file:

        for entry in tqdm(
            case_list,
            desc=os.path.basename(output_path),
        ):

            case_id = entry["case_id"]
            patient_id = entry["patient_id"]
            case_dir = entry["case_dir"]

            samples, slice_indices, source_files = process_case(
                case_dir=case_dir,
                case_id=case_id,
                modalities=args.modalities,
                target_size=target_size,
                slice_axis=args.slice_axis,
                foreground_ratio_thresh=args.foreground_ratio_thresh,
            )

            if samples is None:
                continue

            append_to_h5(
                h5_file=h5_file,
                samples=samples,
                case_id=case_id,
                patient_id=patient_id,
                slice_indices=slice_indices,
                source_files=source_files,
                modalities=args.modalities,
            )

            total_samples += samples.shape[0]

    return total_samples


# ============================================================
# 13. Main
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Convert BraTS NIfTI volumes into "
            "split-level HDF5 slice datasets."
        )
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Root directory containing case folders.",
    )

    parser.add_argument(
        "--output",
        required=True,
        help="Output directory for HDF5 files.",
    )

    parser.add_argument(
        "--manifest_csv",
        default=None,
        help=(
            "Optional authoritative split manifest "
            "with case_id, patient_id, split."
        ),
    )

    parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.1,
    )

    parser.add_argument(
        "--test_ratio",
        type=float,
        default=0.1,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--target_size",
        type=int,
        nargs=2,
        default=[256, 256],
    )

    parser.add_argument(
        "--modalities",
        nargs="+",
        default=list(DEFAULT_MODALITIES),
        choices=["flair", "t1", "t1ce", "t2"],
    )

    parser.add_argument(
        "--slice_axis",
        type=int,
        default=2,
        choices=[0, 1, 2],
    )

    parser.add_argument(
        "--foreground-ratio-thresh",
        type=float,
        default=0.01,
    )

    parser.add_argument(
        "--train_subdir",
        default="train",
    )

    parser.add_argument(
        "--valid_subdir",
        default="valid",
    )

    parser.add_argument(
        "--test_subdir",
        default="test",
    )

    parser.add_argument(
        "--no_split",
        action="store_true",
        help="Put all cases into the training HDF5.",
    )

    args = parser.parse_args()

    if len(set(args.modalities)) != len(args.modalities):
        raise ValueError(
            f"Repeated modalities in --modalities: "
            f"{args.modalities}"
        )

    if args.no_split and args.manifest_csv:
        raise ValueError(
            "--no_split and --manifest_csv cannot be used together."
        )

    # --------------------------------------------------------
    # Discover cases
    # --------------------------------------------------------

    print("\n========== 1. Discover cases ==========")

    case_dirs = find_case_directories(
        args.input
    )

    print("Discovered cases:", len(case_dirs))

    if not case_dirs:
        sys.exit(
            f"No case directories found under {args.input}"
        )

    # --------------------------------------------------------
    # Assign splits
    # --------------------------------------------------------

    print("\n========== 2. Assign splits ==========")

    if args.manifest_csv:

        split_entries = load_manifest(
            args.manifest_csv,
            case_dirs,
        )

    elif args.no_split:

        split_entries = {
            "train": [
                {
                    "case_id": case_id,
                    "patient_id": case_id,
                    "case_dir": case_dir,
                }
                for case_id, case_dir in case_dirs.items()
            ],
            "valid": [],
            "test": [],
        }

    else:

        warnings.warn(
            "No manifest supplied. Random case-level splitting "
            "will be used. This is not recommended for "
            "patient-level evaluation."
        )

        split_entries = random_split_cases(
            case_dirs=case_dirs,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
        )

    # --------------------------------------------------------
    # Build outputs
    # --------------------------------------------------------

    os.makedirs(
        args.output,
        exist_ok=True,
    )

    split_configs = [
        (
            "train",
            args.train_subdir,
        ),
        (
            "valid",
            args.valid_subdir,
        ),
        (
            "test",
            args.test_subdir,
        ),
    ]

    print("\n========== 3. Build HDF5 ==========")

    for split_name, output_name in split_configs:

        case_list = split_entries[split_name]

        if not case_list:
            print(
                f"{split_name}: no cases; skipped."
            )
            continue

        output_path = os.path.join(
            args.output,
            f"{output_name}.h5",
        )

        count = build_split(
            output_path=output_path,
            case_list=case_list,
            args=args,
        )

        print(
            f"Saved {count} slices to {output_path}"
        )

    print("\nDone.")


if __name__ == "__main__":
    main()
