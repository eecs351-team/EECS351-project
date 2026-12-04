"""140k Real and Fake Faces parquet shards: balanced selection and preprocessing.

REAL images are FFHQ photographs and FAKE images come from StyleGAN; both are
stored as 256x256 JPEG bytes inside Hugging Face parquet shards.
"""

from io import BytesIO
from pathlib import Path
import random
import warnings

import numpy as np
from PIL import Image, UnidentifiedImageError
import pyarrow.parquet as pq

from ..config import LABELS
from .preprocessing import to_grayscale

IMAGE_SIZE = (256, 256)


def decode_face(data: bytes, recompress_quality: int | None = None, color: bool = False
                ) -> tuple[np.ndarray, int | None]:
    """JPEG bytes -> ITU-R 601 L grayscale in [0, 1], plus the luminance table sum.

    The quantization-table sum is a compression fingerprint: a smaller sum means
    finer quantization (higher JPEG quality). With ``recompress_quality`` both
    classes are re-encoded identically before conversion to remove that cue.
    With ``color`` the decoded H x W x 3 float64 RGB array in [0, 1] is returned
    instead of grayscale (used by the noise-residual experiment).
    """
    with Image.open(BytesIO(data)) as image:
        if (image.height, image.width) != IMAGE_SIZE:
            raise ValueError(f"Expected {IMAGE_SIZE}, got {(image.height, image.width)}")
        tables = getattr(image, "quantization", None) or {}
        table_sum = int(sum(tables[0])) if 0 in tables else None
        rgb = image.convert("RGB")
    if recompress_quality is not None:
        buffer = BytesIO()
        rgb.save(buffer, format="JPEG", quality=recompress_quality)
        buffer.seek(0)
        with Image.open(buffer) as image:
            table_sum = int(sum(image.quantization[0]))
            rgb = image.convert("RGB")
    if color:
        return np.asarray(rgb, dtype=np.float64) / 255.0, table_sum
    return to_grayscale(rgb), table_sum


def iter_faces(shard: Path, split: str, per_class: int, seed: int, report: dict,
               recompress_quality: int | None = None, color: bool = False,
               excluded_records: set[str] | None = None):
    """Yield (record id, label, image, table sum) for a balanced, seeded subset.

    The shard's own ``label`` column uses real=0 and fake=1, matching LABELS.
    Corrupt or wrong-sized images are skipped and replaced deterministically.
    Previously used records can be excluded to create a disjoint holdout.
    """
    shard = Path(shard)
    if per_class < 1:
        raise ValueError("per-class sample counts must be positive")
    table = pq.read_table(shard, columns=["image", "label"])
    labels = table.column("label").to_numpy()
    images = table.column("image")
    for name, label in LABELS.items():
        rows = np.flatnonzero(labels == label).tolist()
        if len(rows) < per_class:
            raise ValueError(f"{shard.name}/{name}: requested {per_class}, found {len(rows)}")
        random.Random(f"{seed}:{split}:{name}").shuffle(rows)
        counts = {"available": len(rows), "requested": per_class,
                  "processed": 0, "skipped": []}
        if excluded_records is not None:
            counts["excluded"] = 0
        report[name] = counts
        for row in rows:
            if counts["processed"] == per_class:
                break
            record = f"{shard.name}#{row}"
            if excluded_records is not None and record in excluded_records:
                counts["excluded"] += 1
                continue
            try:
                image, table_sum = decode_face(images[row].as_py()["bytes"], recompress_quality,
                                               color)
            except (OSError, UnidentifiedImageError, ValueError) as error:
                counts["skipped"].append({"image_path": record, "reason": str(error)})
                warnings.warn(f"Skipping {record}: {error}", stacklevel=2)
                continue
            counts["processed"] += 1
            yield record, label, image, table_sum
        if counts["processed"] < per_class:
            raise ValueError(f"{shard.name}/{name}: only {counts['processed']} valid images")


def iter_selected_faces(shard: Path, records, report: dict | None = None,
                        recompress_quality: int | None = None, color: bool = False):
    """Yield decoded faces in a caller-provided record order.

    This is used to reuse an existing spectral NPZ while extracting additional
    feature families for exactly the same images and rows.
    """
    shard = Path(shard)
    table = pq.read_table(shard, columns=["image", "label"])
    labels = table.column("label").to_numpy()
    images = table.column("image")
    expected_name = shard.name
    if report is not None:
        for name in LABELS:
            report.setdefault(name, {"available": int(np.sum(labels == LABELS[name])),
                                     "requested": 0, "processed": 0,
                                     "skipped": [], "excluded": 0})
    for record in records:
        try:
            shard_name, row_text = record.rsplit("#", 1)
            row = int(row_text)
        except (AttributeError, ValueError) as error:
            raise ValueError(f"Invalid record identifier {record!r}") from error
        if shard_name != expected_name or not 0 <= row < len(labels):
            raise ValueError(f"Record {record!r} does not belong to {expected_name}")
        label = int(labels[row])
        if label not in LABELS.values():
            raise ValueError(f"Record {record!r} has invalid label {label}")
        name = "REAL" if label == 0 else "FAKE"
        try:
            image, table_sum = decode_face(images[row].as_py()["bytes"], recompress_quality,
                                           color)
        except (OSError, UnidentifiedImageError, ValueError) as error:
            raise ValueError(f"Cannot decode selected record {record!r}: {error}") from error
        if report is not None:
            report[name]["requested"] += 1
            report[name]["processed"] += 1
        yield record, label, image, table_sum


def load_rgb_examples(shard: Path, split: str, per_class: int, seed: int) -> dict:
    """Select the original plot's RGB examples, preserving row shuffle and decode errors."""
    table = pq.read_table(shard, columns=["image", "label"])
    labels = table.column("label").to_numpy()
    images = table.column("image")
    examples = {}
    for name, label in LABELS.items():
        rows = np.flatnonzero(labels == label).tolist()
        random.Random(f"{seed}:{split}:{name}").shuffle(rows)
        examples[label] = []
        for index in rows[:per_class]:
            with Image.open(BytesIO(images[index].as_py()["bytes"])) as image:
                examples[label].append(np.asarray(image.convert("RGB")))
    return examples
