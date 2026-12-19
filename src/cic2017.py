"""Read only the audited GeneratedLabelledFlows release, without extracting paths."""
import hashlib
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .flows import COLUMNS

SHA256 = "7bdbef286f8893f31c6db12105fa097fa5c2dcc6733179037a08129d150ea27a"
DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday")


def capture_time(raw, day):
    fmt = "%d/%m/%Y %H:%M:%S" if day == "Monday" else "%d/%m/%Y %H:%M"
    times = pd.to_datetime(raw, format=fmt, errors="raise")
    hours = times.dt.hour
    date = pd.Timestamp(2017, 7, DAYS.index(day) + 3)
    if not (times.dt.normalize().eq(date) & hours.isin([1, 2, 3, 4, 5, 8, 9, 10, 11, 12])).all():
        raise ValueError("Unexpected capture date or ambiguous clock value")
    return times + pd.to_timedelta(np.where(hours <= 5, 12, 0), unit="h")


def load_archive(path, extra_columns=(), *, audit_labels=False):
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != SHA256:
            raise ValueError("SHA-256 differs from the supported GeneratedLabelledFlows release")
    selected = set(COLUMNS).union(extra_columns)
    frames, audit = [], []
    with ZipFile(path) as archive:
        for name in sorted(n for n in archive.namelist() if n.endswith(".csv")):
            filename = name.split("/")[-1]
            day = filename.split("-")[0]
            data = BytesIO(archive.read(name))
            next(data)
            # This release has one record per line. Hash all fields before projection.
            fingerprints = [hashlib.sha256(line.rstrip(b"\r\n")).digest()
                            if line.strip(b" ,\t\r\n") else None for line in data]
            data.seek(0)
            frame = pd.read_csv(data, encoding="cp1252", skip_blank_lines=False,
                                usecols=lambda col: col.strip() in selected, low_memory=False)
            frame.columns = frame.columns.str.strip()
            if audit_labels:
                # Label is the final column in this pinned, single-line release.
                data.seek(0)
                if next(data).rstrip().rsplit(b",", 1)[-1].strip() != b"Label":
                    raise ValueError("Expected final Label column")
                frame["_without_label"] = [hashlib.sha256(line.rsplit(b",", 1)[0]).digest()
                                           for line in data]
            frame["_record"] = fingerprints
            blank = frame["_record"].isna()
            audit.append(dict(file=filename, rows=len(frame), empty=int(blank.sum())))
            frame = frame.loc[~blank].copy()
            frame["Timestamp"] = capture_time(frame.Timestamp, day)
            frames.append(frame)
    return pd.concat(frames, ignore_index=True), audit
