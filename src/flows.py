"""Small, auditable feature set for a CICIDS2017 pilot."""
import numpy as np
import pandas as pd

FEATURES = ["Flow Duration", "Total Fwd Packets", "Total Backward Packets",
            "Total Length of Fwd Packets", "Total Length of Bwd Packets",
            "Flow Bytes/s", "Flow Packets/s", "Fwd Packet Length Mean"]
COLUMNS = ["Timestamp", "Label", *FEATURES]


def demo():
    rng = np.random.default_rng(17)
    frame = pd.DataFrame(rng.lognormal(size=(300, len(FEATURES))), columns=FEATURES)
    frame["Label"] = np.repeat(["BENIGN", "example-A", "example-B"], 100)
    frame.loc[100:, FEATURES[1]] *= 2
    frame["Timestamp"] = pd.date_range("2017-07-03", periods=300, freq="min").astype(str)
    frame.loc[20, FEATURES[3]] = np.inf
    return frame


def read_csv(path):
    frame = pd.read_csv(path, encoding="latin1", low_memory=False,
                        usecols=lambda name: name.strip() in COLUMNS)
    frame.columns = frame.columns.str.strip()
    if set(frame.columns) != set(COLUMNS) or frame.columns.has_duplicates:
        raise ValueError(f"{path.name}: check required columns {COLUMNS}")
    return frame


def prepare(raw, fmt):
    if not set(COLUMNS).issubset(raw):
        raise ValueError("Missing labelled flow columns, including Timestamp")
    rows = raw[COLUMNS].copy()
    rows["Label"] = rows.Label.astype("string").str.strip()
    if not pd.api.types.is_datetime64_any_dtype(rows.Timestamp):
        rows["Timestamp"] = pd.to_datetime(rows.Timestamp.astype("string").str.strip(),
                                           format=fmt, errors="raise")
    if rows.Timestamp.isna().any() or rows.Label.isna().any() or rows.Label.eq("").any():
        raise ValueError("Missing timestamp or class")
    if rows.Label.str.upper().eq("BENIGN").nunique() != 2:
        raise ValueError("Require BENIGN and at least one attack class")
    for name in FEATURES:
        rows[name] = pd.to_numeric(rows[name], errors="raise").replace([np.inf, -np.inf], np.nan)
    if "_record" in raw:
        return rows.loc[~raw["_record"].duplicated()]
    return rows.drop_duplicates()


def partitions(rows):
    """Allocate whole timestamp blocks within each original traffic label."""
    assigned = pd.Series(-1, index=rows.index, dtype="int8")
    for label, group in rows.groupby("Label"):
        counts = group.Timestamp.value_counts().sort_index()
        if len(counts) < 3:
            raise ValueError(f"Insufficient distinct times for 70/15/15: {label}")
        cumulative = counts.cumsum().to_numpy() / len(group)
        # Leave a block for each later partition. Earlier cut wins a tie.
        first = int(np.argmin(abs(cumulative[:-2] - .70)))
        second = first + 1 + int(np.argmin(abs(cumulative[first+1:-1] - .85)))
        assigned.loc[group.index] = (group.Timestamp.gt(counts.index[first]).astype("int8")
                                     + group.Timestamp.gt(counts.index[second]).astype("int8"))
    return tuple(assigned.eq(i) for i in range(3))


def matrices(rows, train, val):
    x = rows.loc[train, FEATURES]
    medians = x.median()
    if medians.isna().any():
        raise ValueError("An entire training feature is missing")
    return x.fillna(medians), rows.loc[val, FEATURES].fillna(medians)
