"""Sensitivity analysis using a bidirectional flow-start gap as a session proxy."""
import numpy as np
import pandas as pd

KEYS = ["Source IP", "Source Port", "Destination IP", "Destination Port", "Protocol"]


def session_ids(rows, gap_seconds, *, use_duration=False):
    """Group by starts or the latest prior estimated end, independently of labels."""
    if (gap_seconds <= 0 or not rows.index.is_unique
            or rows[KEYS + ["Timestamp"]].isna().any().any()):
        raise ValueError("Expected complete flow keys, unique row indices and positive gap")
    # Jointly encode both endpoint columns so that reversed traffic uses the same key.
    endpoints = pd.concat([rows["Source IP"], rows["Destination IP"]], ignore_index=True)
    ips = pd.factorize(endpoints)[0].reshape(2, -1)
    ports = rows[["Source Port", "Destination Port"]].to_numpy().T
    if ((ports < 0) | (ports > 65535) | (ports != ports.astype("int64"))).any():
        raise ValueError("Invalid port")
    a, b = ips * 65536 + ports.astype("int64")
    ordered = pd.DataFrame({"a": np.minimum(a, b), "b": np.maximum(a, b),
                            "proto": rows.Protocol, "t": rows.Timestamp}, index=rows.index)
    key = ["a", "b", "proto"]
    ordered.sort_values(key + ["t"], inplace=True)
    new_key = ordered[key].ne(ordered[key].shift()).any(axis=1)
    if use_duration:
        duration = rows["Flow Duration"].reindex(ordered.index)
        if not np.isfinite(duration).all():
            raise ValueError("Expected finite microsecond durations")
        end = ordered.t + pd.to_timedelta(duration.clip(lower=0), unit="us")
        # A short nested flow cannot make an earlier long flow finish sooner.
        previous = end.groupby(new_key.cumsum(), sort=False).cummax().shift()
    else:
        previous = ordered.t.shift()
    starts = new_key | (ordered.t - previous).gt(pd.Timedelta(seconds=gap_seconds))
    return starts.cumsum().reindex(rows.index)


def isolate(groups, masks):
    """Remove earlier rows of mixed groups. Never move a record to another set."""
    if (len(masks) != 3 or groups.isna().any()
            or any(not m.index.equals(groups.index) for m in masks)
            or not (np.stack(masks).sum(axis=0) == 1).all()):
        raise ValueError("Require one partition per keyed record")
    order = pd.Series(np.argmax(np.stack(masks), axis=0), index=groups.index)
    latest = order.groupby(groups, sort=False).transform("max")
    return tuple(mask & latest.eq(i) for i, mask in enumerate(masks))
