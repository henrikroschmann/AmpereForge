#!/usr/bin/env python3
"""Read-only, content-redacted observer of vLLM 0.33 KV event batches.

Requires optional pyzmq and msgspec for the CLI. No block identities, prompt
tokens, session identifiers, salts, or raw events are persisted or printed.
Counts are activity, NOT a residency map or physical block allocation count.
"""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import stat
import time


class EventCounter:
    def __init__(self):
        self.last_seq = None
        self.first_seq = None
        self.gaps = 0
        self.out_of_order = 0
        self.malformed = 0
        self.batches = 0
        self.counts = Counter()

    def observe(self, seq, batch):
        if type(seq) is not int or seq < 0:
            self.malformed += 1
            return
        if self.first_seq is None:
            self.first_seq = seq
        if self.last_seq is not None:
            if seq <= self.last_seq:
                self.out_of_order += 1
                return
            self.gaps += max(0, seq - self.last_seq - 1)
        self.last_seq = seq
        # msgspec array-like KVEventBatch: timestamp, events, optional DP rank.
        if (not isinstance(batch, list) or len(batch) not in (2, 3)
                or not isinstance(batch[1], list)
                or (len(batch) == 3 and batch[2] not in (0, None))):
            self.malformed += 1
            return
        self.batches += 1
        for event in batch[1]:
            if not isinstance(event, dict):
                self.malformed += 1
                continue
            kind = event.get("type")
            if kind == "AllBlocksCleared":
                self.counts[("clear", "unknown", "unknown")] += 1
                continue
            if kind not in ("BlockStored", "BlockRemoved"):
                self.malformed += 1
                continue
            hashes = event.get("block_hashes")
            if not isinstance(hashes, list):
                self.malformed += 1
                continue
            medium = event.get("medium")
            if medium not in ("GPU", "CPU", "STORAGE"):
                medium = "unknown"
            group = event.get("group_idx")
            group = str(group) if type(group) is int and 0 <= group < 128 else "unknown"
            # Store events can be reports of reuse. Counts are hash references
            # in event messages, not unique blocks or refcount information.
            self.counts[(kind, medium, group)] += len(hashes)

    def report(self):
        return {"schema": 1, "kind": "observed-kv-event-activity",
                "first_sequence": self.first_seq, "last_sequence": self.last_seq,
                "batches": self.batches, "missing_batches_between_observations": self.gaps,
                "out_of_order_batches": self.out_of_order, "malformed_records": self.malformed,
                "observed_sequence_contiguous": bool(self.batches) and not
                    (self.gaps or self.out_of_order or self.malformed),
                "counts": [{"event": kind, "medium": medium, "group": group,
                            "reported_hash_references": count}
                           for (kind, medium, group), count in sorted(self.counts.items())],
                "residency_known": False}


def private_socket(path):
    if not path.is_absolute():
        raise ValueError("socket path must be absolute")
    parent = path.parent
    if parent.resolve() != parent:
        raise ValueError("socket directory cannot contain symlinks or traversal")
    info = parent.stat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("socket parent must be owned by this user and mode 0700")
    info = path.lstat()
    if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.getuid():
        raise ValueError("expected a local socket owned by this user")
    return "ipc://" + str(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=120)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or not 1 <= args.seconds <= 86400:
        parser.error("seconds must be 1..86400")
    endpoint = private_socket(args.socket)
    import msgspec
    import zmq

    counter = EventCounter()
    context = zmq.Context()
    sock = context.socket(zmq.SUB)
    sock.setsockopt(zmq.LINGER, 0)
    sock.setsockopt(zmq.RCVHWM, 128)
    sock.setsockopt(zmq.MAXMSGSIZE, 16 * 1024 * 1024)
    sock.setsockopt(zmq.SUBSCRIBE, b"")
    sock.connect(endpoint)
    deadline = time.monotonic() + args.seconds
    try:
        while time.monotonic() < deadline:
            if not sock.poll(max(0, min(250, int((deadline - time.monotonic()) * 1000)))):
                continue
            parts = sock.recv_multipart()
            if len(parts) != 3 or len(parts[1]) != 8 or len(parts[2]) > 16 * 1024 * 1024:
                counter.malformed += 1
                continue
            try:
                counter.observe(int.from_bytes(parts[1], "big"),
                                msgspec.msgpack.decode(parts[2]))
            except (ValueError, TypeError, RecursionError):
                counter.malformed += 1
            finally:
                del parts
    except KeyboardInterrupt:
        pass
    finally:
        sock.close()
        context.term()
    report = counter.report()
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
        file.write("\n")
    print(json.dumps(report, indent=2))
    return 0 if report["observed_sequence_contiguous"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
