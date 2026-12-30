"""Export the regression input's ancestry and rebuild an offline ETE3 database."""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

DATA = Path(__file__).resolve().parents[1] / "tests" / "test_data"
FILES = ("nodes.dmp", "names.dmp", "merged.dmp")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def requested(path):
    ids = set()
    for n, line in enumerate(path.read_text(encoding="utf8").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split("\t")
        if len(fields) < 5:
            raise ValueError(f"Invalid Kraken row {n}")
        match = re.fullmatch(r"(?:.*\(taxid\s+(\d+)\)|(\d+))", fields[2].strip())
        if not match:
            raise ValueError(f"Invalid prediction on line {n}")
        ids.add(int(match[1] or match[2]))
        ids.update(map(int, re.findall(r"(?:^|\s)(\d+):\d+", fields[4])))
    ids.discard(0)
    if not ids:
        raise ValueError("Empty taxonomy input")
    return ids


def subset(db, ids):
    nodes, aliases, missing = {}, {}, []
    for raw in sorted(ids):
        row = db.execute("SELECT track FROM species WHERE taxid=?", (raw,)).fetchone()
        if row is None:
            alias = db.execute("SELECT taxid_new FROM merged WHERE taxid_old=?", (raw,)).fetchone()
            if not alias:
                missing.append(raw)
                continue
            aliases[raw] = alias[0]
            row = db.execute("SELECT track FROM species WHERE taxid=?", alias).fetchone()
        if not row:
            raise ValueError(f"Broken merged taxid {raw}")
        track = list(map(int, row[0].split(",")))
        if track[0] != aliases.get(raw, raw) or track[-1] != 1:
            raise ValueError(f"Invalid ETE3 lineage for {raw}")
        for i, tid in enumerate(track):
            if tid not in nodes:
                nodes[tid] = db.execute(
                    "SELECT spname, rank, track FROM species WHERE taxid=?", (tid,)
                ).fetchone()
            if not nodes[tid] or nodes[tid][2] != ",".join(map(str, track[i:])):
                raise ValueError(f"Inconsistent ancestry for {tid}")
    if not nodes:
        raise ValueError("No matching taxonomy records")
    return nodes, aliases, missing


def line(*values):
    fields = list(map(str, values))
    if any(re.search(r"[|\t\r\n]", v) for v in fields):
        raise ValueError(f"Invalid taxdump field {fields!r}")
    return "\t|\t".join(fields) + "\t|\n"


def write_fixture(folder, source, kraken):
    ids = requested(kraken)
    with closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        nodes, aliases, missing = subset(db, ids)
    rows = {f: [] for f in FILES}
    for tid, (name, rank, track) in sorted(nodes.items()):
        parent = 1 if tid == 1 else int(track.split(",")[1])
        rows["nodes.dmp"].append(line(tid, parent, rank, "", 0, 0, 1, 0, 0, 0, 0, 0, ""))
        rows["names.dmp"].append(line(tid, name, "", "scientific name"))
    for old, new in sorted(aliases.items()):
        rows["merged.dmp"].append(line(old, new))
    for f in FILES:
        (folder / f).write_bytes("".join(rows[f]).encode())
    meta = dict(format_version=1, requested=len(ids), nodes=len(nodes), merged=len(aliases),
                unresolved=missing, input_sha256=digest(kraken),
                sha256={f: digest(folder / f) for f in FILES})
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2, sort_keys=True)+"\n")
    return nodes, aliases, missing


def build(folder, kraken, output):
    meta = json.loads((folder / "metadata.json").read_text())
    if meta["format_version"] != 1 or digest(kraken) != meta["input_sha256"]:
        raise ValueError("Fixture version or Kraken input changed. Review before refreshing.")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    target = output / "taxa.sqlite"
    if target.exists():
        raise FileExistsError(target)
    # ETE3 writes intermediate files into its working directory.
    with TemporaryDirectory() as work:
        archive = Path(work) / "local.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            for f in FILES:
                if digest(folder / f) != meta["sha256"][f]:
                    raise ValueError(f"Frozen file changed: {f}")
                tar.add(folder / f, arcname=f)
        subprocess.run([sys.executable, "-c",
            "import sys; from ete3 import NCBITaxa; "
            "NCBITaxa(dbfile=sys.argv[1], taxdump_file=sys.argv[2], update=False).db.close()",
            str(target), str(archive)], cwd=work, check=True)
    with closing(sqlite3.connect(target)) as db:
        result = subset(db, requested(kraken))
    if (len(result[0]), len(result[1]), result[2]) != (
            meta["nodes"], meta["merged"], meta["unresolved"]):
        raise ValueError("Rebuilt taxonomy differs from metadata")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--source", type=Path, help="Validated ETE3 taxa.sqlite file")
    action.add_argument("--build", type=Path, help="Build offline into a fresh database directory")
    parser.add_argument("--fixture", type=Path, default=DATA / "taxonomy")
    parser.add_argument("--input", type=Path, default=DATA / "test_kraken.txt")
    args = parser.parse_args()
    if args.build:
        build(args.fixture, args.input, args.build)
        return
    if args.fixture.exists():
        parser.error("Fixture already exists. Use --fixture with a new directory for review.")
    args.fixture.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.fixture.parent) as tmp:
        staged = Path(tmp) / "taxonomy"
        staged.mkdir()
        original = write_fixture(staged, args.source, args.input)
        rebuilt = build(staged, args.input, Path(tmp) / "roundtrip")
        if original != rebuilt:
            raise ValueError("Round trip changed names, ranks, lineages or merged IDs")
        staged.rename(args.fixture)
        print((args.fixture / "metadata.json").read_text())


if __name__ == "__main__":
    main()
