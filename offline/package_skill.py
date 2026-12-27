"""Keep the air-gapped handoff self-contained and in sync with u1-design."""
import argparse
import hashlib
import io
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parent
GUIDE = ROOT.parent / ".agents/skills/u1-design/humanoid.md"
SKILL = "u1-design-offline/SKILL.md"
PROMPT = "u1-design-offline.txt"
ARCHIVE = "u1-design-offline.zip"
BEGIN = "<!-- Begin shared figure workflow -->"
END = "<!-- End shared figure workflow -->"


def files():
    source = (ROOT / SKILL).read_text(encoding="utf-8")
    if source.count(BEGIN) != 1 or source.count(END) != 1 or source.index(BEGIN) > source.index(END):
        raise ValueError("Expected one marked figure workflow in the offline skill")
    before = source.split(BEGIN)[0]
    after = source.split(END)[1]
    guide = GUIDE.read_text(encoding="utf-8").strip()
    if not guide:
        raise ValueError("Empty humanoid guide")
    skill = before + BEGIN + "\n" + guide + "\n" + END + after
    prompt = before.split("\n---\n", 1)[1].lstrip() + guide + after
    return {SKILL: skill.encode(), PROMPT: prompt.encode()}


def checksums(bundle, members):
    items = {ARCHIVE: bundle, **members}
    return "".join(f"{hashlib.sha256(data).hexdigest()}  {name}\n"
                   for name, data in items.items()).encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    members = files()
    if not args.check:
        stream = io.BytesIO()
        with ZipFile(stream, "w") as archive:
            for name, data in members.items():
                info = ZipInfo(name)
                info.external_attr = 0o100644 << 16
                archive.writestr(info, data, compress_type=ZIP_DEFLATED)
        bundle = stream.getvalue()
        for name, data in {**members, ARCHIVE: bundle, "SHA256SUMS": checksums(bundle, members)}.items():
            (ROOT / name).write_bytes(data)

    bundle = (ROOT / ARCHIVE).read_bytes()
    with ZipFile(io.BytesIO(bundle)) as archive:
        if archive.namelist() != list(members):
            raise SystemExit("Unexpected offline archive contents. Run make offline-skill.")
        for name, data in members.items():
            if (ROOT / name).read_bytes() != data or archive.read(name) != data:
                raise SystemExit(f"Outdated {name}. Run make offline-skill.")
    if (ROOT / "SHA256SUMS").read_bytes() != checksums(bundle, members):
        raise SystemExit("Offline checksums differ. Run make offline-skill.")
    print("Verified offline skill, standalone prompt, ZIP contents and checksums.")


if __name__ == "__main__":
    main()
