import argparse
import difflib
import re
import shutil
from pathlib import Path

NEW = {"fit_kmin": "0.01", "fit_kmax": "0.3", "hartlap": "true"}
OUT_OLD = "output/"
OUT_NEW = "output/v2/"
KEY_RE = re.compile(r"^([A-Za-z_]\w*)\s*:")
OUTPUT_BASE_RE = re.compile(r'^output_base:\s*"?([^"#]*?)"?\s*(#.*)?$')


def update(text: str) -> str:
    out, seen = [], set()
    for line in text.splitlines():
        m = KEY_RE.match(line)
        key = m.group(1) if m else None

        if key == "kmax":                       # old key -> new key
            key = "fit_kmax"
            line = f"fit_kmax: {NEW['fit_kmax']}"
        elif key in NEW:
            line = f"{key}: {NEW[key]}"
        elif key == "output_base":
            mb = OUTPUT_BASE_RE.match(line)
            if mb is None:
                raise ValueError(f"cannot parse: {line}")
            base = mb.group(1).strip()
            if not base.startswith(OUT_NEW):
                if base.startswith(OUT_OLD):
                    base = base[len(OUT_OLD):]
                base = OUT_NEW + base
            tag = "_k" + NEW["fit_kmax"].replace(".", "")
            if re.search(r"_k0\d+", base):
                base = re.sub(r"_k0\d+", tag, base)
            else:
                base = re.sub(r"(_Q\d+_\d+)", r"\1" + tag, base, count=1)
            if tag not in base:
                raise ValueError(f"could not insert {tag} into {base}")
            line = f'output_base: "{base}"'

        if key:
            seen.add(key)
        out.append(line)

    missing = [f"{k}: {v}" for k, v in NEW.items() if k not in seen]
    if missing:
        out += ["", "# fit range: Beutler & McDonald (2021, App. A)"] + missing
    return "\n".join(out) + "\n"


def output_dir(text: str):
    for line in text.splitlines():
        mb = OUTPUT_BASE_RE.match(line)
        if mb:
            return Path(mb.group(1).strip()).parent
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", default="configs")
    ap.add_argument("--apply", action="store_true", help="write the changes")
    args = ap.parse_args()

    files = sorted(Path(args.configs).glob("Q*.yaml"))
    dirs, changed = set(), 0
    for f in files:
        old = f.read_text()
        new = update(old)
        d = output_dir(new)
        if d is not None:
            dirs.add(d)
        if new == old:
            continue
        changed += 1
        if args.apply:
            shutil.copy(f, f.with_name(f.name + ".bak"))
            f.write_text(new)
            print(f"updated {f}")
        else:
            print("".join(difflib.unified_diff(
                old.splitlines(keepends=True), new.splitlines(keepends=True),
                fromfile=str(f), tofile=str(f) + " (new)")))

    print(f"{changed} of {len(files)} files {'updated' if args.apply else 'would change'}")
    if args.apply:
        for d in sorted(dirs):
            d.mkdir(parents=True, exist_ok=True)
        print(f"output directories ready: {len(dirs)}")


if __name__ == "__main__":
    main()