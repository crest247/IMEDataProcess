from pathlib import Path

B = Path(__file__).resolve().parent
BASE = B.parents[2] / "source" / "McBopomofo" / "BPMFBase.txt"
MAPPINGS = B.parents[2] / "source" / "McBopomofo" / "BPMFMappings.txt"
OUTPUT = B / "output" / "mc_bpmf.txt"

TONES = {"ˊ": "2", "ˇ": "3", "ˋ": "4", "˙": "5"}


def tone_to_digit(reading):
    if reading[-1] in TONES:
        return reading[:-1] + TONES[reading[-1]]
    return reading + "1"


def main():
    base = []
    for line in BASE.read_text(encoding="utf-8").splitlines():
        char, reading = line.split(" ")[:2]
        if char != reading:
            base.append(f"{char} {tone_to_digit(reading)}")
    seen = {tuple(line.split(" ")) for line in base}


    new = {}
    for line in MAPPINGS.read_text(encoding="utf-8").splitlines():
        word, *readings = line.split(" ")
        word = word.replace("○", "〇")
        for char, reading in zip(word, readings, strict=True):
            reading = tone_to_digit(reading)
            if (char, reading) not in seen:
                seen.add((char, reading))
                new.setdefault(reading, []).append(char)


    last = {line.split(" ")[1]: i for i, line in enumerate(base)}

    out = []
    for i, line in enumerate(base):
        out.append(line)
        reading = line.split(" ")[1]
        if last[reading] == i:
            out.extend(f"{char} {reading}" for char in new.pop(reading, []))


    for reading, chars in new.items():
        out.extend(f"{char} {reading}" for char in chars)

    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text("".join(f"{line}\n" for line in out), encoding="utf-8", newline="\n")
    print(f"Base {len(base)} 行，新增 {len(out) - len(base)} 行，共 {len(out)} 行 -> {OUTPUT}")


if __name__ == "__main__":
    main()
