import os
for split in ("train", "val"):
    total = 0
    print(split)
    for c in sorted(os.listdir(split)):
        n = sum(len(f) for _, _, f in os.walk(os.path.join(split, c)))
        total += n
        print(f"  {c}: {n}")
    print(f"  TOTAL: {total}\n")