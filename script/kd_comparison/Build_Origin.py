"""Run in a fresh licensed Windows OriginPro session. Use --verify on any OS.
Original project is only read, output is versioned and its data are reopened and checked.
"""

import csv, json, hashlib, math, sys, shutil
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parent
if not (ROOT / "panels").is_dir():
    ROOT = ROOT.parents[1] / "experiments/kd_comparison/Origin"
TEMPLATE = ROOT / "template/SafetyScore_18.opju"
BOOKS = ["ScLlama1", "ScLlama2", "ScMistral", "ScAlpaca"]


def read(file):
    with file.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.reader(f))


def check(path):
    cfg = json.loads((path / "graph.json").read_text(encoding="utf-8"))
    assert [v["book"] for v in cfg["panels"]] == BOOKS
    c = read(path / "SafetyScore_18.csv")
    assert c[0] == read(ROOT / "template/SafetyScore_18.csv")[0] and len(c) == 197
    tab = {}
    for i, name in enumerate(BOOKS):
        rows = read(path / (name + ".csv"))
        tab[name] = rows
        assert len(rows) == 8 and all(len(r) == 31 for r in rows)
        for j, row in enumerate(rows[1:]):
            assert int(row[0]) == j + 1 and int(row[29]) == int(row[30]) == cfg["ticks"][j]
            for k in range(7):
                model, method, ep, *vals = c[1 + i * 49 + 7 * k + j]
                assert (
                    model == cfg["panels"][i]["name"]
                    and method == cfg["methods"][k]
                    and int(ep) == cfg["ticks"][j]
                )
                mu, hw, lo, hi = map(float, vals)
                assert hw >= 0 and mu - hw == lo and mu + hw == hi
                assert [mu, hw, hi, lo] == [
                    float(row[h]) for h in (1 + k, 8 + k, 15 + 2 * k, 16 + 2 * k)
                ]
    return cfg, tab


def verify_book(ws, rows):
    cols = [ws.to_list(i) for i in range(31)]
    for j, r in enumerate(rows[1:]):
        for i in list(range(15)) + [29, 30]:
            assert math.isclose(float(cols[i][j]), float(r[i]), abs_tol=1e-8)
        for i in range(15, 29, 2):
            got = sorted([float(cols[i][j]), float(cols[i + 1][j])])
            want = sorted(map(float, r[i : i + 2]))
            assert all(math.isclose(a, b, abs_tol=1e-7) for a, b in zip(got, want)), (
                i,
                j,
                got,
                want,
            )


def convert(op, folder, out):
    cfg, tabs = check(folder)
    dest = out / (folder.name + ".opju")
    assert not dest.exists()
    work = out / ("source_" + folder.name + ".opju")
    shutil.copyfile(TEMPLATE, work)
    if not op.open(str(work), asksave=True):
        raise ValueError("Could not open working copy")
    for name, rows in tabs.items():
        book = op.find_book("w", name)
        sheet = book[0]
        book.comments = "Frozen encoders. Mean and 3 sample SD. Epochs 1, 2, 3, 4, 6, 8, 10."
        # Keep P:AC and their original fill bindings and calculation formulae.
        for j in list(range(15)) + [29, 30]:
            col = [row[j] if j == 30 else float(row[j]) for row in rows[1:]]
            sheet.from_list(j, col, lname=rows[0][j])
    arr = op.find_book("w", "ScArrows")
    if arr:
        arr[0].clear()
    # Avoid displaying the unrelated ACL caption in the working copy.
    cap = op.find_graph("Safety18Cap")
    if cap:
        cap.destroy()
    page = op.find_graph("Safety18")
    page.activate()
    page.lname = cfg["header"] + "   " + cfg["ylabel"]
    for i, c in enumerate(cfg["panels"]):
        layer = page[i]
        layer.set_xlim(0.7, 7.3, 1)
        a, b = c["limits"]
        layer.set_ylim(a, b, (b - a) / 5)
        layer.lt_exec("layer.x.firstTick=1;")
        layer.axis("x").title = "Projection epoch" if i >= 2 else ""
        layer.axis("y").title = cfg["ylabel"] if i % 2 == 0 else ""
        found = False
        for key in ["Legend", "legend", "Title", "TITLE", "LayerTitle", "Text"] + [
            "Text" + str(j) for j in range(1, 24)
        ]:
            item = layer.label(key)
            if not item:
                continue
            txt = item.text
            if key.lower() == "legend":
                item.text = "   ".join(
                    "\\l(" + str(15 + j) + ") " + name.replace("-", "‑")
                    for j, name in enumerate(cfg["methods"])
                )
            elif any(t in txt.lower() for t in ["llama", "mistral", "alpaca"]):
                item.text = c["name"]
                found = True
            elif any(t in txt.lower() for t in ["alignment", "different", "safety score", "zhou"]):
                item.text = ""
        if not found:
            layer.lt_exec('label -p 50 -4 "' + c["name"] + '";')
    op.lt_exec("run -p au;")
    if not op.save(str(dest)):
        raise RuntimeError("Origin could not save " + str(dest))
    if not op.open(str(dest), asksave=True):
        raise RuntimeError("Origin could not reopen " + str(dest))
    for name, rows in tabs.items():
        verify_book(op.find_book("w", name)[0], rows)
    page = op.find_graph("Safety18")
    page.activate()
    page.save_fig(str(dest.with_suffix(".png")), width=2400)
    print("Reopened, table and error-band checks passed", dest)


def main():
    assert (
        hashlib.sha256(TEMPLATE.read_bytes()).hexdigest()
        == "caf2bc3ecdd2266ed4ffe23fe8083801bb49bd3cdde634ea88f3499a765ad1a9"
    )
    files = sorted(p for p in (ROOT / "panels").iterdir() if (p / "graph.json").is_file())
    for folder in files:
        check(folder)
    print("Checked", len(files), "four-panel CSV sets")
    if "--verify" in sys.argv:
        return
    import originpro as op

    sel = [
        p
        for p in files
        if "--all" in sys.argv
        or p.name in sys.argv
        or (not any(u.name in sys.argv for u in files) and "_macro_" in p.name)
    ]
    out = ROOT / ("Native_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    out.mkdir()
    for folder in sel:
        convert(op, folder, out)


if __name__ == "__main__":
    main()
