from zipfile import ZipFile, ZIP_DEFLATED
from xml.sax.saxutils import escape
from settings import OUTPUT_DIR

N = "122C40"
J = "176966"
B = "DCE9F6"
E = "E3F1ED"
K = "45596B"
O = "924422"
ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def fmt(x):
    return f"{x:.4f}"


def signed(x):
    return f"{x:+.4f}".replace("-", "−")


def vec(r, keys):
    return [fmt(r[k]) for k in keys.split()]


def row(d, **conditions):
    for k, v in conditions.items():
        d = d[d[k] == v]
    assert len(d) == 1, conditions
    return d.iloc[0]


def p(
    s,
    sz=11,
    col=N,
    bold=False,
    align="left",
    line=308,
    before=0,
    after=0,
    br=False,
    font="Liberation Sans",
):
    props = f'<w:jc w:val="{align}"/><w:spacing w:before="{before}" w:after="{after}" w:line="{line}" w:lineRule="exact"/><w:widowControl w:val="0"/>'
    if br:
        props += "<w:pageBreakBefore/>"
    a = f'<w:rFonts w:ascii="{font}" w:hAnsi="{font}" w:eastAsia="Noto Sans CJK SC"/><w:sz w:val="{int(2 * sz)}"/><w:color w:val="{col}"/>'
    return (
        "<w:p><w:pPr>"
        + props
        + "</w:pPr><w:r><w:rPr>"
        + a
        + ("<w:b/>" if bold else "")
        + '</w:rPr><w:t xml:space="preserve">'
        + escape(str(s))
        + "</w:t></w:r></w:p>"
    )


def write(name, parts, portrait=False):
    sec = (
        '<w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="810" w:bottom="660" w:left="965" w:right="965"/>'
        if portrait
        else '<w:pgSz w:w="19560" w:h="14320" w:orient="landscape"/><w:pgMar w:top="710" w:bottom="550" w:left="780" w:right="780"/>'
    )
    with ZipFile(OUTPUT_DIR / (name + ".docx"), "w", ZIP_DEFLATED) as f:
        f.writestr(
            "[Content_Types].xml",
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>',
        )
        f.writestr(
            "_rels/.rels",
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>',
        )
        f.writestr(
            "word/document.xml",
            '<?xml version="1.0" encoding="UTF-8"?><w:document xmlns:w="'
            + ns
            + '"><w:body>'
            + "".join(parts)
            + "<w:sectPr>"
            + sec
            + "</w:sectPr></w:body></w:document>",
        )


def tab(headers, rows, wide, fs=10, lh=330, tint=(), div=0, mono=()):
    widths = [int(x * 18000 / sum(wide)) for x in wide]
    widths[-1] += 18000 - sum(widths)
    s = (
        '<w:tbl><w:tblPr><w:tblW w:w="18000" w:type="dxa"/><w:tblLayout w:type="fixed"/><w:tblCellMar><w:left w:w="62" w:type="dxa"/><w:right w:w="62" w:type="dxa"/></w:tblCellMar></w:tblPr><w:tblGrid>'
        + "".join(f'<w:gridCol w:w="{x}"/>' for x in widths)
        + "</w:tblGrid>"
    )
    for j, a in enumerate([headers] + rows):
        assert len(a) == len(wide)
        s += "<w:tr><w:trPr><w:cantSplit/></w:trPr>"
        for i, v in enumerate(a):
            color = "FFFFFF" if not j else (J if i in tint else N)
            fill = (
                (J if i in tint else N)
                if not j
                else (
                    ("DDF0EC" if j % 2 else "EAF6F3")
                    if i in tint
                    else ("EDF3F7" if j % 2 else "FAFBFD")
                )
            )
            bd = (
                '<w:tcBorders><w:bottom w:val="single" w:color="93A9B6" w:sz="5"/></w:tcBorders>'
                if div and j and j % div == 0
                else ""
            )
            s += f'<w:tc><w:tcPr><w:tcW w:w="{widths[i]}" w:type="dxa"/>{bd}<w:shd w:fill="{fill}"/><w:vAlign w:val="center"/></w:tcPr>'
            s += (
                p(
                    v,
                    fs if j else min(fs, 10),
                    color,
                    (not j or i in tint or i == 0),
                    "left" if i in mono else "center",
                    lh + (25 if not j else 0),
                )
                + "</w:tc>"
            )
        s += "</w:tr>"
    return s + "</w:tbl>"


def body(s):
    return p(s, 12, N, line=330, after=108, font="Liberation Serif")


def note(s):
    return p(s, 10.5, K, line=293, before=78)


def sub(s):
    return p(s, 13, J, True, line=365, before=143, after=84)
