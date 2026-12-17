"""Minimal Word tables and paragraphs, adapted from the local Fig. 5 document writer."""

from config import KD_OUTPUT_DIR as P
from zipfile import ZipFile, ZIP_DEFLATED
from xml.sax.saxutils import escape

ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
rels = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
relpkg = "http://schemas.openxmlformats.org/package/2006/relationships"

W = 9950
navy = "18344C"
teal = "14736E"
gray = "4C6173"
ink = "203544"


def paragraph(
    s,
    sz=11.5,
    bold=False,
    color=ink,
    after=100,
    before=0,
    line=325,
    align="left",
    page=False,
    serif=False,
):
    t = "Liberation Serif" if serif else "Liberation Sans"
    rr = (
        f'<w:rPr><w:rFonts w:ascii="{t}" w:hAnsi="{t}" w:eastAsia="Noto Sans CJK SC"/>'
        + ("<w:b/>" if bold else "")
        + f'<w:color w:val="{color}"/><w:sz w:val="{int(sz * 2)}"/></w:rPr>'
    )
    pr = (
        ("<w:pageBreakBefore/>" if page else "")
        + f'<w:widowControl w:val="0"/><w:spacing w:before="{before}" w:after="{after}" w:line="{line}" w:lineRule="exact"/><w:jc w:val="{align}"/>'
    )
    return (
        "<w:p><w:pPr>"
        + pr
        + "</w:pPr><w:r>"
        + rr
        + '<w:t xml:space="preserve">'
        + escape(str(s))
        + "</w:t></w:r></w:p>"
    )


class Document:
    def __init__(self, name, cn=False):
        self.name = name
        self.cn = cn
        self.xml = []
        self.md = []
        self.page = 0

    def title(self, hint, s):
        self.xml.append(paragraph(hint, 10, True, teal, after=70, page=self.page > 0, line=290))
        self.xml.append(paragraph(s, 20, True, navy, after=180, line=590))
        self.md += ["# " + s, ""]
        self.page += 1

    def body(self, s):
        self.xml.append(
            paragraph(
                s,
                10.5 if self.cn else 12,
                after=120,
                line=342 if self.cn else 310,
                serif=not self.cn,
            )
        )
        self.md.extend([s, ""])

    def h(self, s):
        self.xml.append(paragraph(s, 12.5, True, teal, after=65, before=120, line=355))
        self.md.extend(["## " + s, ""])

    def note(self, s):
        self.xml.append(
            paragraph(s, 9.5, color=gray, before=60, after=65, line=278 if self.cn else 250)
        )
        self.md.extend([s, ""])

    def tab(self, head, rows, widths, fs=9.5, lh=320):
        sizes = [int(W * x / sum(widths)) for x in widths]
        tbl = (
            f'<w:tbl><w:tblPr><w:tblW w:w="{W}" w:type="dxa"/><w:tblLayout w:type="fixed"/><w:tblCellMar><w:left w:w="45" w:type="dxa"/><w:right w:w="45" w:type="dxa"/></w:tblCellMar></w:tblPr><w:tblGrid>'
            + "".join(f'<w:gridCol w:w="{x}"/>' for x in sizes)
            + "</w:tblGrid>"
        )
        for j, r in enumerate([head] + rows):
            fill = (
                navy
                if j == 0
                else ("DDEFEF" if r[0] in ["A", "B"] else ("EEF4F8" if j % 2 == 0 else "F9FBFD"))
            )
            tbl += "<w:tr><w:trPr><w:cantSplit/></w:trPr>"
            for i, v in enumerate(r):
                tbl += f'<w:tc><w:tcPr><w:tcW w:w="{sizes[i]}" w:type="dxa"/><w:shd w:fill="{fill}"/><w:vAlign w:val="center"/></w:tcPr>'
                tbl += (
                    paragraph(
                        v,
                        fs,
                        j == 0 or i == 0 or r[0] in ["A", "B"],
                        "FFFFFF" if not j else ink,
                        after=25,
                        before=25,
                        line=lh,
                        align="left" if i == 1 and len(str(v)) > 9 else "center",
                    )
                    + "</w:tc>"
                )
            tbl += "</w:tr>"
            self.md.append("| " + " | ".join(str(v).replace("|", "\\|") for v in r) + " |")
            if j == 0:
                self.md.append("|" + "---|" * len(r))
        self.md.append("")
        self.xml.append(tbl + "</w:tbl>")

    def save(self):
        sec = '<w:sectPr><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="920" w:bottom="880" w:left="978" w:right="978" w:header="300" w:footer="330" w:gutter="0"/></w:sectPr>'
        with ZipFile(P / (self.name + ".docx"), "w", ZIP_DEFLATED) as f:
            f.writestr(
                "[Content_Types].xml",
                '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Default Extension="png" ContentType="image/png"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>',
            )
            f.writestr(
                "_rels/.rels",
                f'<Relationships xmlns="{relpkg}"><Relationship Id="rId1" Type="{rels}/officeDocument" Target="word/document.xml"/></Relationships>',
            )
            f.writestr(
                "word/document.xml",
                f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document xmlns:w="{ns}" xmlns:r="{rels}"><w:body>'
                + "".join(self.xml)
                + sec
                + "</w:body></w:document>",
            )
        (P / (self.name + ".md")).write_text("\n".join(self.md) + "\n", encoding="utf8")
