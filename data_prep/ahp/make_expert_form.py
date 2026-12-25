"""Create AHP_Expert_Form.xlsx: the questionnaire you send to experts (21 pairwise comparisons).

    python data_prep/make_expert_form.py
"""
import itertools
import os
import sys

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
from solarsiteai.methodology.ahp import CRITERIA_LABELS

FONT = "Arial"
HEAD_ROW, FIRST_ROW = 7, 8
GLOSSARY = {
    "ghi": "Average yearly sunlight on the ground. More sunlight means more electricity.",
    "slope": "Steepness of the land. Steep land is costly and risky to build on.",
    "dist_grid": "Distance to the nearest power line or substation. Far sites cost more to connect.",
    "dist_road": "Distance to the nearest main road. Far sites are harder to reach and build.",
    "income": "How economically active the area is (night-time lights are used as a proxy).",
    "ndvi": "Greenness of the land. Dense vegetation means clearing and shading problems.",
    "temp": "Average air temperature. Hot panels lose efficiency.",
}
SCALE = [(1, "Equally important"), (3, "Moderately more important"), (5, "Strongly more important"),
         (7, "Very strongly more important"), (9, "Extremely more important"), ("2, 4, 6, 8", "Values in between")]

thin = Side(style="thin", color="BFBFBF")
box = Border(left=thin, right=thin, top=thin, bottom=thin)
yellow = PatternFill("solid", fgColor="FFF2CC")
navy = PatternFill("solid", fgColor="1F3864")
wrap = Alignment(wrap_text=True, vertical="center")


def cell(ws, ref, value, bold=False, color="000000", fill=None, border=False, align=wrap, size=11):
    c = ws[ref]
    c.value, c.font, c.alignment = value, Font(name=FONT, bold=bold, color=color, size=size), align
    if fill:
        c.fill = fill
    if border:
        c.border = box
    return c


def build(path):
    wb = Workbook()

    # ---------------- Instructions
    ws = wb.active
    ws.title = "Instructions"
    ws.sheet_view.showGridLines = False
    ws.column_dimensions["A"].width = 3
    ws.column_dimensions["B"].width = 44
    ws.column_dimensions["C"].width = 80
    cell(ws, "B1", "Solar farm site selection: expert judgment form", bold=True, size=16, color="1F3864")
    cell(ws, "B2", "We are choosing the weights for seven factors that decide where a solar farm should be built. "
                   "Your judgments decide how important each factor is. It takes about 10 minutes.")
    ws.merge_cells("B2:C2"); ws.row_dimensions[2].height = 32
    cell(ws, "B4", "How to fill in", bold=True, size=13)
    steps = ["1. Open the sheet 'Judgments' and enter your name, role and date (yellow cells).",
             "2. For each of the 21 pairs, choose which factor is MORE important for a good solar site: A, B, or Equal.",
             "3. If one factor is more important, choose how much more, from 1 to 9 (see the scale below). Skip this if you chose Equal.",
             "4. Save the file and send it back. Please do not change the factor names or the order."]
    for i, t in enumerate(steps):
        cell(ws, f"B{5+i}", t); ws.merge_cells(f"B{5+i}:C{5+i}")
    cell(ws, "B10", "Importance scale", bold=True, size=13)
    for i, (n, t) in enumerate(SCALE):
        cell(ws, f"B{11+i}", n, bold=True, border=True, align=Alignment(horizontal="center", vertical="center"))
        cell(ws, f"C{11+i}", t, border=True)
    cell(ws, "B18", "The factors", bold=True, size=13)
    for i, (code, label) in enumerate(CRITERIA_LABELS.items()):
        cell(ws, f"B{19+i}", label, bold=True, border=True)
        cell(ws, f"C{19+i}", GLOSSARY[code], border=True)
        ws.row_dimensions[19 + i].height = 30
    cell(ws, "B27", "Example", bold=True, size=13)
    cell(ws, "B28", "Pair: Solar radiation vs Terrain slope. You think sunlight matters moderately more than slope.")
    ws.merge_cells("B28:C28")
    cell(ws, "B29", "You choose: More important = A, How much more = 3", bold=True); ws.merge_cells("B29:C29")
    cell(ws, "B31", "Legend", bold=True, size=13)
    cell(ws, "B32", "Yellow cells", fill=yellow, border=True, bold=True)
    cell(ws, "C32", "You fill these in. Everything else is fixed.", border=True)

    # ---------------- Judgments
    js = wb.create_sheet("Judgments")
    js.sheet_view.showGridLines = False
    for col, w in zip("ABCDEFG", (5, 42, 42, 18, 18, 36, 16)):
        js.column_dimensions[col].width = w
    cell(js, "A1", "Pairwise comparison of factors", bold=True, size=16, color="1F3864")
    for r, label in ((3, "Expert name"), (4, "Role / expertise"), (5, "Date")):
        cell(js, f"B{r}", label, bold=True)
        cell(js, f"C{r}", None, fill=yellow, border=True)
    cell(js, "E3", "Pairs completed", bold=True)
    last = FIRST_ROW + 20
    cell(js, "F3", f'=COUNTIF(G{FIRST_ROW}:G{last},"OK")&" of 21"', bold=True)
    for col, h in zip("ABCDEFG", ("#", "Factor A", "Factor B", "More important", "How much more (1-9)", "Comment (optional)", "Check")):
        cell(js, f"{col}{HEAD_ROW}", h, bold=True, color="FFFFFF", fill=navy, border=True,
             align=Alignment(horizontal="center", vertical="center", wrap_text=True))
    labels = list(CRITERIA_LABELS.values())
    for k, (a, b) in enumerate(itertools.combinations(labels, 2)):
        r = FIRST_ROW + k
        cell(js, f"A{r}", k + 1, border=True, align=Alignment(horizontal="center", vertical="center"))
        cell(js, f"B{r}", a, border=True)
        cell(js, f"C{r}", b, border=True)
        for col in "DEF":
            cell(js, f"{col}{r}", None, fill=yellow, border=True, align=Alignment(horizontal="center", vertical="center", wrap_text=True))
        cell(js, f"G{r}", f'=IF(D{r}="","Missing",IF(D{r}="Equal","OK",IF(E{r}="","Choose how much","OK")))',
             border=True, align=Alignment(horizontal="center", vertical="center"))
        js.row_dimensions[r].height = 24
    dv1 = DataValidation(type="list", formula1='"A,B,Equal"', allow_blank=True, showErrorMessage=True,
                         errorTitle="Choose A, B or Equal", error="Please pick one of: A, B, Equal")
    dv2 = DataValidation(type="list", formula1='"1,2,3,4,5,6,7,8,9"', allow_blank=True, showErrorMessage=True,
                         errorTitle="Choose 1 to 9", error="Please pick a whole number from 1 to 9")
    js.add_data_validation(dv1); js.add_data_validation(dv2)
    dv1.add(f"D{FIRST_ROW}:D{last}"); dv2.add(f"E{FIRST_ROW}:E{last}")
    js.freeze_panes = f"A{FIRST_ROW}"
    wb.save(path)


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "AHP_Expert_Form.xlsx")
    build(out)
    print(f"Saved {out}")
