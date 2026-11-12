import json, sys
S, OUT = sys.argv[1], sys.argv[2]
R = {n: {tuple(k.split("|")): v for k, v in r.items()} for n, r in json.load(open(f"{S}/tables_out.json")).items()}
P = {tuple(k.split("|")): v for k, v in json.load(open(f"{S}/pairs_out.json")).items()}
VAL = {"A": 5.938, "B": 5.577, "test1": 5.665, "test2": 5.569, "1": 6.098, "2": 5.765, "2a": 5.664,
       "3": 5.768, "3a": 5.649, "4": 5.825, "5": 5.758, "5a": 5.601}
PARAMS = {"A": "36{,}248{,}584", "B": "36{,}250{,}624", "test1": "36{,}248{,}584", "test2": "36{,}250{,}624",
          "1": "36{,}248{,}596", "2": "36{,}251{,}148", "2a": "36{,}251{,}148", "3": "36{,}251{,}148",
          "3a": "36{,}251{,}148", "4": "36{,}251{,}664", "5": "36{,}249{,}024", "5a": "36{,}249{,}024"}
SYM = {"A": r"$B_\text{init,1}$", "B": r"$E_\text{init,1}$", "test1": r"$B_\text{init,2}$", "test2": r"$E_\text{init,2}$",
       "1": r"$B_\text{rev,1}$", "2": r"$B_\text{rev,2}$", "2a": r"$B_\text{rev,2a}$", "3": r"$B_\text{rev,3}$",
       "3a": r"$B_\text{rev,3a}$", "4": r"$E_\text{rev,1}$", "5": r"$E_\text{rev,2}$", "5a": r"$E_\text{rev,2a}$"}
DESC = {"A": ("Full attention, edges ignored", "full"), "B": ("TransformerConv along edges", "full"),
        "test1": ("Full attention, edges ignored", "command phrases"), "test2": ("TransformerConv along edges", "commands"),
        "1": ("GPS, patches only (no Qwen)", "none"), "2": ("GPS, node + edge tokens", "full"),
        "2a": ("GPS, node + edge tokens", "commands"), "3": ("GPS, node + edge tokens", "full, merged phrases"),
        "3a": ("GPS, node + edge tokens", "command phrases"), "4": ("GPS, JSON document tokens", "full (JSON)"),
        "5": ("GPS + GINE, encodings, biases", "full"), "5a": ("GPS + GINE, encodings, biases", "commands")}
EXP = {"A": "A", "B": "B", "test1": "test 1", "test2": "test 2", "1": "1", "2": "2", "2a": "2a", "3": "3",
       "3a": "3a", "4": "4", "5": "5", "5a": "5a"}

def cell(name, task, cap):
    k, n, lo, hi = R[name][(task, cap)]
    return rf"\begin{{tabular}}[t]{{@{{}}c@{{}}}}{k}/{n}\\{{\scriptsize[{lo:.2f}, {hi:.2f}]}}\end{{tabular}}"

def p(x):
    s = "1.00" if x >= 0.995 else (f"{x:.3f}" if x < 0.01 else f"{x:.2f}")
    return rf"\textbf{{{s}}}" if x < 0.05 else s

def pcell(a, b, key):
    oa, ob, both, pv = P[(a, b)][key]
    return rf"{oa}/{ob}, {p(pv)}"

def results_table(names, label, caption, crafting=False):
    cols = "ll" + "cccccc" + ("c" if crafting else "")
    head1 = r"& & \multicolumn{3}{c}{Within 600 ticks (30 s)} & \multicolumn{3}{c}{Within 300 ticks (published cap)}" + (r" & Crafting" if crafting else "") + r" \\"
    head2 = r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}" + "\n" + r"Arm & Exp. & Sheep & Zombie & Both & Sheep & Zombie & Both" + (r" & table" if crafting else "") + r" \\"
    rows = []
    for nme in names:
        craft = ""
        if crafting:
            craft = " & " + (cell(nme, "crafting_table", "None") if ("crafting_table", "None") in R[nme] else "---")
        rows.append(rf"{SYM[nme]} & {EXP[nme]} & {cell(nme,'sheep','None')} & {cell(nme,'zombie','None')} & {cell(nme,'both','None')} & {cell(nme,'sheep','300')} & {cell(nme,'zombie','300')} & {cell(nme,'both','300')}{craft} \\[2pt]")
    return "\n".join([
        r"\begin{table}[htbp]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
        rf"\caption{{{caption}}}", rf"\label{{{label}}}",
        rf"\begin{{tabular}}{{{cols}}}", r"\toprule", head1, head2, r"\midrule", *rows, r"\bottomrule",
        r"\end{tabular}", r"\end{table}", ""])

def pairs_table(pairs, label, caption, groups=None):
    head = (r"& \multicolumn{3}{c}{Within 600 ticks} & \multicolumn{3}{c}{Within 300 ticks} \\" "\n"
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}" "\n"
            r"Comparison (first / second) & Sheep & Zombie & Both & Sheep & Zombie & Both \\")
    rows = []
    for item in pairs:
        if isinstance(item, str):
            rule = r"\midrule " if rows else ""
            rows.append(rule + rf"\multicolumn{{7}}{{l}}{{\emph{{{item}}}}} \\"); continue
        a, b = item
        rows.append(rf"{SYM[a]} vs {SYM[b]} & {pcell(a,b,'sheep@None')} & {pcell(a,b,'zombie@None')} & {pcell(a,b,'both@None')} & {pcell(a,b,'sheep@300')} & {pcell(a,b,'zombie@300')} & {pcell(a,b,'both@300')} \\")
    return "\n".join([
        r"\begin{table}[htbp]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
        rf"\caption{{{caption}}}", rf"\label{{{label}}}",
        r"\begin{tabular}{lllllll}", r"\toprule", head, r"\midrule", *rows, r"\bottomrule",
        r"\end{tabular}", r"\end{table}", ""])

def matrix(names, label, caption):
    rows = []
    for i, a in enumerate(names):
        cells = []
        for j, b in enumerate(names):
            if j <= i: cells.append("")
            else:
                oa, ob, both, pv = P[(a, b)]["both@None"]
                cells.append(rf"{oa}/{ob} ({p(pv)})")
        rows.append(SYM[a] + " & " + " & ".join(cells[1:]) + r" \\")
    return "\n".join([
        r"\begin{table}[htbp]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3pt}",
        rf"\caption{{{caption}}}", rf"\label{{{label}}}",
        r"\begin{tabular}{l" + "l" * (len(names) - 1) + "}", r"\toprule",
        " & " + " & ".join(SYM[b] for b in names[1:]) + r" \\", r"\midrule", *rows[:-1], r"\bottomrule",
        r"\end{tabular}", r"\end{table}", ""])

note_succ = (r"Successes out of 30 trials per task (60 for both tasks pooled), with 95\% Wilson score intervals in brackets. "
             r"Every arm plays the same 30 worlds per task (one world per trial, seed 0). Success is a kill within the episode; "
             r"the 300-tick column counts kills by tick 300 from the same trials. Zombie clips are held out of training. One training seed per arm.")
note_pair = (r"Exact two-sided McNemar tests on the paired worlds: each cell gives the worlds won by only the first arm / only the second, "
             r"then the $p$-value; worlds both or neither won carry no information. No correction for multiple comparisons; "
             r"$p < 0.05$ in bold. No $p$-value test was fixed before the runs.")

tex = [r"% Generated from the stored per-trial results (results.jsonl of each evaluation run) on 2026-11-12.",
       r"% Needs \usepackage{booktabs} and \usepackage{amsmath} (for \text).", ""]
tex.append(results_table(["A", "B", "test1", "test2"], "tab:e5-results",
    r"Initial routing fabrics (E5): success on kill sheep and kill zombie, and on craft crafting table (within 600 ticks; within the published 400-tick cap both arms score 0/30), "
    r"for the arms that played it. " + note_succ, crafting=True))
tex.append(pairs_table([("A", "B"), ("A", "test1"), ("A", "test2"), ("B", "test1"), ("B", "test2"), ("test1", "test2")],
    "tab:e5-pairs", r"Initial routing fabrics (E5): paired comparisons. " + note_pair))
tex.append(results_table(["1", "2", "2a", "3", "3a", "4", "5", "5a"], "tab:rev-results",
    r"Revised routing fabrics (proposal experiments 1--5a): success on kill sheep and kill zombie. " + note_succ))
tex.append(pairs_table([
    r"Graph structure (the hypothesis test)", ("2", "5"), ("2a", "5a"),
    r"Edges and connectivity written as a JSON document", ("2", "4"),
    r"Merging commands with their arguments", ("2", "3"), ("2a", "3a"),
    r"Removing the belief nodes", ("2", "2a"), ("3", "3a"), ("5", "5a"),
    r"Qwen's graph against no graph", ("1", "2"), ("1", "5"),
    r"Best arm against the structure arm", ("3", "5")],
    "tab:rev-pairs", r"Revised routing fabrics: paired comparisons. " + note_pair))
tex.append(matrix(["1", "2", "2a", "3", "3a", "4", "5", "5a"], "tab:rev-pairs-all",
    r"Revised routing fabrics: every pair, sheep and zombie pooled, within 600 ticks. Each cell: worlds won by only the row arm / only the column arm, "
    r"exact McNemar $p$ in parentheses. 28 tests, no correction; $p < 0.05$ in bold."))
rows = "\n".join(rf"{SYM[n]} & {EXP[n]} & {DESC[n][0]} & \emph{{{DESC[n][1]}}} & {PARAMS[n]} & {VAL[n]:.3f} \\" for n in ["A", "B", "test1", "test2", "1", "2", "2a", "3", "3a", "4", "5", "5a"])
tex.append("\n".join([r"\begin{table}[htbp]", r"\centering", r"\small",
    r"\caption{The arms: routing fabric, the part of Qwen's graph it reads, parameter count of the fabric, and best validation loss "
    r"(button + camera cross-entropy on held-out players). Every full policy has 60.50M parameters ($\pm$4{,}100). Validation graphs carry "
    r"hindsight commands, so the loss is not evidence about the policies; the initial arms were trained before the training-loss fix and "
    r"the revised arms after it, so losses compare only within a group.}",
    r"\label{tab:arms}", r"\begin{tabular}{llllrr}", r"\toprule", r"Arm & Exp. & Routing fabric & Graph view & Parameters & Val. loss \\", r"\midrule",
    rows.replace(r"$B_\text{rev,1}$ & 1", r"\midrule" "\n" r"$B_\text{rev,1}$ & 1", 1), r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]))
open(OUT, "w").write("\n".join(tex))
print(open(OUT).read())
