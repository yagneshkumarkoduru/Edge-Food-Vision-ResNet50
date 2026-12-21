"""Render paper/main.tex (and its \\input files) as paper/PAPER.md for reading without TeX.

Handles only the constructs used in this paper: sections, paragraphs, emphasis, citations
(rendered author-year from refs.bib), references to tables/figures (numbered in order of
appearance), inline math (kept as $...$), lists, and the generated tables (taken from the
markdown twins in paper/tables/*.md). Usage: python paper/make_paper_md.py
"""

import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))


def read(name):
    with open(os.path.join(HERE, name), encoding="utf-8") as f:
        return f.read()


def bib_labels():
    labels, entries = {}, {}
    for m in re.finditer(r"@\w+\{([^,]+),(.*?)\n\}", read("refs.bib"), re.S):
        key, body = m.group(1).strip(), m.group(2)
        fld = dict((k.lower(), v.strip()) for k, v in re.findall(r"(\w+)\s*=\s*\{(.*?)\},?\s*$", body, re.M))
        authors = [a.strip() for a in fld.get("author", "").split(" and ")]
        last = [re.sub(r"[{}\\`']", "", a.split()[-1]) if a else "" for a in authors]
        if "Bassett" in authors[-1]:
            last[-1] = "Bassett"
        year = fld.get("year", "")
        lab = last[0] if len(last) == 1 else (f"{last[0]} and {last[1]}" if len(last) == 2 else f"{last[0]} et al.")
        labels[key] = (lab, year)
        venue = fld.get("booktitle") or fld.get("journal") or fld.get("howpublished") or fld.get("publisher", "")
        link = fld.get("url") or ("https://doi.org/" + fld["doi"] if "doi" in fld else "")
        title = re.sub(r"[{}]", "", fld.get("title", ""))
        auth = ", ".join(re.sub(r"[{}]", "", a).replace("\\`e", "e").replace("{\\`e}", "e") for a in authors)
        entries[key] = f"{auth}. {title}. {re.sub(r'[{}]', '', venue)}, {year}. {link}"
    return labels, entries


def expand_inputs(s):
    def rep(m):
        name = m.group(1)
        if name.startswith("tables/"):
            return "\n\n@@TABLE " + name + "@@\n\n"
        return expand_inputs(read(name + ".tex"))
    return re.sub(r"\\input\{([^}]+)\}", rep, re.sub(r"\\tabinput\{([^}]+)\}", lambda m: "\\input{" + m.group(1) + "}", s))


def main():
    labels, entries = bib_labels()
    src = expand_inputs(read("main.tex"))
    body = src.split("\\begin{document}", 1)[1].split("\\end{document}", 1)[0]
    # number tables and figures in order of their \label
    nums, t, f = {}, 0, 0
    for m in re.finditer(r"\\label\{((tab|fig|sec|app|prop):[^}]+)\}", body):
        k = m.group(1)
        if k.startswith("tab:"):
            t += 1
            nums[k] = str(t)
        elif k.startswith("fig:"):
            f += 1
            nums[k] = str(f)
        elif k.startswith("prop:"):
            nums[k] = "1"
    nums["tab:family"] = str(t + 1)      # label lives in the generated tables/family.tex
    sec_n, sub = {}, 0
    for m in re.finditer(r"\\section\*?\{([^}]*)\}(\\label\{([^}]+)\})?", body):
        if m.group(3):
            sub += 1
            sec_n[m.group(3)] = m.group(3)
    used = []

    def cite(m):
        keys = [k.strip() for k in m.group(2).split(",")]
        for k in keys:
            if k not in used:
                used.append(k)
        parts = [f"{labels[k][0]} {labels[k][1]}" for k in keys]
        return ("[" + "; ".join(parts) + "]") if m.group(1) == "citep" else "; ".join(f"{labels[k][0]} ({labels[k][1]})" for k in keys)

    s = body
    s = s.replace("\\maketitle", "")
    s = re.sub(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", r"**Abstract.** \1", s, flags=re.S)
    # tables: replace whole table environments by caption + markdown table
    def table_env(m):
        env = m.group(0)
        cap = re.search(r"\\caption\{(.*?)\}\s*\\label", env, re.S)
        lab = re.search(r"\\label\{([^}]+)\}", env)
        tabs = [t for t in re.findall(r"@@TABLE ([^@]+)@@", env) if not t.endswith("_cols")]
        out = ""
        if lab and cap:
            out += f"\n\n**Table {nums.get(lab.group(1), '?')}.** {cap.group(1).strip()}\n\n"
        if tabs:
            for i, t in enumerate(tabs):
                md = read(t + ".md")
                md = "\n".join(l for l in md.splitlines() if l.startswith("|"))
                if i:
                    out += "\n"
                out += md + "\n"
        elif "tabular" in env:   # hand-written table (hyperparameters): keep rows
            rows = re.findall(r"^(.*?)\\\\\s*$", env, re.M)
            rows = [r for r in rows if "&" in r]
            if rows:
                out += "\n".join("| " + " | ".join(c.strip() for c in r.split("&")) + " |" for r in rows[:1]) + "\n|" + "---|" * (rows[0].count("&") + 1) + "\n"
                out += "\n".join("| " + " | ".join(c.strip() for c in r.split("&")) + " |" for r in rows[1:]) + "\n"
        return out
    s = re.sub(r"\\begin\{table\}.*?\\end\{table\}", table_env, s, flags=re.S)
    s = re.sub(r"@@TABLE (tables/family)@@", lambda m: "\n**Per-family coverage.**\n\n" + read(m.group(1) + ".md"), s)
    s = re.sub(r"\\begin\{figure\}.*?\\includegraphics\[[^\]]*\]\{([^}]+)\}.*?\\caption\{(.*?)\}\s*\\label\{([^}]+)\}.*?\\end\{figure\}",
               lambda m: f"\n\n![Figure {nums.get(m.group(3), '?')}]({m.group(1).replace('.pdf', '.png')})\n\n**Figure {nums.get(m.group(3), '?')}.** {m.group(2)}\n\n", s, flags=re.S)
    s = re.sub(r"\\(citep|citet)\{([^}]+)\}", cite, s)
    s = re.sub(r"(Table|Figure|Appendix Table)~\\ref\{([^}]+)\}", lambda m: f"{m.group(1)} {nums.get(m.group(2), '?')}", s)
    s = re.sub(r"Proposition~\\ref\{[^}]+\}", "Proposition 1", s)
    s = re.sub(r"Sections?~\\ref\{sec:method\}", "Section 3", s)
    s = re.sub(r"Section~\\ref\{sec:setup\}", "Section 4", s)
    s = re.sub(r"Sections~\\ref\{sec:results\} and~\\ref\{sec:ablations\}", "Sections 5 and 7", s)
    s = re.sub(r"Section~\\ref\{sec:ablations\}", "Section 7", s)
    s = re.sub(r"Section~\\ref\{sec:results\}", "Section 5", s)
    s = re.sub(r"Section~\\ref\{sec:cost\}", "Section 6", s)
    s = re.sub(r"Appendix~\\ref\{app:proof\}", "Appendix A", s)
    s = re.sub(r"Appendix~\\ref\{app:hyper\}", "Appendix B", s)
    s = re.sub(r"\\label\{[^}]+\}", "", s)
    s = re.sub(r"\\appendix", "\n---\n\n# Appendices\n", s)
    counters = {"n": 0, "a": 0}

    def section(m):
        star, title = m.group(1), m.group(2)
        if star:
            return f"\n## {title}\n"
        if "# Appendices" in s[:m.start()]:
            counters["a"] += 1
            return f"\n## {chr(64 + counters['a'])}. {title}\n"
        counters["n"] += 1
        return f"\n## {counters['n']}. {title}\n"
    s = re.sub(r"\\section(\*?)\{([^}]*)\}", section, s)
    s = re.sub(r"\\paragraph\{([^}]*)\}", r"**\1**", s)
    s = re.sub(r"\\textbf\{([^}]*)\}", r"**\1**", s)
    s = re.sub(r"\\texttt\{([^}]*)\}", r"`\1`", s)
    s = re.sub(r"\\url\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\begin\{proposition\}(.*?)\\end\{proposition\}", r"> **Proposition 1.** \1", s, flags=re.S)
    s = re.sub(r"\\begin\{remark\}(.*?)\\end\{remark\}", r"> **Remark.** \1", s, flags=re.S)
    s = re.sub(r"\\begin\{equation\}(.*?)\\end\{equation\}", r"$$\1$$", s, flags=re.S)
    s = re.sub(r"\\\[(.*?)\\\]", r"$$\1$$", s, flags=re.S)
    s = re.sub(r"\\begin\{center\}(.*?)\\end\{center\}", r"\1", s, flags=re.S)
    s = re.sub(r"\\begin\{enumerate\}|\\end\{enumerate\}", "", s)
    s = re.sub(r"\\item\s*", "1. ", s)
    s = re.sub(r"\\bibliographystyle\{[^}]+\}\s*\\bibliography\{[^}]+\}", "@@REFS@@", s)
    for a, b in [("\\hfill$\\square$", "(end of proof)"), ("~", " "), ("``", '"'), ("''", '"'), ("\\%", "%"), ("\\_", "_"),
                 ("--", "-"), ("\\ ", " "), ("\\cov", "\\mathrm{Cov}"), ("\\R^", "\\mathbb{R}^")]:
        s = s.replace(a, b)
    refs = "\n## References\n\n" + "\n".join(f"- {entries[k]}" for k in sorted(used, key=lambda k: labels[k][0])) + "\n"
    s = s.replace("@@REFS@@", refs)
    s = re.sub(r"\n{3,}", "\n\n", s)
    title = "# Label-Free Conformal Prediction under Image Corruption with a Shift-Family Conformal Margin\n\n" \
            "Yagnesh Kumar Koduru, Independent Researcher. December 2026.\n\n" \
            "*Markdown rendering of paper/main.tex (generated by paper/make_paper_md.py); the PDF is paper/main.pdf.*\n\n"
    with open(os.path.join(HERE, "PAPER.md"), "w", encoding="utf-8") as f:
        f.write(title + s.strip() + "\n")
    print("wrote PAPER.md")


if __name__ == "__main__":
    main()
