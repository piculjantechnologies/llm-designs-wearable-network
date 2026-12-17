#!/usr/bin/env python3
"""Word counts of the parts of the manuscript that journals limit (each journal sets its own limits).

Run from the project root (the folder that holds paper/ and src/):   python -I paper/analysis/wordcount.py

Counts are made on the LaTeX source with the number macros filled in. The main text is Introduction, Results,
Discussion and Methods without the abstract, captions, tables, displayed equations, statements and references; captions
and statements (availability, acknowledgements, contributions, competing interests) are counted separately, because
journals differ in what they include.
"""
import re

P = "paper"


def read(path):
    s = open(f"{P}/{path}", encoding="utf-8").read()
    return re.sub(r"(?<!\\)%.*", "", s)          # comments


def macros():
    m = {}
    for name, val in re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}\n", open(f"{P}/generated/numbers.tex").read()):
        m[name] = re.sub(r"\\ensuremath\{([^}]*)\}", r"\1", val).replace("\\texttt{", "").replace("}", "")
    return m


MAC = macros()


def plain(s):
    """LaTeX -> plain words, good enough to count."""
    s = re.sub(r"\\begin\{equation\}.*?\\end\{equation\}", " ", s, flags=re.S)
    s = re.sub(r"\\(?:cite[pt]?|ref|eqref|label|input|includegraphics|bibliographystyle|bibliography)(?:\[[^\]]*\])?\{[^}]*\}", " ", s)
    s = re.sub(r"\\([A-Za-z]+)", lambda k: " " + MAC.get(k.group(1), "") + " ", s)      # number macros -> values; others -> nothing
    s = re.sub(r"\\.", " ", s)                    # \%, \$, \&, \, ...
    s = re.sub(r"[{}$~^_]", " ", s)
    return s


def words(s):
    return len([w for w in plain(s).split() if re.search(r"[A-Za-z0-9]", w)])


def split_floats(s):
    """Return (text without figure/table environments, list of captions)."""
    caps = []
    def grab(mm):
        body = mm.group(0)
        i = body.find("\\caption{")
        if i >= 0:
            depth, j = 0, i + len("\\caption")
            for k in range(j, len(body)):
                depth += body[k] == "{"; depth -= body[k] == "}"
                if depth == 0:
                    caps.append(body[j + 1:k]); break
        return " "
    s = re.sub(r"\\begin\{(figure|table)\}.*?\\end\{\1\}", grab, s, flags=re.S)
    return s, caps


sec = {k: read(f"sections/{k}.tex") for k in ("00_abstract", "01_introduction", "02_results", "03_discussion", "04_methods",
                                               "05_availability", "06_declarations")}
main_parts, captions = {}, []
for k in ("01_introduction", "02_results", "03_discussion", "04_methods"):
    body, caps = split_floats(sec[k])
    body = re.sub(r"\\begin\{enumerate\}(\[[^\]]*\])?", " ", body)
    main_parts[k] = words(body); captions += caps
n_abs, n_main, n_cap = words(sec["00_abstract"]), sum(main_parts.values()), sum(words(c) for c in captions)
n_stat = words(sec["05_availability"]) + words(sec["06_declarations"])
title = re.search(r"\\newcommand\{\\PaperTitle\}\{(.*?)\}\n", read("preamble.tex"), flags=re.S).group(1)
bib = len(re.findall(r"^@", open(f"{P}/refs.bib").read(), flags=re.M))
cited = set()
for k in sec.values():
    for c in re.findall(r"\\cite[pt]?\{([^}]*)\}", k):
        cited |= {x.strip() for x in c.split(",")}
nfig = sum(len(re.findall(r"\\begin\{figure\}", v)) for v in sec.values()); ntab = sum(len(re.findall(r"\\begin\{table\}", v)) for v in sec.values())


print(f"title               {len(title.split()):5d} words")
print(f"abstract            {n_abs:5d} words")
print(f"main text           {n_main:5d} words")
for k, v in main_parts.items():
    print(f"    {k:22s}{v:5d}")
print(f"captions            {n_cap:5d} words   ({nfig} figures, {ntab} tables in the main text); longest {max(words(c) for c in captions)}")
print(f"statements          {n_stat:5d} words")
print(f"main + captions     {n_main + n_cap:5d} words")
print(f"references          {len(cited)} cited ({bib} in refs.bib)")
