"""Build the two viva PDFs from the markdown notes.

    python -m docs.build_packs        (or: python docs/build_packs.py)

Outputs
    docs/Viva_Pack_Complete.pdf       everything, including the second presenter's half
    docs/Presenter_B_Dataset_Notes.pdf  the second presenter's brief only
"""
from __future__ import annotations

import re
from pathlib import Path

import markdown
from weasyprint import HTML

HERE = Path(__file__).resolve().parent
CSS = (HERE / "pack.css").read_text()

MD_EXT = ["tables", "sane_lists", "attr_list", "md_in_html"]


def md_to_html(text: str) -> str:
    return markdown.markdown(text, extensions=MD_EXT, output_format="html5")


def cover(kicker: str, title: str, subtitle: str, meta: list[tuple[str, str]],
          blurb: str) -> str:
    rows = "".join(f"<div><strong>{k}</strong>&nbsp;&nbsp;{v}</div>" for k, v in meta)
    return f"""
    <div class="cover">
      <div class="kicker">{kicker}</div>
      <h1>{title}</h1>
      <p class="subtitle"><em>{subtitle}</em></p>
      <div class="meta">{rows}</div>
      <p style="margin-top:14mm;max-width:150mm;color:#3c4d5d">{blurb}</p>
    </div>
    <div class="pagebreak"></div>
    """


def doc(title: str, body: str) -> str:
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
            f'<title>{title}</title><style>{CSS}</style></head>'
            f'<body data-title="{title}">{body}</body></html>')


def strip_section(md: str, start_marker: str, end_marker: str, replacement: str) -> str:
    """Remove the block between two headings and drop in a one-line pointer."""
    i = md.index(start_marker)
    j = md.index(end_marker, i)
    return md[:i] + replacement + md[j:]


def build() -> tuple[Path, Path]:
    prep = (HERE / "viva_prep.md").read_text()
    split = (HERE / "viva_split.md").read_text()
    partner = (HERE / "presenter_b.md").read_text()

    # ---- 1. the second presenter's brief -----------------------------------
    b_html = cover(
        kicker="Viva notes · presenter 2 of 2",
        title="Dataset and study design",
        subtitle="Presenter notes for the data half of the landslide susceptibility project",
        meta=[("Project", "AI-Based Landslide Susceptibility Mapping — Himachal Pradesh"),
              ("Prepared for", "the second presenter"),
              ("Reading time", "about 25 minutes")],
        blurb=("This half is factual: what the data is, where it came from, how it was cleaned, what "
               "the thirteen layers mean, and why the grid is 65 metres. Nothing here requires "
               "understanding how the model works, and every answer can be memorised in one evening."),
    ).replace("<h1>Dataset and study design</h1>", "<h1>Dataset and study design</h1>")

    body_b = re.sub(r"^# .*$", "", partner, count=1, flags=re.M)   # drop the md H1, cover carries it
    html_b = doc("Viva notes — dataset and study design", b_html + md_to_html(body_b))
    out_b = HERE / "Presenter_B_Dataset_Notes.pdf"
    HTML(string=html_b, base_url=str(HERE)).write_pdf(out_b)

    # ---- 2. the complete pack ----------------------------------------------
    # part II keeps the division, handovers and rehearsal, but points to part III
    split_compact = strip_section(
        split,
        "## Presenter B — the script (about two minutes)",
        "## Handoff lines",
        "*(Presenter B's script answers, expanded with the layer table and the five likely "
        "questions, are in Part III.)*\n\n")

    c_html = cover(
        kicker="Viva preparation · complete pack",
        title="Landslide susceptibility mapping<br>and risk assessment system",
        subtitle="Question-by-question preparation for the final-year project viva",
        meta=[("Student", "Kulwant Singh &nbsp;·&nbsp; 24UADS1027"),
              ("Project", "Final-year minor project, Computer Science"),
              ("Contents", "Project narrative · presenter division · full data brief · 20 questions"),
              ("Pages", "about 10")],
        blurb=("Part I is the project as a whole: the opening pitch, the five decisions behind it, the "
               "twenty questions a panel is likely to ask, and the numbers to know cold. Part II "
               "divides the presentation between the two presenters. Part III is the second "
               "presenter's own notes, in full."),
    )

    part = lambda n, t: f'<h2 class="part">Part {n} — {t}</h2>'
    body_c = (
        c_html
        + part("I", "The project in full")
        + md_to_html(re.sub(r"^# .*$", "", prep, count=1, flags=re.M))
        + '<div class="pagebreak"></div>'
        + part("II", "Dividing the presentation between two presenters")
        + md_to_html(re.sub(r"^# .*$", "", split_compact, count=1, flags=re.M))
        + '<div class="pagebreak"></div>'
        + part("III", "Presenter B — dataset and study design, in full")
        + md_to_html(re.sub(r"^# .*$", "", partner, count=1, flags=re.M))
    )
    html_c = doc("Viva preparation — complete pack", body_c)
    out_c = HERE / "Viva_Pack_Complete.pdf"
    HTML(string=html_c, base_url=str(HERE)).write_pdf(out_c)

    # ---- 3. the build narrative -------------------------------------------
    narr = (HERE / "build_narrative.md").read_text()
    n_html = cover(
        kicker="Project record",
        title="How this project was built",
        subtitle="A narrative account of the work, from the first data download to the dashboard",
        meta=[("Project", "AI-Based Landslide Susceptibility Mapping — Himachal Pradesh"),
              ("Student", "Kulwant Singh &nbsp;·&nbsp; 24UADS1027"),
              ("Reading time", "about 30 minutes")],
        blurb=("What was attempted, what failed, and what the failures forced. Written as a process "
               "narrative rather than a methods chapter, so it can be read end to end or used to "
               "answer \u201chow did you actually do this\u201d."),
    )
    body_n = n_html + md_to_html(re.sub(r"^# .*$", "", narr, count=1, flags=re.M))
    out_n = HERE / "How_This_Project_Was_Built.pdf"
    HTML(string=doc("How this project was built", body_n), base_url=str(HERE)).write_pdf(out_n)

    return out_c, out_b, out_n


if __name__ == "__main__":
    for path in build():
        print("wrote", path, f"{path.stat().st_size / 1024:.0f} KB")
