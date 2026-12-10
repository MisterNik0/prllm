"""Rebuild the local D-GARA v1 corpus from the pinned arXiv PDF."""
import argparse
import hashlib
import json
import re
import urllib.request
from pathlib import Path

from pypdf import PdfReader

TITLE = "D-GARA: A Dynamic Benchmarking Framework for GUI Agent Robustness in Real-World Anomalies"
PAPER_ID = "DGARA_2511_16590_V1"
AUTHORS = ["Sen Chen", "Tong Zhao", "Yi Bin", "Fei Ma", "Wenqi Shao", "Zheng Wang"]
URL = "https://arxiv.org/pdf/2511.16590v1"
SHA256 = "85da2b2722f3f1b59ca0c660b59b9323fcee8dc343634c3be6e4212c4cf3608c"

# Headings, known paragraph starts and layout boundaries from this exact PDF.
BOUNDARY = re.compile(
    r"^(?:Abstract$|References$|Appendix [ABC]:|[1-6](?:\.\d)? [A-Z]|"
    r"Figure [1-6]:|Listing [12]:|Table [1-4]:|Model (?:SR|Dual-button|Modality)|"
    r"Step [1-4]:|•|\*These|Code—|arXiv:2511|"
    r"A GUI agent|In early approaches|However, current|To fill this research|Besides, D-GARA|"
    r"In summary|The rapid development|In contrast, recent|These works reflect|Benchmark datasets|"
    r"To support flexible|Building on this basic|To handle these issues|In general, the validator|"
    r"A task is considered|Building upon|To emulate|Interruption injection follows|"
    r"We used a lightweight|Once such indicators|Success Rate \(SR\)|Robust Success Rate \(RSR\)|"
    r"RSR isolates|As the results shown|From the RSR values|As we know|"
    r"For APP-level|During our experiments|Results show|We observe an interesting|"
    r"In this case, GPT-4o has|In this paper|As shown in Figure 5|In addition to task|"
    r"Overall, the design|Once these steps|However, a significant|D-GARA-152 bridges)"
)
HEADING = re.compile(r"^(?:Abstract$|References$|[1-6](?:\.\d)? [A-Z]|Appendix [ABC]:)")
CAPTION = re.compile(r"^(Figure [1-6]):")

# Plot labels and panel descriptions transcribed from the rendered PDF.
# The unlabeled radar coordinates are left without numeric estimates.
FIGURES = {
    "Figure 1": "Success Rate (without interruption → with interruption). "
                "UI-TARS: 0.51 → 0.39. AgentCPM: 0.60 → 0.27.",
    "Figure 2": "Diagram: an Amap route-planning task, parallel trajectories with and without "
                "interruption, a rule engine linked to an interruption library, and XML goal "
                "validation. Illustrated matching thresholds are 75% for the trigger and 100% "
                "at the validation stage. Screenshots are available in the PDF.",
    "Figure 3": "Radar plot of RSR: System Resource, System Network, App Malfunction, "
                "Permission Control, UX Disruption. Series: Gemini, GPT, CPM, Qwen, UI-TARS. "
                "Plotted values have no individual numeric labels; consult the PDF.",
    "Figure 4": "Sequence of JD app screenshots and action excerpts. The app is force-stopped, "
                "then relaunched. After returning to search, the agent clicks the search button "
                "without entering the term again. The illustrated input and screen details are in the PDF.",
    "Figure 5": "Count of tasks shown by bar: JD.com 27 | Weibo 27 | Bilibili 25 | Amap 24 | "
                "Ctrip 20 | Google Maps 16 | Facebook 13.",
    "Figure 6": "Share of interruptions: System Network 42.8% | System Resource 28.3% | "
                "UX Disruption 10.5% | App Malfunction 9.2% | Permission Control 9.2%.",
}

NUMERIC_TABLE_COLUMNS = {
    "Table 1": [("Model",), ("SR (NoInt)", "SR"), ("SR (WithInt)", "SR"), ("RSR", "RSR")],
    "Table 2": [("Model",), ("Dual-button RSR", "RSR"), ("Single-button RSR", "RSR")],
    "Table 3": [("Model",), ("Modality",), ("SR (NoInt)", "SR"), ("SR (WithInt)", "SR")],
}
SR_ALIASES = ["success rate", "success rates", "task success rate", "task success rates"]
RSR_ALIASES = ["robust success rate", "robust success rates"]
TABLE_CONDITIONS = {
    "SR (NoInt)": {"aliases": ["no-interruption", "without interruptions"], "role": "baseline"},
    "SR (WithInt)": {"aliases": ["interruption", "interruptions", "with interruptions"], "role": "intervention"},
    "Dual-button RSR": {"aliases": ["two buttons", "the dialog offered two buttons", "it offered two buttons"]},
    "Single-button RSR": {"aliases": ["only the complex action", "the dialog offered only the complex action"]},
}


def structure_table(label, text):
    rows = text.splitlines()[2:]
    if label == "Table 4":
        names = ["Benchmark", "#Apps/Web", "#Tasks", "Platform", "Anomaly?", "Dynamic?", "Lang."]
        pattern = re.compile(r"^(.+?)\s+(\d+)\s+([\d,]+)\s+(.+?)\s*([×✓])\s*([×✓])\s*(.+)$")
        values = []
        for row in rows:
            match = pattern.fullmatch(row)
            if not match:
                raise ValueError(f"Unrecognized row in {label}: {row}")
            name, apps, tasks, platform, anomaly, dynamic, language = match.groups()
            values.append([name, int(apps), int(tasks.replace(",", "")), platform, anomaly, dynamic, language])
        return {"columns": [{"name": name} for name in names], "rows": values}

    layout = NUMERIC_TABLE_COLUMNS[label]
    columns = [{"name": parts[0]} for parts in layout]
    for column, parts in zip(columns, layout, strict=True):
        if len(parts) == 2:
            column.update(metric=parts[1], unit="%", metric_aliases=SR_ALIASES if parts[1] == "SR" else RSR_ALIASES)
            column.update(TABLE_CONDITIONS.get(parts[0], {}))
    values = [row.split() for row in rows]
    if any(len(row) != len(columns) for row in values):
        raise ValueError(f"Unrecognized row layout in {label}")
    return {"columns": columns, "rows": values, "scope": "D-GARA-152"}


def flatten(text):
    # Remove line-wrap hyphens, preserving explicit compound names when a new part is capitalized.
    result = re.sub(r"(?<=[A-Za-z])-\n(?=[a-z])", "", text)
    result = re.sub(r"(?<=\w)-\n(?=[A-Z0-9])", "-", result)
    result = re.sub(r"\s+", " ", result).strip()
    result = re.sub(r"(?i)([a-z]),(?=[a-z])", r"\1, ", result)
    for before, after in (
        ("V alidator", "Validator"), ("theSuccess", "the Success"), ("Validatorconfirms", "Validator confirms"),
        ("andXML", "and XML"), ("withoutXML", "without XML"), ("theXMLfile", "the XML file"),
        ("screenshot+XMLsetting", "screenshot+XML setting"), ("thescreenshot", "the screenshot"),
        ("XMLinput", "XML input"), ("Validationmodule", "Validation module"),
        ("lightweightDataCollector", "lightweight DataCollector"), ("constructD-GARA", "construct D-GARA"),
        ("novelDynamic", "novel Dynamic"), ("forGUIAgent", "for GUI Agent"),
        ("worldAnomalies", "world Anomalies"), ("dubbedD-GARA", "dubbed D-GARA"),
        ("SuccessValidator", "Success Validator"), ("onPermission", "on Permission"),
        ("forPermission", "for Permission"), ("proposeSemantic", "propose Semantic"),
        ("theDataCollector", "the DataCollector"), ("Collectortool", "Collector tool"),
        ("(RSR)quantifies", "(RSR) quantifies"), ("(SR)measures", "(SR) measures"),
    ):
        result = result.replace(before, after)
    return result


def extract_tables(pages):
    tables = {}
    for page, title, caption, pattern in [
        (6, "Table 1", "Performance under interruption and non-interruption conditions",
         r"(?m)^(Model SR \(NoInt\) SR \(WithInt\) RSR\n[\s\S]+?)^Table 1:[^\n]+\ninterruption conditions"),
        (6, "Table 2", "Robustness comparison across models and interaction modes",
         r"(?m)^(Model Dual-button RSR Single-button RSR\n[\s\S]+?)^Table 2:[^\n]+\ninteraction modes"),
        (7, "Table 3", "Comparison of AgentCPM-GUI and Gemini under modality settings",
         r"(?m)^(Model Modality SR \(NoInt\) SR \(WithInt\)\n[\s\S]+?)^Table 3:[^\n]+\nmodality settings"),
        (10, "Table 4", "Comparison of GUI agent benchmarks",
         r"(?m)^Table 4:[^\n]+\nDynamic environments\.\n([\s\S]+?)^Step 3"),
    ]:
        source = pages[page - 1]
        match = re.search(pattern, source)
        if not match:
            raise ValueError(f"{title} missing from PDF extraction")
        raw = re.sub(r"(?<=%)Screenshot-only", "\nScreenshot-only", match[1]).strip()
        if title == "Table 4":
            raw = re.sub(r"(?<=\w)([×✓])", r" \1", raw)
            raw = re.sub(r"([×✓])(?=EN)", r"\1 ", raw)
            caption += (". The paper's caption highlights D-GARA-152's support for anomaly "
                        "detection and dynamic environments.")
        if title == "Table 3":
            raw = raw.replace("\nScreenshot-only", "\nAgentCPM-GUI Screenshot-only", 1)
            raw = raw.replace("\nScreenshot-only", "\nGemini2.5-flash Screenshot-only", 1)
        tables[title] = caption + "\n" + raw
        token = f"\n{title}:\n"
        if title == "Table 4":
            source = source[:match.start()] + source[match.end() - len("Step 3"):]
            source = source.replace("Benchmarks\nTable 4 presents", "Benchmarks" + token + "Table 4 presents", 1)
            pages[page - 1] = source
        else:
            pages[page - 1] = source[:match.start()] + token + source[match.end():]
    return tables


def clean_page(page, text):
    edits = {
        1: [
            (r"(?ms)^0\.0 0\.2 0\.4 0\.6 0\.8 1\.0\n.*?(?=^Figure 1:)", ""),
            (r"(?ms)(\*These authors contributed equally\.\n.*?All rights reserved\.\n)", ""),
        ],
        4: [(r"(?s)^.*?(?=Figure 2:)", ""),
            (r"(?ms)(^Listing 2:.*?^6value: \"Liked\"\n)(^self-reported signals\.\n)", r"\2\1")],
        5: [(r"(?s)RSR=\s+.*?(?=RSR isolates)", "RSR = |{i : SR_baseline(i) = 1 and "
             "SR_interruption(i) = 1}| / |{i : SR_baseline(i) = 1}|.\n")],
        6: [(r"(?ms)(^Figure 3:.*?\ninterruptions\.\n)(^UX Disruption.*?)(?=^For APP-level)",
             r"\2\1")],
        7: [(r"(?ms)(^Figure 4:.*?path, respectively\.\n)(^action history\..*?)(?=^6 Conclusion)",
             r"\2\1")],
        9: [(r"(?ms)^JD\.com Weibo.*?(?=^Figure 5:)", ""),
            (r"(?ms)^42\.8%\n.*?(?=^Figure 6:)", "")],
    }
    for pattern, replacement in edits.get(page, []):
        text, count = re.subn(pattern, replacement, text, count=1)
        if count != 1:
            raise ValueError(f"Unrecognized extraction layout on PDF page {page}: {pattern}")
    if page == 1:
        text = text.replace("\nAbstract\n", "\n*These authors contributed equally. Corresponding author: Yi Bin. "
                            "Copyright © 2026, Association for the Advancement of Artificial Intelligence. "
                            "All rights reserved.\nAbstract\n", 1)
        text = re.sub(r"(?ms)(^Figure 1:.*?ruptions\.\n)", "", text, count=1)
        text = text.replace("\n1 Introduction\n", "\nFigure 1: Task success rates for UI-TARS and "
                            "AgentCPM under normal conditions and interruptions.\n1 Introduction\n", 1)
    if page == 9:
        text = text.replace("Benchmark\nCollection Pipeline", "Benchmark Collection Pipeline", 1)
    if page == 10:
        text = text.replace("Existing\nBenchmarks", "Existing Benchmarks", 1)
    return text


def chunks(text):
    current = []
    for line in text.split("\n"):
        if not line.strip():
            continue
        if current and BOUNDARY.match(line):
            yield "\n".join(current)
            current = []
        if HEADING.match(line) or re.fullmatch(r"Table [1-4]:", line):
            yield line
        else:
            current.append(line)
    if current:
        yield "\n".join(current)


def build(pdf):
    if hashlib.sha256(pdf.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"Expected the exact arXiv v1 PDF (SHA-256 {SHA256})")
    pages = [page.extract_text() for page in PdfReader(pdf).pages]
    tables = extract_tables(pages)
    blocks = []
    section = "Front matter"
    for page, text in enumerate(pages, 1):
        text = clean_page(page, text)
        if page == 8:
            # Keep each bibliography entry searchable in its own block.
            entries = re.split(r"\n(?=[A-Z][\w-]+, [A-Z]\.)(?=[^\n]*;)", text)
            text = entries[0]
            remaining = entries[1:]
        else:
            remaining = []
        for raw in [*chunks(text), *remaining]:
            content = flatten(raw)
            kind = "text"
            label = None
            if HEADING.match(content):
                section = raw.splitlines()[0]
                kind = "heading"
            elif content.rstrip(":") in tables and content.startswith("Table "):
                label = content.rstrip(":")
                content = tables[label]
                kind = "table"
            elif match := CAPTION.match(content):
                label = match[1]
                content = (content + " " if content != label + ":" else "") + FIGURES[label]
                kind = "caption"
            elif content.startswith("Listing "):
                label = content.split(":", 1)[0]
                content = raw
                kind = "other"
            block = dict(bid=f"b{len(blocks) + 1:03d}", kind=kind, section=section, page=page, text=content)
            if label:
                block["label"] = label
            if kind == "table":
                block["table"] = structure_table(label, content)
            blocks.append(block)
    return dict(paper_id=PAPER_ID, title=TITLE, source={
        "url": URL, "doi": "10.48550/arXiv.2511.16590", "authors": AUTHORS, "year": 2025,
    }, blocks=blocks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, default=Path("data/local/dgara-v1.pdf"))
    parser.add_argument("--output", type=Path, default=Path(f"data/papers/{PAPER_ID}.json"))
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.download and not args.pdf.exists():
        args.pdf.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=60) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != SHA256:
            parser.error("Downloaded PDF has a different SHA-256")
        args.pdf.write_bytes(content)
    paper = build(args.pdf)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(paper, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(paper['blocks'])} blocks → {args.output}")


if __name__ == "__main__":
    main()
