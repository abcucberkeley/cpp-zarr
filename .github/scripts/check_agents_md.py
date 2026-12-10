#!/usr/bin/env python3
"""Check a repository's AGENTS.md against the repository: what the file names must exist.

    python check_agents_md.py [--root DIR] [--file AGENTS.md] [--assume PATH ...] [-q]

It goes with the AGENTS.md template (version 1): the standard library alone, Python 3.8 or
newer, no build and no import of the project, so it runs in any CI job in seconds. Exit status
0 without findings, 1 with findings, 2 when the file cannot be read, `git ls-files` fails in a
Git checkout, or AGENTS_MD_SITE_PATTERN is not a valid regular expression.

The files are Git's tracked files. Outside a Git checkout the folder is walked instead ("walk
mode" in the summary), without hidden folders (but CI's), environments and build folders.

Form
  F1  the keep-current sentence is in the first 12 lines
  F2  the last line names the template's version and the modules used; the core's headings and
      those modules' headings are there, in the template's order, and no other module's
  F3  at most 250 lines and 16 KiB (a note above 200 lines)
  F4  no `@name` outside code (some tools read `@path` as an import of that file)
  F5  no CLAUDE.md, .claude/CLAUDE.md, CLAUDE.local.md or AGENTS.override.md in the tree (tools
      read them in place of AGENTS.md), except a CLAUDE.md whose first line imports AGENTS.md
  F6  no home folders, private addresses or e-mail addresses (a Git SSH address such as
      git@host: is not one); AGENTS_MD_SITE_PATTERN, a regular expression kept outside the
      repository and matched without regard to case, adds a site's own names. A site's name
      may stand inside one of the project's own public names, as a whole dotted or slashed
      part of the word that holds it (edu.site.x in edu.site.x.Reader or edu/site/x/): the
      packages its code declares (a `package` line of Java, Kotlin, Groovy or Scala; a Python
      package folder), and the names of `<!-- check-agents-md: public NAME ... -->` that the
      repository declares (a package, pyproject's [project] name, setup.py's name, pom.xml's
      groupId or artifactId; another name is a finding). A name that the site's pattern
      matches in full, or in each of its parts (split at . / - _), is never public (in a
      public comment it is a finding), and the public name must be longer than the match.
      The site's name alone, or in any other word, is still a finding
References: what the file names exists
  R1  paths in inline code, in command blocks (sh, bash, shell, console, ...) and in the first
      column of text blocks. Not looked for:
      - an extension alone (.md); the files of F5, which must not exist; this check's own path
        (it runs, so it exists, also before its first commit);
      - a path that Git ignores (the tracked .gitignore files; an invalid pattern is skipped,
        with a note), unless the ignored folder holds tracked files, or the ignored file's
        folder holds a tracked file that the rules ignore;
      - a build or run output: the value of an output option of the command that takes it
        (cmake -B, --build, --prefix, --install-prefix, -DCMAKE_INSTALL_PREFIX=; ctest
        --test-dir; pip --target, -t, --prefix, --wheel-dir, -w, --dest, -d; conda, mamba,
        micromamba --prefix, -p; python -m build and pyproject-build --outdir, -o;
        cibuildwheel --output-dir; gcc, g++, cc, c++, clang, clang++, nvcc, gfortran -o),
        --output-dir, --outdir, --out-dir or --dist-dir of any command, or a >, >>, 2> or &>
        redirection; spaced or glued (-Bbuild, --prefix=install). An output that is not in a
        folder holding tracked files is a folder of outputs, with what is under it; one in such
        a folder is that path alone; a path in the repository is never an output;
      - a bare file name (no folder, no source extension: py, sh, cmake, c, cc, cpp, h, hpp,
        m, java, cu, toml, cfg, def, in, yml, yaml, xml, md) that prose says is written: a span
        within three words after a verb of writing in its clause (writes, appends, creates,
        generates, produces, saves, downloads, fetches, in any tense: "appends to `runs.txt`"),
        or the subject at most four words before a passive one ("`runs.txt` in the output
        folder is appended to"), with no comma between; never a name close to a tracked file's
        name (difflib's ratio 0.8 or more: `requirments.txt`), which is taken as its typo
  R2  environment variables: named in a tracked file that is not Markdown (or a common one)
  R3  `python -m <module>`, dotted names of the repository's own Python packages (not file
      names, which R1 checks), and the `from x import y` lines of python blocks
  R4  pytest markers, pip extras (in pip install commands), CMake options (-DNAME on a cmake
      command line; CMake's own CMAKE_* variables are taken as known), Maven profiles (-Pname)
  R5  names given to the project's own commands and settings are in their sources:
      - long options (--name, --name=value) given to the project's commands: on a command line
        (a command block's line, or an inline code span) that starts with one of them, in a
        span that starts with one of their subcommands (a word that follows a command in the
        file's code), and in a span that is an option alone (`--name` or `--name VALUE`) in a
        clause of prose that also has a span starting with a command or a subcommand. The
        commands: console scripts; CMake's add_executable() targets (also called by a path),
        but those in test or benchmark folders or linked to GTest, gmock, benchmark, Catch2 or
        doctest; `python -m <the repository's package>`. Found in the option sources as
        --name, as any quoted "name" or 'name' (a getopt_long table), or, for a name with a
        hyphen, as its snake_case identifier anywhere (argparse's dest, options made from
        parameter names); --no-name also as --name; --help is always known. The sources: the
        tracked files that are not Markdown, outside test folders, but this check (by its path
        and its name), or the paths given by `<!-- check-agents-md: options-from PATH ... -->`
        (files, or folders: every file in them);
      - Java system properties (-Dname.with.dots in code or commands, but on mvn and gradle
        lines, whose -D words set build properties; those of Java, the JDK, Maven and its
        common plugins, proxies, logging, JNA, SciJava, and ImageJ's ij.dir and plugins.dir are
        known) and the dotted names in the first column of the table under "Environment
        variables and settings" (preference keys; a trailing .* names a prefix; not file names,
        nor dotted names of the repository's Python packages):
        found in the tracked files under src/ and the Java build files (pom.xml,
        build.gradle, build.gradle.kts, build.xml), or in every tracked file but Markdown where
        there is no src/.
      The matching is lenient: it finds names that are gone, not names given to the wrong
      command (a quoted word anywhere, or a function named like a hyphenated option, passes).
      Not checked: short options (-x); options of other programs, of scripts run by a path
      (python tools/x.py), and of a command after a prompt or a wrapper ($ demo, srun demo,
      uv run demo, time demo, mpirun demo); options that a parser makes from a one-word name
      with no string (typer, fire, clap's derive, dataclass parsers: ignore them, or point
      options-from at a file that names them). Another program's option written alone in a
      clause that also names a subcommand of the project is taken as the project's: name it
      in an ignore comment
Closed sets: what the repository declares is named in the file
  C1  every console script, pip extra, pytest marker and workflow file
  C2  the release the file says it was checked against is the project's version (unless that
      is a dev version, or the project has none): _version.py, [project] version in
      pyproject.toml, setup.py, CMake's project() or pom.xml

`<!-- check-agents-md: ignore TOKEN ... -->` in the file leaves those tokens out of R1 to R5 and
C1 (an option as --name), and an e-mail-like token out of F6; it never exempts a site's name
(see F6's public names for that).

CHECK_VERSION is this script's own version: the repositories' copies are the same script, and
TEMPLATE_VERSIONS are the template versions it knows (a file that declares another fails F2).
"""

from __future__ import annotations

import argparse
import difflib
import os
import re
import subprocess
import sys
import warnings

# the modules of the template (name: heading), and every heading in the template's order
MODULES = {
    "data": "### Data and models",
    "app": "### Run it",
    "gpu": "### GPU",
    "compute": "### Threads and memory",
    "jobs": "### Jobs and schedulers",
}
ORDER = [
    "## What this is",
    "## Use it",
    "### Install and check",
    "### Data and models",
    "### Run it",
    "### Main entry points",
    "### Environment variables and settings",
    "### GPU",
    "### Threads and memory",
    "### Jobs and schedulers",
    "### Limits and pitfalls",
    "## Work on it",
    "### Layout",
    "### Build",
    "### Test",
    "### Tests that CI does not run",
    "### CI",
    "### Conventions",
    "### Releases",
    "## Never",
]
CHECK_VERSION = "2"
TEMPLATE_VERSIONS = {"1"}
KEEP = "**Keep this file current.**"
MAX_LINES, TARGET_LINES, MAX_BYTES = 250, 200, 16384
EXTS = {
    "md", "py", "toml", "yml", "yaml", "txt", "json", "sh", "cmake", "cpp", "h", "m", "xml",
    "cfg", "def", "java", "in", "cu",
}  # fmt: skip
BINARY = (
    ".png", ".tif", ".tiff", ".npz", ".npy", ".mat", ".gz", ".zip", ".jar", ".pth", ".so",
    ".dll", ".dylib", ".pdf", ".ims", ".h5",
)  # fmt: skip
NOT_OURS = {"AGENTS.md", "CLAUDE.md", "CLAUDE.local.md", "AGENTS.override.md"}
FORBIDDEN = ["CLAUDE.md", ".claude/CLAUDE.md", "CLAUDE.local.md", "AGENTS.override.md"]
COMMANDS = {"sh", "bash", "zsh", "shell", "console", "powershell", "pwsh", "ps1", "bat", "cmd"}
WALK_SKIP = {"build", "dist", "target", "__pycache__", "node_modules", "venv", "env", "_deps"}
CI_DIRS = {".github", ".gitlab", ".circleci", ".devcontainer"}  # the hidden folders walked
MAX_READ = 4 << 20  # walk mode: larger files are not read as text
JAVA_BUILD = ("pom.xml", "build.gradle", "build.gradle.kts", "build.xml")
KNOWN_PROPERTIES = (
    "java.", "javax.", "jdk.", "sun.", "com.sun.", "user.", "file.", "os.", "line.", "path.",
    "awt.", "swing.", "apple.", "maven.", "surefire.", "failsafe.", "org.slf4j.", "http.",
    "https.", "ftp.", "socksProxy", "jna.", "log4j.", "logback.", "scijava.", "imagej.",
    "enforcer.", "gpg.", "license.", "jacoco.", "checkstyle.", "spotless.", "javadoc.",
)  # fmt: skip
KNOWN_PROPERTY_NAMES = {"ij.dir", "plugins.dir"}  # (ImageJ's)
BUILD_TOOLS = {"mvn", "mvnw", "gradle", "gradlew"}  # R5: their -D words set build properties
PROPERTY = r"-D([A-Za-z_][\w-]*(?:\.[\w-]+)+)(?:=.*)?"
SETTINGS = "### Environment variables and settings"
COMMON_ENV = {
    "OMP_NUM_THREADS", "OMP_PROC_BIND", "OMP_WAIT_POLICY", "CUDA_VISIBLE_DEVICES",
    "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "CMAKE_BUILD_TYPE", "CMAKE_INSTALL_PREFIX",
    "CMAKE_PREFIX_PATH", "CMAKE_GENERATOR", "CMAKE_CXX_FLAGS", "CMAKE_C_FLAGS",
    "MACOSX_DEPLOYMENT_TARGET", "JAVA_HOME", "CIBW_BUILD", "HF_HOME", "MAVEN_OPTS", "GRADLE_OPTS",
}  # fmt: skip
PRIVATE_NET = r"\b(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b"
PRIVATE = [
    ("/hom" + "e/[A-Za-z]", "a home folder"),  # (split: this file holds no home path)
    ("/Use" + "rs/[A-Za-z]", "a home folder"),
    (r"[A-Za-z]:\\Use" + r"rs\\", "a home folder"),
    (PRIVATE_NET, "a private address"),
    (
        r"(?<![\w.+-])(?!git@[\w.-]+:)[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[A-Za-z]{2,}",
        "an e-mail address",
    ),
]
DECLARATION = r"<!--\s*agents-md:\s*template\s+(\S+);\s*modules:\s*(.*?)\s*-->"
IGNORE = r"<!--\s*check-agents-md:\s*ignore\s+(.*?)-->"
PUBLIC = r"<!--\s*check-agents-md:\s*public\s+(.*?)-->"
OPTIONS_FROM = r"<!--\s*check-agents-md:\s*options-from\s+(.*?)-->"
# R1: the options that name an output, by the command that takes them (its first word, or
# the module of python -m); each is given spaced (-B build) or glued (-Bbuild, --prefix=install)
OUTPUT_OPTS = {
    "cmake": ("-B", "--build", "--install-prefix", "--prefix", "-DCMAKE_INSTALL_PREFIX"),
    "ctest": ("--test-dir",),
    "pip": ("--target", "-t", "--prefix", "--wheel-dir", "-w", "--dest", "-d"),
    "conda": ("--prefix", "-p"),
    "mamba": ("--prefix", "-p"),
    "micromamba": ("--prefix", "-p"),
    "build": ("--outdir", "-o"),
    "pyproject-build": ("--outdir", "-o"),
    "cibuildwheel": ("--output-dir",),
    "gcc": ("-o",), "g++": ("-o",), "cc": ("-o",), "c++": ("-o",), "clang": ("-o",),
    "clang++": ("-o",), "nvcc": ("-o",), "gfortran": ("-o",),
}  # fmt: skip
OUTPUT_ANY = ("--output-dir", "--outdir", "--out-dir", "--dist-dir")  # (an output for any command)
WRITES = (
    r"\b(?:writ(?:e|es|ing|ten)|wrote|append(?:s|ed|ing)?|creat(?:e|es|ed|ing)"
    r"|generat(?:e|es|ed|ing)|produc(?:e|es|ed|ing)|sav(?:e|es|ed|ing)"
    r"|download(?:s|ed|ing)?|fetch(?:es|ed|ing)?)\b"
)
PASSIVE = (
    r"\b(?:is|are|was|were|be|been|gets?|got)\s+(?:\w+\s+)?(?:written|appended|created"
    r"|generated|produced|saved|downloaded|fetched)\b"
)
# the extensions of sources: a name with one is never taken as written by a run
SOURCE_EXTS = {
    "py", "sh", "cmake", "cpp", "h", "m", "java", "cu", "toml", "cfg", "def", "in", "yml",
    "yaml", "xml", "c", "hpp", "cc",
}  # fmt: skip
TEST_TARGET = (  # R5: a CMake target in a test or benchmark folder, or linked to a framework
    r"(?:^|[/\s(])(?:tests?|testing|bench|benchmarks?)/"
    r"|\b(?:GTest|gtest|gmock|benchmark|Catch2|doctest)\b"
)
CLASS = r"\[(!?\]?(?:\[:\w+:\]|[^\]])*)\]"  # a .gitignore pattern's [class]
POSIX_CLASSES = {
    "[:alpha:]": "a-zA-Z", "[:digit:]": "0-9", "[:alnum:]": "a-zA-Z0-9", "[:upper:]": "A-Z",
    "[:lower:]": "a-z", "[:space:]": " \\t\\n\\r\\f\\v", "[:xdigit:]": "0-9A-Fa-f",
    "[:punct:]": "!-/:-@\\[-`{-~",
}  # fmt: skip
TEST_DIRS = {"test", "tests", "testing"}  # R5: option sources are not read from these
ENV_TOKEN = r"\$?\{?([A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+)\}?(?:=.*)?[.,:;]?"
DOTTED = r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+"


class UsageError(Exception):
    """A problem that is not a finding: exit status 2."""


def tracked(root: str) -> tuple[list[str], bool]:
    """The tracked files, and whether the folder was walked instead: Git's list in a Git
    checkout (a failure there is a usage error), else every file but those of hidden folders,
    environments and build folders."""
    if os.path.exists(os.path.join(root, ".git")):
        cmd = ["git", "-C", root, "ls-files", "-z"]
        try:
            r = subprocess.run(cmd, capture_output=True)
        except OSError as e:
            raise UsageError(f"git ls-files: {e}") from e
        if r.returncode:
            err = r.stderr.decode("utf-8", "replace").strip()
            raise UsageError(f"git ls-files failed in {root}: {err}")
        return [f for f in r.stdout.decode("utf-8", "replace").split("\0") if f], False
    files = []
    for folder, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if d not in WALK_SKIP and (d[0] != "." or d in CI_DIRS)]
        for n in names:
            files.append(os.path.relpath(os.path.join(folder, n), root).replace(os.sep, "/"))
    return files, True


def read(root: str, name: str, limit: int | None = None) -> str:
    path = os.path.join(root, name)
    try:
        if limit is not None and os.path.getsize(path) > limit:
            return ""
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


SPAN = r"`([^`\n]+(?:\n[^`\n]+)?)`"  # a span may wrap once, at a line break


def split(text: str) -> tuple[str, list[str], dict[str, list[str]], str]:
    """The prose without its code, the inline code spans, the fenced blocks' lines by language
    (a block without a language counts as sh), and the prose with its spans."""
    prose: list[str] = []
    blocks: dict[str, list[str]] = {}
    lang = fence = None
    for line in text.splitlines():
        m = re.match(r"\s*(`{3,}|~{3,})\s*([\w+-]*)", line)
        if m and fence is None:
            fence, lang = m.group(1), (m.group(2) or "sh").lower()
        elif m and m.group(1)[0] == fence[0] and len(m.group(1)) >= len(fence) and not m.group(2):
            fence = lang = None
        elif fence is None:
            prose.append(line)
        else:
            blocks.setdefault(lang, []).append(line)
    joined = "\n".join(prose)
    inline = [s.replace("\n", " ") for s in re.findall(SPAN, joined)]
    return re.sub(SPAN, " ", joined), inline, blocks, joined


def clauses(joined: str) -> list[tuple[str, list[str], list[str]]]:
    """The prose's clauses (split at a sentence's end, a semicolon, a blank line, a list item
    and a table's cell), each as its words without its spans, its spans, and the spans that
    are written: within three words after the clause's first verb of writing ("appends to
    `x`"), or, for a passive one, its subject: the span at most four words before it ("`x`
    in the output folder is appended to"), with no comma between."""
    spans: list[str] = []

    def keep(m: re.Match) -> str:
        spans.append(m.group(1).replace("\n", " "))
        return f"\0{len(spans) - 1}\0"

    held = re.sub(SPAN, keep, joined)
    out = []
    for part in re.split(r"(?<=[.;!?])\s+|\n\s*\n|\n\s*(?=[-*+] |\d+\. )|\|", held):
        idx = [int(i) for i in re.findall(r"\0(\d+)\0", part)]
        passive = re.search(PASSIVE, part, re.I)  # (`x.txt` is appended to: the subject)
        verb = re.search(WRITES, part, re.I)
        after = []
        for m in re.finditer(r"\0(\d+)\0", part):
            if passive and m.end() <= passive.start():
                between = part[m.end() : passive.start()]
            elif not passive and verb and m.start() >= verb.end():
                between = part[verb.end() : m.start()]
            else:
                continue
            if "," not in between and len(re.sub(r"\0\d+\0", " ", between).split()) <= (
                4 if passive else 3
            ):
                after.append(m.group(1))
        out.append(
            (re.sub(r"\0\d+\0", " ", part), [spans[i] for i in idx], [spans[int(i)] for i in after])
        )
    return out


Rule = tuple  # (folder, pattern, negated, anchored, folders only)


def gitignored(root: str, files: list[str]) -> tuple[list[Rule], list[str]]:
    """The patterns of the tracked .gitignore files, in Git's order (a folder's file after its
    parents'): (folder, pattern, negated, anchored, folders only); and the patterns skipped, as
    Git skips them, for they are not valid."""
    rules, skipped = [], []
    for f in sorted((f for f in files if f.rsplit("/", 1)[-1] == ".gitignore"), key=len):
        base = f.rsplit("/", 1)[0] if "/" in f else ""
        for line in read(root, f).splitlines():
            line = line.rstrip()
            if not line or line.startswith("#"):
                continue
            neg = line.startswith("!")
            pat = line[1:] if neg else line
            folders = pat.endswith("/")
            pat = pat.rstrip("/")
            anchored = "/" in pat
            rx = ""
            i, pat = 0, pat.lstrip("/")
            while i < len(pat):
                if pat.startswith("**/", i):
                    rx, i = rx + "(?:.*/)?", i + 3
                elif pat.startswith("/**", i) and i + 3 == len(pat):
                    rx, i = rx + "(?:/.*)?", i + 3
                elif pat[i] == "*":
                    rx, i = rx + "[^/]*", i + 1
                elif pat[i] == "?":
                    rx, i = rx + "[^/]", i + 1
                elif re.match(CLASS, pat[i:]):
                    m = re.match(CLASS, pat[i:])
                    body = m.group(1)
                    body = "^" + body[1:] if body[:1] == "!" else body
                    for cls, chars in POSIX_CLASSES.items():
                        body = body.replace(cls, chars)
                    rx, i = rx + "[" + body + "]", i + m.end()
                else:
                    rx, i = rx + re.escape(pat[i]), i + 1
            if not pat:
                continue
            try:
                with warnings.catch_warnings():  # ("possible nested set": [[]x)
                    warnings.simplefilter("ignore", FutureWarning)
                    rules.append((base, re.compile(rx), neg, anchored, folders))
            except re.error:
                skipped.append(f"{f}: {line}")
    return rules, skipped


def ignored_at(path: str, folder: bool, rules: list[Rule]) -> int:
    """How many parts of path the first folder or file that Git ignores has (0: none); folder:
    whether the path names a folder."""
    parts = path.split("/")
    for k in range(1, len(parts) + 1):
        prefix, state = "/".join(parts[:k]), False
        is_folder = k < len(parts) or folder
        for base, rx, neg, anchored, folders in rules:
            if base and not prefix.startswith(base + "/"):
                continue
            if folders and not is_folder:
                continue
            rel = prefix[len(base) + 1 :] if base else prefix
            name = rel.rsplit("/", 1)[-1]
            if rx.fullmatch(rel if anchored else name):
                state = not neg
        if state:
            return k
    return 0


def table(text: str, header: str) -> str:
    """The lines of a TOML table, as far as the next table."""
    m = re.search(r"^\[" + re.escape(header) + r"\]\s*$(.*?)(?=^\[|\Z)", text, re.M | re.S)
    return m.group(1) if m else ""


def project_version(root: str, files: list[str], setup: str) -> str | None:
    for f in files:
        if re.fullmatch(r"(src/)?\w+/_version\.py", f):
            m = re.search(r'__version__\s*=\s*["\']([^"\']+)', read(root, f))
            if m:
                return m.group(1)
    pyproject = read(root, "pyproject.toml") or read(root, "python/pyproject.toml")
    m = re.search(r"^version\s*=\s*['\"](\d[^'\"]*)['\"]", table(pyproject, "project"), re.M)
    if not m:
        m = re.search(r"version\s*=\s*['\"](\d[^'\"]*)['\"]", setup)
    if not m:
        cmake = read(root, "CMakeLists.txt")
        m = re.search(r"project\([^)]*?VERSION\s+([\d.]+)", cmake, re.S)
    if not m:
        pom = read(root, "pom.xml").split("</parent>")[-1]
        m = re.search(r"<artifactId>[^<]+</artifactId>\s*<version>([^<]+)</version>", pom)
    return m.group(1) if m else None


def check(root: str, path: str, assume: list[str]) -> tuple[list[str], list[str], str]:
    """The findings, the notes and a one-line summary for the AGENTS.md at path."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    files, walked = tracked(root)
    fileset = set(files) | set(assume)
    bases = {os.path.basename(f) for f in files}
    dirs = {f.rsplit("/", i)[0] for f in fileset for i in range(1, f.count("/") + 1)}
    prose, inline, blocks, joined = split(text)
    # this check's own path: it runs, so it exists (also before its first commit)
    try:
        me = os.path.relpath(os.path.abspath(__file__), root).replace(os.sep, "/")
    except ValueError:  # (Windows: another drive, so not in the repository)
        me = "../"
    if not me.startswith("../"):
        fileset.add(me)
    lines = text.splitlines()
    ignore = set(" ".join(re.findall(IGNORE, text, re.S)).split())
    found: list[str] = []
    notes: list[str] = []

    def bad(code: str, what: str) -> None:
        if f"{code}: {what}" not in found:
            found.append(f"{code}: {what}")

    # ---- form
    if KEEP not in "\n".join(lines[:12]):
        bad("F1", f"the first 12 lines do not hold {KEEP!r}")
    heads = [ln.strip() for ln in prose.splitlines() if ln.startswith("#")]
    used: list[str] = []
    m = re.search(DECLARATION, text)
    if not m:
        bad("F2", "no line <!-- agents-md: template N; modules: ... --> (the modules, or none)")
    else:
        if m.group(1) not in TEMPLATE_VERSIONS:
            known = ", ".join(sorted(TEMPLATE_VERSIONS))
            bad("F2", f"template version {m.group(1)}: this check knows {known}")
        used = [w.strip(",") for w in m.group(2).split() if w.strip(",") != "none"]
        for name in used:
            if name not in MODULES:
                bad("F2", f"unknown module {name}: the modules are {', '.join(MODULES)}")
    chosen = {MODULES[n] for n in used if n in MODULES}
    pos = -1
    for h in ORDER:
        if h in MODULES.values() and h not in chosen:
            continue
        if h not in heads:
            bad("F2", f"heading missing: {h}")
        elif heads.index(h) < pos:
            bad("F2", f"heading out of order: {h}")
        else:
            pos = heads.index(h)
    for name, h in MODULES.items():
        if h in heads and name not in used:
            bad("F2", f"{h} is there, but the last line does not name the module {name}")
    size = len(text.encode("utf-8"))
    if len(lines) > MAX_LINES or size > MAX_BYTES:
        bad("F3", f"{len(lines)} lines, {size} bytes: over {MAX_LINES} lines or {MAX_BYTES} bytes")
    elif len(lines) > TARGET_LINES:
        notes.append(
            f"{len(lines)} lines: above the target of {TARGET_LINES} (fine for a reason the "
            f"commit gives, such as several interfaces; the limit is {MAX_LINES})"
        )
    for m in re.finditer(r"(?:^|[\s(\[])(@[\w./~-]+)", prose):
        bad("F4", f"{m.group(1)} outside code: put it in backticks")
    for name in FORBIDDEN:
        if name in fileset or os.path.exists(os.path.join(root, name)):
            first = (read(root, name).strip().splitlines() or [""])[0].strip()
            # (only the root's CLAUDE.md: an import resolves from the importing file's folder)
            if not (name == "CLAUDE.md" and first == "@AGENTS.md"):
                bad("F5", f"{name} exists: tools would read it in place of AGENTS.md")
    code: list[str] = []  # the tracked files that are not Markdown, read once, when needed

    def in_code(name: str) -> bool:
        if not code:
            limit = MAX_READ if walked else None
            texts = [
                read(root, f, limit) for f in files if not f.lower().endswith((".md", *BINARY))
            ]
            code.append("\n".join(texts))
        pat = r"(?<![A-Za-z0-9_])" + re.escape(name) + r"(?![A-Za-z0-9_])"
        return re.search(pat, code[0]) is not None

    pyproject_text = read(root, "pyproject.toml") or read(root, "python/pyproject.toml")
    setup_text = read(root, "python/setup.py") or read(root, "setup.py")
    site = os.environ.get("AGENTS_MD_SITE_PATTERN")
    checks = [(re.compile(p), what) for p, what in PRIVATE]
    public: set[str] = set()  # the project's own public names, which a site's name may be in
    if site:
        try:
            checks.append((re.compile(site, re.I), "a site's own name"))
        except re.error as e:
            raise UsageError(f"AGENTS_MD_SITE_PATTERN is not a regular expression: {e}") from e
        site_rx = checks[-1][0]

        def plain(name: str) -> bool:
            """Whether the site's pattern matches the name in full, or each of its parts: such
            a name is never public (it would let the site's name stand anywhere)."""
            parts = [p for p in re.split(r"[./_-]", name) if p]
            return bool(site_rx.fullmatch(name)) or all(site_rx.fullmatch(p) for p in parts)

        for f in files:
            if f.endswith((".java", ".kt", ".groovy", ".scala")):
                m = re.search(r"^\s*package\s+([\w.]+)", read(root, f, MAX_READ), re.M)
                public |= {m.group(1)} if m and not plain(m.group(1)) else set()
            m = re.fullmatch(r"(?:src/|python/)?([A-Za-z_]\w*)/__init__\.py", f)
            public |= {m.group(1)} if m and not plain(m.group(1)) else set()
        # the names the repository declares: a public comment may name one of these only
        declared = set(public)
        declared |= set(
            re.findall(r'^name\s*=\s*["\']([^"\']+)', table(pyproject_text, "project"), re.M)
        )
        declared |= set(re.findall(r"\bname\s*=\s*[\"']([^\"']+)[\"']", setup_text))
        pom_text = read(root, "pom.xml").split("</parent>")[-1]
        declared |= set(re.findall(r"<(?:groupId|artifactId)>\s*([^<\s]+)\s*<", pom_text))
        for name in " ".join(re.findall(PUBLIC, text, re.S)).split():
            if plain(name):
                bad("F6", f"public {name}: the site's pattern matches it in full")
            elif name in declared:
                public.add(name)
            else:
                bad(
                    "F6",
                    f"public {name}: not a name the repository declares (a package, "
                    "pyproject's or setup.py's name, pom.xml's groupId or artifactId)",
                )

    def own_name(m: re.Match) -> bool:
        """Whether a site's name is inside one of the project's public names, as a whole
        dotted or slashed part of the word that holds it."""
        a, b = m.span()
        while a > 0 and re.match(r"[\w./-]", text[a - 1]):
            a -= 1
        while b < len(text) and re.match(r"[\w./-]", text[b]):
            b += 1
        word, lo, hi = text[a:b], m.start() - a, m.end() - a
        for name in public:
            for form in {name, name.replace(".", "/")}:
                for o in re.finditer(r"(?<![\w-])" + re.escape(form) + r"(?![\w-])", word):
                    longer = o.end() - o.start() > hi - lo
                    if longer and o.start() <= lo and hi <= o.end():
                        return True
        return False

    for pat, what in checks:
        for m in pat.finditer(text):
            if what == "an e-mail address" and m.group(0) in ignore:
                continue
            if what == "a site's own name" and own_name(m):
                continue
            bad("F6", f"{what}: {m.group(0)!r}")

    # ---- references
    def is_path(tok: str) -> bool:
        if not re.fullmatch(r"[A-Za-z0-9_.\-/]+", tok) or tok in NOT_OURS or tok in FORBIDDEN:
            return False
        if tok.startswith(("/", "-", "..", ".[")) or re.fullmatch(r"\.\w+", tok):
            return False  # (`.md` alone is an extension, not a file)
        return "/" in tok or ("." in tok and tok.rsplit(".", 1)[-1] in EXTS)

    def present(t: str) -> bool:
        return t in fileset or t in dirs or ("/" not in t and t in bases)

    words = [w for tok in inline for w in tok.split()]
    sh_lines = [ln for lang in COMMANDS for ln in blocks.get(lang, [])]
    sh = [w.strip("\"'") for ln in sh_lines for w in ln.split()]

    # build and run outputs: what the file's command lines write. An output in a folder that
    # holds tracked files is that path alone; else it is a folder of outputs, with what is in it
    outputs: set[str] = set()  # folders of outputs
    output_files: set[str] = set()  # outputs alone
    for ln in sh_lines + inline:
        line = re.split(r"\s#", " " + ln, maxsplit=1)[0]
        for part in re.split(r"&&|\|\||[|;]", line):
            ws = [w.strip("\"'") for w in part.split()]
            i = 0
            while i < len(ws) and re.fullmatch(r"[A-Za-z_]\w*=\S*", ws[i]):
                i += 1
            prog = os.path.basename(ws[i]) if i < len(ws) else ""
            if re.fullmatch(r"python3?(\.\d+)?", prog) and ws[i + 1 : i + 2] == ["-m"]:
                prog = ws[i + 2] if i + 2 < len(ws) else ""
            prog = re.sub(r"^pip3(\.\d+)?$", "pip", prog)
            opts = OUTPUT_OPTS.get(prog, ()) + OUTPUT_ANY
            for j, w in enumerate(ws):
                out = ""
                if w in (">", ">>", "2>", "&>") and j + 1 < len(ws):
                    out = ws[j + 1]
                elif re.fullmatch(r"(?:2|&)?>>?[^>&].*", w):
                    out = re.sub(r"^(?:2|&)?>>?", "", w)
                elif w in opts and j + 1 < len(ws):
                    out = ws[j + 1]
                else:
                    for o in opts:
                        if o.startswith("-D"):  # -DNAME=value, -DNAME:PATH=value
                            glued = re.escape(o) + r"(?::\w+)?="
                        else:  # -Bbuild, --prefix=install
                            glued = re.escape(o) + ("" if len(o) == 2 else "=")
                        m = re.fullmatch(glued + r"(\S+)", w)
                        if m:
                            out = m.group(1)
                            break
                out = re.sub(r"^\./", "", out).rstrip("/")
                if not out or out.startswith(("/", "$", "<", "-", "~", "&")) or present(out):
                    continue
                parents = [out.rsplit("/", k)[0] for k in range(1, out.count("/") + 1)]
                (output_files if any(p in dirs for p in parents) else outputs).add(out)
    rules, skipped = gitignored(root, files)
    for line in skipped:
        notes.append(f"a .gitignore pattern that is not valid, skipped as Git skips it: {line}")
    ignored_dirs: list[set[str]] = []  # the folders with a tracked file that the rules ignore

    def gitignore_hides(t: str, folder: bool) -> bool:
        """Whether t is a path that Git ignores, in a folder that holds no tracked file Git
        would ignore, and not a folder that holds tracked files."""
        k = ignored_at(t, folder, rules)
        if not k:
            return False
        if k < t.count("/") + 1:  # a folder above it is ignored
            return "/".join(t.split("/")[:k]) not in dirs
        if not ignored_dirs:
            ignored_dirs.append(
                {
                    f.rsplit("/", 1)[0] if "/" in f else ""
                    for f in files
                    if ignored_at(f, False, rules)
                }
            )
        return (t.rsplit("/", 1)[0] if "/" in t else "") not in ignored_dirs[0]

    # a file (a bare name, no folder) named after a verb of writing in a clause of prose
    written: set[str] = set()
    for _, _, after in clauses(joined):
        for s in after:
            for w in s.split():
                w = w.rstrip(".,:;)").lstrip("(")
                ext = w.rsplit(".", 1)[-1].lower() if "." in w else ""
                if is_path(w) and "/" not in w and ext not in SOURCE_EXTS | {"md"}:
                    # (never a near-miss of a tracked file's name: that is a typo of it)
                    if not difflib.get_close_matches(w, bases, n=1, cutoff=0.8):
                        written.add(w)

    def check_path(tok: str, where: str) -> None:
        tok = tok.rstrip(".,:;)").lstrip("(")
        if tok in ignore or not is_path(tok):
            return
        t = re.sub(r"^\./", "", tok.rstrip("/"))
        if present(t) or tok in written or t in output_files:
            return
        if any(t == o or t.startswith(o + "/") for o in outputs):
            return
        if gitignore_hides(t, tok.endswith("/")):
            return
        bad("R1", f"{tok} ({where}) is not in the repository")

    for w in words:
        check_path(w, "inline code")
    for w in sh:
        check_path(w, "a command")
    for ln in blocks.get("text", []):
        if ln.strip() and "<" not in ln.split()[0]:
            check_path(ln.split()[0], "the layout")

    for w in sorted(set(words + sh)):
        m = re.fullmatch(ENV_TOKEN, w)
        if m and m.group(1) not in ignore | COMMON_ENV and not in_code(m.group(1)):
            bad("R2", f"environment variable {m.group(1)} is named in no tracked file but Markdown")

    packages: dict[str, str] = {}  # the repository's own Python packages: name -> folder
    for f in files:
        m = re.fullmatch(r"((?:src/|python/)?([A-Za-z_]\w*))/__init__\.py", f)
        if m:
            packages.setdefault(m.group(2), m.group(1))

    def missing(dotted: str) -> bool:
        """Whether a dotted name of one of the repository's packages is not found in it."""
        parts = dotted.split(".")
        if parts[0] not in packages or dotted in ignore:
            return False
        base = packages[parts[0]]
        for i, part in enumerate(parts[1:], 1):
            if f"{base}/{part}/__init__.py" in fileset:
                base = f"{base}/{part}"
                continue
            if f"{base}/{part}.py" in fileset:
                rest, source = parts[i + 1 :], read(root, f"{base}/{part}.py")
            else:
                rest, source = [part], read(root, f"{base}/__init__.py")
            return bool(rest) and not re.search(r"\b" + re.escape(rest[0]) + r"\b", source)
        return False

    for m in re.finditer(r"python3? -m ([A-Za-z_][\w.]*)", text):
        if missing(m.group(1)):
            bad("R3", f"python -m {m.group(1)}: no such module in the repository")
    for w in sorted(set(words)):
        w = w.rstrip(".,:;)")
        if re.fullmatch(DOTTED, w) and not is_path(w) and missing(w):
            bad("R3", f"{w} is not found in the package's sources")
    for ln in blocks.get("python", []):
        m = re.match(r"\s*from ([\w.]+) import ([\w, ]+)", ln)
        for name in m.group(2).replace(" ", "").split(",") if m else []:
            if name and missing(f"{m.group(1)}.{name}"):
                bad("R3", f"from {m.group(1)} import {name}: not found in the package's sources")

    pyproject = read(root, "pyproject.toml") or read(root, "python/pyproject.toml")
    setup = read(root, "python/setup.py") or read(root, "setup.py")
    m = re.search(
        r"^markers\s*=\s*\[(.*?)\]", table(pyproject, "tool.pytest.ini_options"), re.M | re.S
    )
    markers = set(re.findall(r'^\s*["\'](\w+)\s*:', m.group(1), re.M)) if m else set()
    optional = table(pyproject, "project.optional-dependencies")
    extras = set(re.findall(r"^(\w[\w-]*)\s*=", optional, re.M))
    m = re.search(r"extras_require\s*=\s*\{(.*?)\}", setup, re.S)
    extras |= set(re.findall(r"['\"]([\w-]+)['\"]\s*:", m.group(1))) if m else set()
    scripts = set(re.findall(r"^([\w-]+)\s*=", table(pyproject, "project.scripts"), re.M))
    scripts |= set(re.findall(r"['\"]([\w-]+)\s*=\s*[\w.]+:\w+['\"]", setup))
    workflows = {
        os.path.basename(f) for f in files if re.fullmatch(r"\.github/workflows/[^/]+\.ya?ml", f)
    }

    for m in re.finditer(r"pytest[^\n`|]*? -m (\w+)", text):
        if markers and m.group(1) not in markers | ignore:
            bad("R4", f"pytest marker {m.group(1)} is not declared")
    # extras: in pip install commands (command lines and inline code)
    installs = [ln for ln in sh_lines + inline if re.search(r"\bpip3? install\b", ln)]
    used_extras = set()  # the extras of the repository's own distribution, or of a path to it

    def dist(name: str) -> str:
        return re.sub(r"[-_.]+", "-", name).lower()

    own = {
        dist(n)
        for n in re.findall(r'^name\s*=\s*["\']([^"\']+)', table(pyproject, "project"), re.M)
    }
    own |= {dist(n) for n in re.findall(r"\bname\s*=\s*[\"']([^\"']+)[\"']", setup)}
    for ln in installs:
        rest = re.split(r"\bpip3? install\b", ln, maxsplit=1)[1]
        for m in re.finditer(r"(?<![\w./-])([A-Za-z0-9_./-]+)\[([A-Za-z0-9_,-]+)\]", rest):
            target = m.group(1)
            a_path = target.startswith(".") or "/" in target
            if a_path or dist(target) in own:  # (another package's extras are not ours)
                used_extras |= set(m.group(2).split(","))
    for e in sorted(used_extras):
        if extras and e not in extras | ignore:
            bad("R4", f"pip extra [{e}] is not declared")
    build_names = ("CMakeLists.txt", ".cmake", "pyproject.toml", "setup.py")
    build = "\n".join(read(root, f) for f in files if f.endswith(build_names))
    pom = read(root, "pom.xml")
    cmake_words = [w.strip("\"'") for ln in sh_lines + inline if "cmake" in ln for w in ln.split()]
    for w in sorted(set(cmake_words)):
        m = re.fullmatch(r"-D([A-Za-z_]\w*)(?::\w+)?(?:=.*)?", w)
        name = m.group(1) if m else ""
        if m and name not in ignore | COMMON_ENV and not name.startswith("CMAKE_"):
            if not re.search(r"\b" + re.escape(name) + r"\b", build + pom):
                bad("R4", f"-D{name}: no such CMake option or variable")
    for w in sorted(set(sh + words)):
        m = re.fullmatch(r"-P(\w+)", w)
        if m and pom and f"<id>{m.group(1)}</id>" not in pom:
            bad("R4", f"-P{m.group(1)}: no such Maven profile")

    # options of the project's own commands (R5)
    commands = set(scripts)
    for f in files:
        if f.endswith(("CMakeLists.txt", ".cmake")):
            cm = read(root, f)
            for m in re.finditer(r"add_executable\(\s*([A-Za-z_][\w.+-]*)([^)]*)\)", cm):
                links = re.findall(
                    r"target_link_libraries\(\s*" + re.escape(m.group(1)) + r"\b([^)]*)\)", cm
                )
                # (a test or benchmark binary takes its framework's options: --gtest_filter)
                in_test = TEST_DIRS | {"bench", "benchmark", "benchmarks"}
                if in_test & set(f.lower().split("/")[:-1]):
                    continue
                if not re.search(TEST_TARGET, m.group(2) + " ".join(links)):
                    commands.add(m.group(1))
    sources_from = [p.rstrip("/") for p in " ".join(re.findall(OPTIONS_FROM, text, re.S)).split()]

    def under(f: str, p: str) -> bool:
        return f == p or f.startswith(p + "/")

    if sources_from:
        src = [f for f in files if any(under(f, p) for p in sources_from)]
        for p in sources_from:
            if not any(under(f, p) for f in fileset):
                bad("R5", f"options-from {p} is not in the repository")
    else:
        src = [
            f
            for f in files
            if not f.lower().endswith((".md", *BINARY))
            and not TEST_DIRS & set(f.lower().split("/")[:-1])
            and os.path.basename(f) != os.path.basename(__file__)
            and f != me
        ]
    option_text: list[str] = []  # the option sources, read once, when needed

    def is_command(ws: list[str]) -> int:
        """How many words of ws name one of the project's commands (0: none), after any
        VAR=value assignments."""
        i = 0
        while i < len(ws) and re.fullmatch(r"[A-Za-z_]\w*=\S*", ws[i]):
            i += 1
        if i >= len(ws):
            return 0
        if os.path.basename(ws[i]) in commands:
            return i + 1
        python_m = re.fullmatch(r"python3?(\.\d+)?", ws[i]) and ws[i + 1 : i + 2] == ["-m"]
        if python_m and len(ws) > i + 2 and ws[i + 2].split(".")[0] in packages:
            return i + 3
        return 0

    # a subcommand: a word that follows one of the commands somewhere in the file's code
    subcommands = set()
    for line in sh_lines + inline:
        ws = [w.strip("\"'") for w in line.split()]
        n = is_command(ws)
        if n and len(ws) > n and re.fullmatch(r"[a-z][\w-]*", ws[n]):
            subcommands.add(ws[n])
    options: set[str] = set()
    spans = set(inline)
    # an option alone (`--name N`) counts in a clause with a span that starts with a command
    beside_command: set[str] = set()
    for _, spans_of, _ in clauses(joined):
        lead = [[w.strip("\"'") for w in s.split()] for s in spans_of]
        if any(is_command(ws) or (ws[:1] and ws[0] in subcommands) for ws in lead):
            beside_command |= set(spans_of)
    for line in sh_lines + inline:
        ln = re.split(r"\s#", " " + line, maxsplit=1)[0]  # a comment ends the line
        alone = (
            line in beside_command and len(line.split()) <= 2 and line.startswith("--")
        )  # `--name N`
        for part in re.split(r"&&|\|\||[|;]", ln):
            ws = [w.strip("\"'") for w in part.split()]
            n = is_command(ws) or (1 if line in spans and ws[:1] and ws[0] in subcommands else 0)
            take = ws[n:] if n else (ws if alone else [])
            if take and commands:
                for w in take:
                    m = re.fullmatch(r"--([A-Za-z][\w-]*)(?:=.*)?", w)
                    options |= {m.group(1)} if m else set()

    def has_option(name: str) -> bool:
        if name == "help":  # (every option parser gives it)
            return True
        if not option_text:
            option_text.append("\n".join(read(root, f, MAX_READ if walked else None) for f in src))
        t = option_text[0]
        if re.search(r"(?<![\w-])--" + re.escape(name) + r"(?![\w-])", t):
            return True
        if re.search(r"[\"']" + re.escape(name) + r"[\"']", t):
            return True
        if "-" in name and re.search(r"(?<!\w)" + re.escape(name.replace("-", "_")) + r"(?!\w)", t):
            return True
        return name.startswith("no-") and has_option(name[3:])

    for name in sorted(options):
        if f"--{name}" not in ignore and not has_option(name):
            bad("R5", f"--{name} is given to the project's commands; no option source has it")

    # Java system properties, and the dotted keys of the settings table (R5)
    sources: list[str] = []  # read once, when needed

    def in_sources(name: str, prefix: bool) -> bool:
        if not sources:
            own = [f for f in files if f.startswith("src/") or f in JAVA_BUILD]
            if not any(f.startswith("src/") for f in files):
                own = files
            limit = MAX_READ if walked else None
            texts = [read(root, f, limit) for f in own if not f.lower().endswith((".md", *BINARY))]
            sources.append("\n".join(texts))
        end = r"\." if prefix else r"(?![\w.-])"
        return re.search(r"(?<![\w.-])" + re.escape(name) + end, sources[0]) is not None

    properties = set()
    given = set()  # the -D words, but on the command lines of a build tool (mvn, gradle)
    for ln in sh_lines + inline:
        for part in re.split(r"&&|\|\||[|;]", re.split(r"\s#", " " + ln, maxsplit=1)[0]):
            ws = [w.strip("\"'").rstrip(".,:;)") for w in part.split()]
            i = 0
            while i < len(ws) and re.fullmatch(r"[A-Za-z_]\w*=\S*", ws[i]):
                i += 1
            if ws and os.path.basename(ws[min(i, len(ws) - 1)]) not in BUILD_TOOLS:
                given |= {w for w in ws if w.startswith("-D")}
    for w in sorted(given):
        m = re.fullmatch(PROPERTY, w)
        name = m.group(1) if m else ""
        known = name.startswith(KNOWN_PROPERTIES) or name in KNOWN_PROPERTY_NAMES
        if m and name not in ignore and not known:
            properties.add(name)
            if not in_sources(name, False):
                bad("R5", f"-D{name}: no such system property in the sources")
    keys, inside = [], False
    for ln in text.splitlines():
        if ln.startswith("#"):
            inside = ln.strip() == SETTINGS
        elif inside and ln.startswith("|"):
            keys += re.findall(r"`([^`]+)`", ln.strip("|").split("|")[0])
    for k in keys:
        prefix = k.endswith(".*")
        name = k[:-2] if prefix else k
        ext = name.rsplit(".", 1)[-1]
        if not re.fullmatch(DOTTED, name) or {name, k} & ignore or is_path(name) or ext in EXTS:
            continue  # (a file's name; R1 checks it)
        if name.split(".")[0] in packages:
            continue  # (a dotted name of the repository's Python package: R3 checks it)
        properties.add(name)
        if not in_sources(name, prefix):
            bad("R5", f"{k}: no such setting or preference key in the sources")

    # ---- closed sets
    named = set(words + sh) | {w.rstrip(".,:;)") for w in words + sh} | used_extras
    named |= {w.split("[")[0].strip("\"'") for w in words + sh if "[" in w}
    declared = (("console script", scripts), ("pip extra", extras), ("pytest marker", markers))
    for kind, names in declared:
        for name in sorted(names - named - ignore):
            bad("C1", f"{kind} {name} is declared in the repository and not named in the file")
    for name in sorted(workflows):
        if name not in text:
            bad("C1", f"workflow {name} is not named in the file")
    version = project_version(root, files, setup)
    m = re.search(r"Checked against release `([^`]+)`", text)
    if version and "dev" not in version:
        if not m:
            bad("C2", f'no "Checked against release `{version}`" line')
        elif m.group(1).lstrip("v") != version:
            bad("C2", f"checked against release {m.group(1)}, but the version is {version}")

    summary = (
        f"check {CHECK_VERSION}{', walk mode' if walked else ''}; "
        f"{len(lines)} lines, {size} bytes; modules: {' '.join(used) or 'none'}; "
        f"version {version}; {len(scripts)} scripts, {len(extras)} extras, "
        f"{len(markers)} markers, {len(workflows)} workflows, {len(options)} options, "
        f"{len(properties)} properties"
    )
    return found, notes, summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Check AGENTS.md against the repository (Python 3.8 or newer, the standard "
        "library alone).",
        epilog="AGENTS_MD_SITE_PATTERN: a regular expression of a site's own names (hosts, "
        "paths, people), matched without regard to case; kept outside the repository.",
    )
    ap.add_argument("--root", default=".", help="the repository's root (default: here)")
    ap.add_argument("--file", default="AGENTS.md", help="the file (default: AGENTS.md there)")
    ap.add_argument("--assume", nargs="*", default=[], help="paths taken as present")
    ap.add_argument("-q", action="store_true", help="print the findings only")
    a = ap.parse_args(argv)
    root = os.path.abspath(a.root)
    path = a.file if os.path.isabs(a.file) else os.path.join(root, a.file)
    try:
        found, notes, summary = check(root, path, a.assume)
    except (OSError, UsageError) as e:
        print(f"check_agents_md: {e}", file=sys.stderr)
        return 2
    if not a.q:
        print(f"{os.path.basename(path)}: {summary}")
        for n in notes:
            print(f"note: {n}")
    for f in found:
        print(f)
    print("no findings" if not found else f"{len(found)} finding(s)")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
