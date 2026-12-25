"""Load Markdown sections as individually retrievable chunks."""

import re
from dataclasses import dataclass
from pathlib import Path

MAX_CHUNK_CHARS = 1600


@dataclass(frozen=True)
class Chunk:
    id: str
    filename: str
    title: str
    section: str
    text: str

    @property
    def embedding_text(self) -> str:
        return f"title: {self.title} / {self.section} | text: {self.text}"

    @property
    def paragraphs(self) -> tuple[str, ...]:
        return tuple(self.text.split("\n\n"))


def load_chunks(directory: Path) -> tuple[Chunk, ...]:
    """Read short Markdown files with one title and one chunk per section."""
    chunks = []
    for path in sorted(directory.glob("*.md")):
        heading, _, body = path.read_text(encoding="utf-8").strip().partition("\n")
        if not heading.startswith("# ") or not heading[2:].strip():
            raise ValueError(f"{path.name} needs a Markdown title starting with '# '.")
        title = heading[2:].strip()
        intro, *sections = re.split(r"^##[ \t]+(.+)$", body, flags=re.MULTILINE)
        headings_and_bodies = [("Overview", intro), *zip(sections[::2], sections[1::2])]

        for ordinal, (section, content) in enumerate(headings_and_bodies):
            if not content.strip():
                continue
            # Rejoin wrapped lines while preserving paragraph boundaries for verification.
            paragraphs = re.split(r"\n(?:[ \t]*\n)+", content.strip())
            text = "\n\n".join(" ".join(paragraph.split()) for paragraph in paragraphs)
            if len(text) > MAX_CHUNK_CHARS:
                raise ValueError(f"Split the section '{section.strip()}' in {path.name} into shorter sections.")
            chunks.append(Chunk(f"{path.stem}:{ordinal}", path.name, title, section.strip(), text))

    if not chunks:
        raise ValueError(f"No nonempty Markdown sections found in {directory.name}.")
    return tuple(chunks)
