import re
import logging
from typing import List, Dict, Optional, Union
from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from datetime import datetime

# Configure logging (same style as data_cleaner.py)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# UPSC_POLITY_SEPARATORS = [
    # -------------------------------------------------------------------------
    # LEVEL 1: CHAPTER/MAJOR SECTION BREAKS (Highest Priority)
    # -------------------------------------------------------------------------
    # These create the biggest breaks - at chapter boundaries
    
    # "\nChapter ",           # "Chapter One", "Chapter 1", etc.
    # "\nCHAPTER ",           # ALL CAPS variant
    
    # -------------------------------------------------------------------------
    # LEVEL 2: PARAGRAPH BREAKS (Most Important!)
    # -------------------------------------------------------------------------
    # Most PDFs have double newlines between paragraphs
    # This is the MOST COMMON and USEFUL separator
    
    # "\n\n\n",               # Triple newline (major section break)
    # "\n\n",                 # Double newline (standard paragraph break)
    
    # -------------------------------------------------------------------------
    # LEVEL 3: NCERT SPECIAL SECTIONS
    # -------------------------------------------------------------------------
    # NCERT books have special boxes that should stay together
    
    # "\nActivity\n",             # Activity boxes
    # "\nCheck your progress\n",  # Self-assessment sections
    # "\nREAD A CARTOON\n",       # Cartoon analysis sections
    # "\nExercises\n",            # End of chapter exercises
    # "\nINTRODUCTION\n",         # Introduction section
    # "\nCONCLUSION\n",           # Conclusion section
    
    # -------------------------------------------------------------------------
    # LEVEL 4: CONSTITUTIONAL/LEGAL REFERENCES (Laxmikanth)
    # -------------------------------------------------------------------------
    # Each Article should ideally be its own chunk or stay together
    
    # "\nArticle ",           # "Article 14", "Article 15", etc.
    # "\nArt ",               # Abbreviated form
    # "\nPart ",              # "Part III", "Part IV", etc.
    # "\nPart-",              # Alternative format "Part-III"
    # "\nSchedule ",          # Constitutional schedules
    
    # -------------------------------------------------------------------------
    # LEVEL 5: NUMBERED/LETTERED LISTS
    # -------------------------------------------------------------------------
    # Keep list items together, but split between items if needed
    
    # "\n(a) ", "\n(b) ", "\n(c) ", "\n(d) ", "\n(e) ",   # Lettered lists
    # "\n(i) ", "\n(ii) ", "\n(iii) ", "\n(iv) ", "\n(v) ",  # Roman numerals
    # "\n(1) ", "\n(2) ", "\n(3) ", "\n(4) ", "\n(5) ",   # Numbered lists
    
    # -------------------------------------------------------------------------
    # LEVEL 6: BULLET POINTS (Common in Laxmikanth)
    # -------------------------------------------------------------------------
    
    # "\n• ",                 # Standard bullet
    # "\n√ ",                 # Checkmark bullet (Laxmikanth style)
    # "\n● ",                 # Filled circle
    # "\n○ ",                 # Empty circle
    # "\n- ",                 # Dash as bullet
    # "\n* ",                 # Asterisk as bullet
    # "\n► ",                 # Arrow bullet
    
    # -------------------------------------------------------------------------
    # LEVEL 7: LINE BREAKS
    # -------------------------------------------------------------------------
    
    # "\n",                   # Single newline
    
    # -------------------------------------------------------------------------
    # LEVEL 8: SENTENCE ENDINGS
    # -------------------------------------------------------------------------
    # If paragraph is still too big, split at sentence boundaries
    
    # "।\n",                  # Hindi Purna Viram + newline
    # "।",                    # Hindi Purna Viram alone
    # ". ",                   # English period + space
    # "? ",                   # Question mark + space
    # "! ",                   # Exclamation + space
    
    # -------------------------------------------------------------------------
    # LEVEL 9: CLAUSE SEPARATORS
    # -------------------------------------------------------------------------
    
    # "; ",                   # Semicolon (common in legal text)
    # ": ",                   # Colon (definitions)
    # "— ",                   # Em dash (Laxmikanth definitions)
    # " – ",                  # En dash
    
    # # -------------------------------------------------------------------------
    # # LEVEL 10: LAST RESORT
    # # -------------------------------------------------------------------------
    
    # ", ",                   # Comma
    # " ",                    # Space (splits into words)
    # "",                     # Empty (splits into characters - AVOID!)
# ]


UPSC_POLITY_SEPARATORS= [
    "\nChapter ", "\nCHAPTER ",
    "\n\n\n", "\n\n",
    "\nActivity\n", "\nExercises\n", "\nINTRODUCTION\n", "\nCONCLUSION\n",
    "\nArticle ", "\nPart ", "\nSchedule ",
    "\n(1) ", "\n(a) ", "\n• ",
    "\n", ". ", "? ", "! ",
    "; ", ": ", "— "
]

@dataclass
class SplittingResult:
    """Result of text splitting operation"""
    input_documents: int = 0
    output_chunks: int = 0
    filtered_out: int = 0
    total_characters: int = 0
    avg_chunk_size: float = 0
    min_chunk_size: int = 0
    max_chunk_size: int = 0

    def summary(self) -> str:
        return (
            f"Input: {self.input_documents} docs → Output: {self.output_chunks} chunks | "
            f"Avg size: {self.avg_chunk_size:.0f} chars | "
            f"Filtered: {self.filtered_out} small chunks"
        )


class UPSCTextSplitter:
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
        min_chunk_size: int = 50,
        separators: Optional[List[str]] = None,
        keep_separator: bool = True,
    ):
        """
        Initialize the text splitter.

        Args:
            chunk_size: Target size of each chunk in characters.
                    - 800-1000: Good for factual content (Laxmikanth)
                    - 1000-1200: Good for conceptual content (NCERT)
                    Default: 1000 characters (~250 tokens)

            chunk_overlap: Number of characters to overlap between chunks.
                        This prevents losing context at chunk boundaries.
                        Recommended: 10-15% of chunk_size
                        Default: 150 characters (15%)

            min_chunk_size: Minimum size to keep a chunk.
                        Chunks smaller than this are filtered out.
                        Default: 50 characters

            separators: Custom list of separators. If None, uses
                    UPSC_POLITY_SEPARATORS optimized for NCERT/Laxmikanth.

            keep_separator: Whether to keep separators in the output chunks.
                        Default: True (helps with context)
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size
        self.separators = separators if separators else UPSC_POLITY_SEPARATORS
        self.keep_separator = keep_separator

        # Create the LangChain splitter
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=self.separators,
            is_separator_regex=False,
            keep_separator=keep_separator,
        )

        # For tracking results

    def split_and_enrich(self, documents: list[Document]) -> list[Document]:
        """
        Split each cleaned Document into chunks and propagate metadata.

        Parameters
        ----------
        documents : list[Document]
            Cleaned LangChain documents with base metadata.

        Returns
        -------
        list[Document]
            Chunked documents ready for embedding.
        """
        all_chunks = []
        for doc in documents:
            # Split document text into smaller chunks
            chunks = self._splitter.split_text(doc.page_content)
            base_meta = doc.metadata.copy()

            for idx, chunk_text in enumerate(chunks):
                # Build enriched metadata for each chunk
                meta = {
                    **base_meta,
                    "chunk_id": idx,
                    "chunk_size": len(chunk_text),
                    "created_at": datetime.utcnow().isoformat(),
                }
                all_chunks.append(Document(page_content=chunk_text, metadata=meta))

        print(f"✅ Split {len(documents)} documents into {len(all_chunks)} chunks.")
        logger.info(
            f"UPSCTextSplitter initialized: "
            f"chunk_size={self.chunk_size}, overlap={self.chunk_overlap} ({self.chunk_overlap/self.chunk_size*100:.1f}%), "
            f"min_size={self.min_chunk_size}, separators={len(self.separators)}"
        )
        return all_chunks
