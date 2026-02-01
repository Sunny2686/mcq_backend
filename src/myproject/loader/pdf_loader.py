from __future__ import annotations

import os
import re
import logging
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
from dataclasses import dataclass, field
# from concurrent.futures import ProcessPoolExecutor, as_completed
from langchain_core.documents import Document
from langchain_community.document_loaders import PyMuPDFLoader, UnstructuredPDFLoader
from keybert import KeyBERT
# from langchain_openai import ChatOpenAI
from myproject.prompt_template.page_summary_template import summary_prompt
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# llm = ChatOpenAI(
#         model="gpt-4o-mini",
#         temperature=0.2,
#     )

@dataclass
class LoadingResult:
    """Result of PDF loading operation"""
    total_files: int = 0
    processed_files: int = 0
    failed_files: int = 0
    total_pages: int = 0
    errors: List[Dict[str, str]] = field(default_factory=list)
    
    def summary(self) -> str:
        return (
            f"Processed: {self.processed_files}/{self.total_files} files | "
            f"Chunks: {self.total_pages} | Failed: {self.failed_files}"
        )


class PdfDocumentLoader:

    def __init__(
        self,
        main_folder: str | Path,
    ):
        self.main_folder = Path(main_folder)
        self.loading_result = LoadingResult()
        # ADDED: Store chapter information per book
        if not self.main_folder.exists():
            raise FileNotFoundError(f"Folder not found: {self.main_folder}")

    def _discover_pdfs(self) -> List[Dict[str, Any]]:
        """
        Discover all PDF files in folder structure.
        
        Returns:
            List of dicts with file_path, subject, book info
        """
        pdfs = []

        for subject_folder in self.main_folder.iterdir():
            if not subject_folder.is_dir() or subject_folder.name.startswith('.'):
                continue

            for book_folder in subject_folder.iterdir():
                if not book_folder.is_dir() or book_folder.name.startswith('.'):
                    continue

                for pdf_file in book_folder.glob("*.pdf"):
                    name_only = pdf_file.name.replace(".pdf", "")
                    # split on first underscore
                    part1, part2 = name_only.split("_", 1)
                    pdfs.append({
                        "file_path": pdf_file,
                        "subject": subject_folder.name,
                        "book": book_folder.name,
                        "file_name": pdf_file.name,
                        "chapter": part1,
                        "topic": part2
                    })

        logger.info(f"Discovered {len(pdfs)} PDF files")
        return pdfs

    def _load_single_pdf(self, pdf_info: Dict[str, Any]) -> List[Document]:
        """
        Load a single PDF file.
        
        Args:
            pdf_info: Dict with file_path, subject, book, file_name
            
        Returns:
            List of raw Document pages with metadata
        """
        file_path = pdf_info["file_path"]

        loader = PyMuPDFLoader(str(file_path))
        pages = loader.load()
        # Enrich metadata for each page
        for page in pages:
            name_only = pdf_info["file_name"].replace(".pdf", "")
            parts = name_only.split("_", 1)
            # split on first underscore
            if len(parts) == 2:
                part1, part2 = name_only.split("_", 1)
            else:
                part1, part2 = "Unknown", "Unknown"
            # page_summary = llm.invoke(summary_prompt.format(page_content=page.page_content))
            # print(page_summary.content)
            # # page.metadata["page_summary"] = page_summary
            page.metadata.update({
                "subject": pdf_info["subject"],
                "book_title": pdf_info["book"],
                "file_name": pdf_info["file_name"],
                "chapter": part1,
                "topic": part2,
                "relevance_domain": "UPSC-Polity-Static",
                "source_type": "text book PDF",
            })

        return pages

    def load(self) -> List[Document]:
        """
        Load all PDFs from folder structure.
        
        Returns:
            List of raw Document pages with metadata
        """
        self.result = LoadingResult()
        all_documents = []

        pdfs = self._discover_pdfs()
        self.result.total_files = len(pdfs)

        if not pdfs:
            logger.warning("No PDF files found")
            return []

        for i, pdf_info in enumerate(pdfs, 1):
            try:
                pages = self._load_single_pdf(pdf_info)
                all_documents.extend(pages)

                self.result.processed_files += 1
                self.result.total_pages += len(pages)

                # logger.info(
                #     f"[{i}/{len(pdfs)}] {pdf_info['subject']}/{pdf_info['book']}/"
                #     f"{pdf_info['file_name']} -> {len(pages)} pages"
                # )

            except Exception as e:
                self.result.failed_files += 1
                self.result.errors.append({
                    "file": str(pdf_info["file_path"]),
                    "error": str(e)
                })
                logger.error(f"Failed to load {pdf_info['file_name']}: {e}")

        logger.info(f"Loading complete: {self.result.summary()}")
        return all_documents

    def load_by_subject(self, subject: str) -> List[Document]:
        """
        Load PDFs for a specific subject only.
        
        Args:
            subject: Subject folder name
            
        Returns:
            List of raw Document pages for that subject
        """
        all_documents = []
        pdfs = self._discover_pdfs()

        filtered = [p for p in pdfs if p["subject"].lower() == subject.lower()]

        if not filtered:
            logger.warning(f"No PDFs found for subject: {subject}")
            return []

        logger.info(f"Loading {len(filtered)} PDFs for subject: {subject}")

        for pdf_info in filtered:
            try:
                pages = self._load_single_pdf(pdf_info)
                all_documents.extend(pages)
            except Exception as e:
                logger.error(f"Failed: {pdf_info['file_name']}: {e}")

        return all_documents
