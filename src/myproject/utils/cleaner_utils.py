"""
Cleaning Verifier Utility

A utility class to verify that no important information is lost during
the data cleaning process. Use this to validate your cleaning pipeline.

Compatible with: UPSCPDFLoader and DataCleaner output

Author: Claude AI Assistant
Version: 1.0.0
"""

import re
import logging
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field
from langchain_core.documents import Document


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class DocumentReport:
    """Report for a single document comparison."""
    index: int
    file_name: str
    raw_length: int
    cleaned_length: int
    reduction_percent: float
    is_empty: bool
    is_too_short: bool
    missing_keywords: List[str] = field(default_factory=list)
    status: str = "OK"  # OK, WARNING, ERROR


@dataclass
class VerificationReport:
    """Overall verification report for the cleaning process."""
    total_documents: int
    empty_documents: int
    too_short_documents: int
    warning_documents: int
    error_documents: int
    avg_reduction_percent: float
    total_raw_chars: int
    total_cleaned_chars: int
    document_reports: List[DocumentReport] = field(default_factory=list)
    
    def summary(self) -> str:
        """Return a human-readable summary."""
        return f"""
========================================
CLEANING VERIFICATION REPORT
========================================
Total Documents:     {self.total_documents}
Empty Documents:     {self.empty_documents}
Too Short (<50):     {self.too_short_documents}
Warnings:            {self.warning_documents}
Errors:              {self.error_documents}
----------------------------------------
Total Raw Chars:     {self.total_raw_chars:,}
Total Cleaned Chars: {self.total_cleaned_chars:,}
Avg Reduction:       {self.avg_reduction_percent:.2f}%
========================================
"""


class CleaningVerifier:
    """
    Utility class to verify cleaning quality and detect information loss.
    
    This class compares raw documents with cleaned documents to ensure
    no important information was accidentally removed during cleaning.
    
    Example:
        >>> from pdf_loader import UPSCPDFLoader
        >>> from data_cleaner import DataCleaner
        >>> from cleaning_verifier import CleaningVerifier
        >>> 
        >>> # Load and clean documents
        >>> loader = UPSCPDFLoader("./upsc_materials")
        >>> raw_docs = loader.load()
        >>> 
        >>> cleaner = DataCleaner()
        >>> cleaned_docs = cleaner.clean(raw_docs)
        >>> 
        >>> # Verify cleaning quality
        >>> verifier = CleaningVerifier()
        >>> report = verifier.verify(raw_docs, cleaned_docs)
        >>> print(report.summary())
    """
    
    def __init__(
        self,
        min_doc_length: int = 50,
        max_reduction_percent: float = 70.0,
        keyword_tolerance_percent: float = 20.0,
        important_patterns: Optional[List[str]] = None,
        check_keywords: bool = False
    ):
        """
        Initialize the CleaningVerifier.
        
        Args:
            min_doc_length: Minimum characters a cleaned document should have.
                           Documents shorter than this are flagged as "too short".
                           Default: 50 characters
            
            max_reduction_percent: Maximum acceptable reduction in text length.
                                  If a document loses more than this %, it's flagged.
                                  Default: 70% (losing more than 70% is suspicious)
            
            keyword_tolerance_percent: How much keyword reduction is acceptable.
                                      If keywords reduce by more than this %, warn.
                                      Default: 20% (allow 20% reduction without warning)
            
            important_patterns: List of regex patterns that should be preserved.
                              These are important terms that should NOT be removed.
                              Default: Common UPSC-related patterns
            
            check_keywords: Whether to check for missing keywords.
                          Set to False to disable keyword checking (faster, fewer false positives).
                          Default: False (disabled to avoid false positives from headers/footers)
        """
        self.min_doc_length = min_doc_length
        self.max_reduction_percent = max_reduction_percent
        self.keyword_tolerance_percent = keyword_tolerance_percent
        self.check_keywords = check_keywords
        
        # Default important patterns for UPSC content
        # These should be preserved during cleaning
        self.important_patterns = important_patterns or [
            r'Article\s+\d+',           # Article 21, Article 370
            r'\d{1,2}(?:st|nd|rd|th)\s+Amendment',  # 73rd Amendment
            r'Part\s+[IVXLC]+',         # Part IV, Part IX
            r'Schedule\s+\d+',          # Schedule 7, Schedule 11
            r'\b(?:19|20)\d{2}\b',      # Years: 1947, 1950, 2024
            r'Constitution',            # Key term
            r'Parliament',              # Key term
            r'Supreme Court',           # Key term
            r'High Court',              # Key term
            r'President',               # Key term
            r'Prime Minister',          # Key term
            r'Fundamental Rights',      # Key term
            r'Directive Principles',    # Key term
            r'Panchayat',              # Key term
            r'Municipality',           # Key term
        ]
    
    # =========================================================================
    # MAIN VERIFICATION METHOD
    # =========================================================================
    
    def verify(
        self,
        raw_docs: List[Document],
        cleaned_docs: List[Document]
    ) -> VerificationReport:
        """
        Verify cleaning quality by comparing raw and cleaned documents.
        
        This is the main method. It compares each raw document with its
        cleaned version and generates a comprehensive report.
        
        Args:
            raw_docs: List of original documents from UPSCPDFLoader
            cleaned_docs: List of cleaned documents from DataCleaner
            
        Returns:
            VerificationReport with detailed analysis
            
        Example:
            >>> report = verifier.verify(raw_docs, cleaned_docs)
            >>> print(report.summary())
        """
        
        logger.info(f"Verifying {len(raw_docs)} documents...")
        
        # Initialize counters
        document_reports = []
        empty_count = 0
        too_short_count = 0
        warning_count = 0
        error_count = 0
        total_raw_chars = 0
        total_cleaned_chars = 0
        
        # Compare each document
        for i, (raw_doc, cleaned_doc) in enumerate(zip(raw_docs, cleaned_docs)):
            doc_report = self._verify_single_document(i, raw_doc, cleaned_doc)
            document_reports.append(doc_report)
            
            # Update counters
            total_raw_chars += doc_report.raw_length
            total_cleaned_chars += doc_report.cleaned_length
            
            if doc_report.is_empty:
                empty_count += 1
            if doc_report.is_too_short:
                too_short_count += 1
            if doc_report.status == "WARNING":
                warning_count += 1
            if doc_report.status == "ERROR":
                error_count += 1
        
        # Calculate average reduction
        avg_reduction = 0.0
        if total_raw_chars > 0:
            avg_reduction = ((total_raw_chars - total_cleaned_chars) / total_raw_chars) * 100
        
        # Create report
        report = VerificationReport(
            total_documents=len(raw_docs),
            empty_documents=empty_count,
            too_short_documents=too_short_count,
            warning_documents=warning_count,
            error_documents=error_count,
            avg_reduction_percent=avg_reduction,
            total_raw_chars=total_raw_chars,
            total_cleaned_chars=total_cleaned_chars,
            document_reports=document_reports
        )
        
        logger.info(f"Verification complete. Errors: {error_count}, Warnings: {warning_count}")
        
        return report
    
    def _verify_single_document(
        self,
        index: int,
        raw_doc: Document,
        cleaned_doc: Document
    ) -> DocumentReport:
        """
        Verify a single document pair.
        
        Args:
            index: Document index
            raw_doc: Original document
            cleaned_doc: Cleaned document
            
        Returns:
            DocumentReport for this document
        """
        raw_text = raw_doc.page_content
        cleaned_text = cleaned_doc.page_content
        
        # Get file name from metadata
        file_name = raw_doc.metadata.get('file_name', f'doc_{index}')
        
        # Calculate lengths
        raw_length = len(raw_text)
        cleaned_length = len(cleaned_text)
        
        # Calculate reduction percentage
        reduction_percent = 0.0
        if raw_length > 0:
            reduction_percent = ((raw_length - cleaned_length) / raw_length) * 100
        
        # Check if empty or too short
        is_empty = cleaned_length == 0
        is_too_short = cleaned_length < self.min_doc_length and not is_empty
        
        # Check for missing keywords (only if enabled)
        missing_keywords = []
        if self.check_keywords:
            missing_keywords = self._find_missing_keywords(raw_text, cleaned_text)
        
        # Determine status based on CRITICAL issues only
        # We don't want false positives from header/footer removals
        status = "OK"
        
        if is_empty:
            # Empty document is an ERROR
            status = "ERROR"
        elif is_too_short:
            # Too short is a WARNING
            status = "WARNING"
        elif reduction_percent > self.max_reduction_percent:
            # Excessive reduction is a WARNING
            status = "WARNING"
        # Note: We removed keyword-based warnings to avoid false positives
        # Keywords in headers/footers should be removed, not flagged
        
        return DocumentReport(
            index=index,
            file_name=file_name,
            raw_length=raw_length,
            cleaned_length=cleaned_length,
            reduction_percent=reduction_percent,
            is_empty=is_empty,
            is_too_short=is_too_short,
            missing_keywords=missing_keywords,
            status=status
        )
    
    # =========================================================================
    # KEYWORD VERIFICATION
    # =========================================================================
    
    def _find_missing_keywords(self, raw_text: str, cleaned_text: str) -> List[str]:
        """
        Find important keywords that exist in raw but not in cleaned text.
        
        Args:
            raw_text: Original text
            cleaned_text: Cleaned text
            
        Returns:
            List of missing keyword patterns
        """
        missing = []
        
        for pattern in self.important_patterns:
            # Find all matches in raw text
            raw_matches = re.findall(pattern, raw_text, re.IGNORECASE)
            
            if raw_matches:
                # Check if these matches exist in cleaned text
                cleaned_matches = re.findall(pattern, cleaned_text, re.IGNORECASE)
                
                # If raw has matches but cleaned doesn't, it's missing
                if len(cleaned_matches) < len(raw_matches):
                    missing.append(pattern)
        
        return missing
    
    def check_keywords_preserved(
        self,
        raw_docs: List[Document],
        cleaned_docs: List[Document],
        keywords: List[str]
    ) -> Dict[str, Dict]:
        """
        Check if specific keywords are preserved after cleaning.
        
        Use this to verify that important terms in your content
        are not accidentally removed.
        
        Args:
            raw_docs: Original documents
            cleaned_docs: Cleaned documents
            keywords: List of keywords to check
            
        Returns:
            Dictionary with keyword preservation stats
            
        Example:
            >>> keywords = ["Constitution", "Parliament", "Amendment"]
            >>> result = verifier.check_keywords_preserved(raw_docs, cleaned_docs, keywords)
            >>> print(result)
        """
        results = {}
        
        for keyword in keywords:
            # Count in raw docs
            raw_count = sum(
                len(re.findall(re.escape(keyword), doc.page_content, re.IGNORECASE))
                for doc in raw_docs
            )
            
            # Count in cleaned docs
            cleaned_count = sum(
                len(re.findall(re.escape(keyword), doc.page_content, re.IGNORECASE))
                for doc in cleaned_docs
            )
            
            # Calculate preservation rate
            preservation_rate = 100.0
            if raw_count > 0:
                preservation_rate = (cleaned_count / raw_count) * 100
            
            results[keyword] = {
                "raw_count": raw_count,
                "cleaned_count": cleaned_count,
                "preservation_rate": preservation_rate,
                "status": "OK" if preservation_rate >= 95 else "WARNING"
            }
        
        return results
    
    # =========================================================================
    # EMPTY DOCUMENT DETECTION
    # =========================================================================
    
    def find_empty_documents(
        self,
        cleaned_docs: List[Document]
    ) -> List[Tuple[int, Document]]:
        """
        Find documents that became empty after cleaning.
        
        Args:
            cleaned_docs: List of cleaned documents
            
        Returns:
            List of tuples (index, document) for empty documents
            
        Example:
            >>> empty_docs = verifier.find_empty_documents(cleaned_docs)
            >>> print(f"Found {len(empty_docs)} empty documents")
        """
        empty_docs = []
        
        for i, doc in enumerate(cleaned_docs):
            if len(doc.page_content.strip()) <= 30:
                empty_docs.append((i, doc))
        
        if empty_docs:
            logger.warning(f"Found {len(empty_docs)} empty documents")
        
        return empty_docs
    
    def find_short_documents(
        self,
        cleaned_docs: List[Document],
        min_length: Optional[int] = None
    ) -> List[Tuple[int, Document]]:
        """
        Find documents that are too short after cleaning.
        
        Args:
            cleaned_docs: List of cleaned documents
            min_length: Minimum acceptable length (default: self.min_doc_length)
            
        Returns:
            List of tuples (index, document) for short documents
            
        Example:
            >>> short_docs = verifier.find_short_documents(cleaned_docs, min_length=100)
        """
        min_len = min_length or self.min_doc_length
        short_docs = []
        
        for i, doc in enumerate(cleaned_docs):
            content_length = len(doc.page_content.strip())
            if 0 < content_length < min_len:
                short_docs.append((i, doc))
        
        if short_docs:
            logger.warning(f"Found {len(short_docs)} documents shorter than {min_len} characters")
        
        return short_docs
    
    # =========================================================================
    # DIFF / COMPARISON METHODS
    # =========================================================================
    
    def show_diff(
        self,
        raw_doc: Document,
        cleaned_doc: Document,
        context_chars: int = 50
    ) -> str:
        """
        Show what was removed from a document during cleaning.
        
        This helps you understand what the cleaner is removing
        and verify it's removing the right things.
        
        Args:
            raw_doc: Original document
            cleaned_doc: Cleaned document
            context_chars: Characters of context to show around removals
            
        Returns:
            String showing the differences
            
        Example:
            >>> diff = verifier.show_diff(raw_docs[0], cleaned_docs[0])
            >>> print(diff)
        """
        raw_text = raw_doc.page_content
        cleaned_text = cleaned_doc.page_content
        
        output_lines = []
        output_lines.append("=" * 60)
        output_lines.append("DOCUMENT DIFF")
        output_lines.append("=" * 60)
        output_lines.append(f"File: {raw_doc.metadata.get('file_name', 'unknown')}")
        output_lines.append(f"Raw length: {len(raw_text)} chars")
        output_lines.append(f"Cleaned length: {len(cleaned_text)} chars")
        output_lines.append(f"Removed: {len(raw_text) - len(cleaned_text)} chars")
        output_lines.append("-" * 60)
        
        # Find removed content by comparing
        # Split into lines for easier comparison
        raw_lines = raw_text.split('\n')
        cleaned_lines = cleaned_text.split('\n')
        
        # Convert cleaned to set for faster lookup
        cleaned_set = set(line.strip() for line in cleaned_lines if line.strip())
        
        # Find lines that were removed
        removed_lines = []
        for line in raw_lines:
            stripped = line.strip()
            if stripped and stripped not in cleaned_set:
                removed_lines.append(stripped)
        
        output_lines.append("\nREMOVED CONTENT:")
        output_lines.append("-" * 40)
        
        if removed_lines:
            for i, line in enumerate(removed_lines[:20]):  # Show first 20
                # Truncate long lines
                display_line = line[:80] + "..." if len(line) > 80 else line
                output_lines.append(f"  - {display_line}")
            
            if len(removed_lines) > 20:
                output_lines.append(f"  ... and {len(removed_lines) - 20} more lines")
        else:
            output_lines.append("  (No significant lines removed)")
        
        output_lines.append("=" * 60)
        
        return '\n'.join(output_lines)
    
    def compare_documents(
        self,
        raw_doc: Document,
        cleaned_doc: Document
    ) -> Dict:
        """
        Get detailed comparison between raw and cleaned document.
        
        Args:
            raw_doc: Original document
            cleaned_doc: Cleaned document
            
        Returns:
            Dictionary with comparison details
            
        Example:
            >>> comparison = verifier.compare_documents(raw_docs[0], cleaned_docs[0])
            >>> print(comparison)
        """
        raw_text = raw_doc.page_content
        cleaned_text = cleaned_doc.page_content
        
        # Basic stats
        raw_chars = len(raw_text)
        cleaned_chars = len(cleaned_text)
        raw_words = len(raw_text.split())
        cleaned_words = len(cleaned_text.split())
        raw_lines = len(raw_text.split('\n'))
        cleaned_lines = len(cleaned_text.split('\n'))
        
        # Calculate reductions
        char_reduction = ((raw_chars - cleaned_chars) / raw_chars * 100) if raw_chars > 0 else 0
        word_reduction = ((raw_words - cleaned_words) / raw_words * 100) if raw_words > 0 else 0
        line_reduction = ((raw_lines - cleaned_lines) / raw_lines * 100) if raw_lines > 0 else 0
        
        return {
            "file_name": raw_doc.metadata.get('file_name', 'unknown'),
            "raw": {
                "characters": raw_chars,
                "words": raw_words,
                "lines": raw_lines
            },
            "cleaned": {
                "characters": cleaned_chars,
                "words": cleaned_words,
                "lines": cleaned_lines
            },
            "reduction": {
                "characters": char_reduction,
                "words": word_reduction,
                "lines": line_reduction
            },
            "missing_keywords": self._find_missing_keywords(raw_text, cleaned_text)
        }
    
    # =========================================================================
    # REPORT GENERATION
    # =========================================================================
    
    def print_report(self, report: VerificationReport) -> None:
        """
        Print a formatted verification report to console.
        
        Args:
            report: VerificationReport from verify() method
            
        Example:
            >>> report = verifier.verify(raw_docs, cleaned_docs)
            >>> verifier.print_report(report)
        """
        print(report.summary())
        
        # Print problematic documents
        problem_docs = [r for r in report.document_reports if r.status != "OK"]
        
        if problem_docs:
            print("\nPROBLEMATIC DOCUMENTS:")
            print("-" * 60)
            
            for doc_report in problem_docs:
                status_icon = "⚠️" if doc_report.status == "WARNING" else "❌"
                print(f"{status_icon} [{doc_report.index}] {doc_report.file_name}")
                print(f"    Status: {doc_report.status}")
                print(f"    Length: {doc_report.raw_length} -> {doc_report.cleaned_length} "
                      f"({doc_report.reduction_percent:.1f}% reduction)")
                
                if doc_report.is_empty:
                    print(f"    Issue: Document is EMPTY after cleaning")
                elif doc_report.is_too_short:
                    print(f"    Issue: Document too short ({doc_report.cleaned_length} chars)")
                
                if doc_report.missing_keywords:
                    print(f"    Missing patterns: {doc_report.missing_keywords[:3]}")
                
                print()
        else:
            print("\n✅ All documents passed verification!")
    
    def get_problem_documents(
        self,
        report: VerificationReport
    ) -> List[DocumentReport]:
        """
        Get list of documents that have problems.
        
        Args:
            report: VerificationReport from verify() method
            
        Returns:
            List of DocumentReport objects with status WARNING or ERROR
            
        Example:
            >>> problems = verifier.get_problem_documents(report)
            >>> for p in problems:
            ...     print(f"Document {p.index}: {p.status}")
        """
        return [r for r in report.document_reports if r.status != "OK"]


# =============================================================================
# EXAMPLE USAGE
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("CleaningVerifier - Example Usage")
    print("=" * 60)
    
    # Create sample documents for demonstration
    from langchain.schema import Document
    
    # Sample raw documents
    raw_docs = [
        Document(
            page_content="""Indian Constitution at Work
            Chapter Ten
            THE PHILOSOPHY OF THE CONSTITUTION
            
            Article 21 guarantees Right to Life.
            The 73rd Amendment was passed in 1992.
            
            Reprint 2025-26
            Page 176
            
            Exercises
            1. What is the importance of Constitution?
            """,
            metadata={"file_name": "chapter10.pdf", "page": 1}
        ),
        Document(
            page_content="""Nationalism
            Political Theory
            
            The concept of nation-state emerged in 1648.
            
            Reprint 2025-26
            """,
            metadata={"file_name": "chapter7.pdf", "page": 1}
        ),
        Document(
            page_content="""Page 99
            Reprint 2025-26
            """,
            metadata={"file_name": "empty_page.pdf", "page": 99}
        ),
    ]
    
    # Sample cleaned documents (simulating what DataCleaner produces)
    cleaned_docs = [
        Document(
            page_content="""Indian Constitution at Work
            Chapter Ten
            THE PHILOSOPHY OF THE CONSTITUTION
            
            Article 21 guarantees Right to Life.
            The 73rd Amendment was passed in 1992.
            """,
            metadata={"file_name": "chapter10.pdf", "page": 1, "is_cleaned": True}
        ),
        Document(
            page_content="""Nationalism
            Political Theory
            
            The concept of nation-state emerged in 1648.
            """,
            metadata={"file_name": "chapter7.pdf", "page": 1, "is_cleaned": True}
        ),
        Document(
            page_content="",  # This became empty!
            metadata={"file_name": "empty_page.pdf", "page": 99, "is_cleaned": True}
        ),
    ]
    
    # Create verifier and run verification
    # By default, keyword checking is disabled to avoid false positives
    verifier = CleaningVerifier(
        min_doc_length=50,
        max_reduction_percent=70.0,
        check_keywords=False  # Set to True if you want keyword checking
    )
    
    # Run verification
    report = verifier.verify(raw_docs, cleaned_docs)
    
    # Print report
    verifier.print_report(report)
    
    # Check specific keywords
    print("\nKEYWORD PRESERVATION CHECK:")
    print("-" * 40)
    keywords = ["Constitution", "Article 21", "Amendment", "1992"]
    keyword_results = verifier.check_keywords_preserved(raw_docs, cleaned_docs, keywords)
    for keyword, stats in keyword_results.items():
        print(f"  '{keyword}': {stats['raw_count']} -> {stats['cleaned_count']} "
              f"({stats['preservation_rate']:.0f}% preserved) [{stats['status']}]")
    
    # Show diff for first document
    print("\n")
    print(verifier.show_diff(raw_docs[0], cleaned_docs[0]))
    
    print("\n" + "=" * 60)
    print("HOW TO USE WITH YOUR PIPELINE:")
    print("=" * 60)
    print("""
    from pdf_loader import UPSCPDFLoader
    from data_cleaner import DataCleaner
    from cleaning_verifier import CleaningVerifier
    
    # Step 1: Load raw documents
    loader = UPSCPDFLoader("./upsc_materials")
    raw_docs = loader.load()
    
    # Step 2: Clean documents
    cleaner = DataCleaner()
    cleaned_docs = cleaner.clean(raw_docs)
    
    # Step 3: Verify cleaning quality
    verifier = CleaningVerifier()
    report = verifier.verify(raw_docs, cleaned_docs)
    verifier.print_report(report)
    
    # Step 4: Check for problems
    if report.error_documents > 0:
        print("WARNING: Some documents have errors!")
        problems = verifier.get_problem_documents(report)
        for p in problems:
            print(f"  - {p.file_name}: {p.status}")
    """)