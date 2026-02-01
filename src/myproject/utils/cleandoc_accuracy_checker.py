import re
import logging
from typing import Dict, List
from difflib import SequenceMatcher
from langchain_core.documents import Document


logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class AccuracyChecker:
    """
    Checks how accurate your cleaned text is
    by comparing raw documents with cleaned documents.

    SIMPLE EXPLANATION:
    -------------------
    Raw Documents    = Documents before cleaning (from PDF loader)
    Cleaned Documents = Documents after DataCleaner processes them
    Ground Truth     = Manually corrected text for selected samples
    Accuracy         = How close cleaned text is to ground truth

    HOW TO USE:
    -----------
    from pdf_loader import UPSCPDFLoader
    from data_cleaner import DataCleaner
    from accuracy_checker import AccuracyChecker

    # Step 1: Load raw documents
    loader = UPSCPDFLoader("./upsc_materials")
    raw_docs = loader.load()

    # Step 2: Clean documents
    cleaner = DataCleaner()
    cleaned_docs = cleaner.clean(raw_docs)

    # Step 3: Check accuracy
    checker = AccuracyChecker()

    # Add ground truth for specific documents you want to verify
    # (index number from raw_docs + correct text)
    checker.add_ground_truth(0, "This is the correct text for document 0...")
    checker.add_ground_truth(1, "This is the correct text for document 1...")

    # Run check
    results = checker.check_accuracy(raw_docs, cleaned_docs)
    checker.print_report(results)
    """

    def __init__(self):
        """
        Initialize the AccuracyChecker.

        ground_truths stores manually corrected text for specific documents.

        Format:
            {
                0: "correct text for document at index 0",
                1: "correct text for document at index 1",
                ...
            }
        """
        # Stores ground truth text mapped by document index
        self.ground_truths = {}

    # =====================================================================
    # GROUND TRUTH MANAGEMENT
    # =====================================================================

    def add_ground_truth(self, doc_index: int, correct_text: str):
        """
        Add manually corrected text for a specific document.

        You need to manually correct some raw documents to use as reference.
        This is the "correct answer" that cleaned text will be compared against.

        Args:
            doc_index: Index of the document in raw_docs list
            correct_text: The manually corrected text

        EXAMPLE:
        --------
        # First check what raw doc looks like
        print(raw_docs[0].page_content)
        # Output: "The term 'con stitution' is derived..."

        # Then add the corrected version
        checker.add_ground_truth(0, "The term 'constitution' is derived...")
        """
        self.ground_truths[doc_index] = correct_text.strip()
        logger.info(f"✓ Added ground truth for document index {doc_index}")

    def add_multiple_ground_truths(self, ground_truths: Dict[int, str]):
        """
        Add ground truths for multiple documents at once.

        Args:
            ground_truths: Dictionary of {doc_index: correct_text}

        EXAMPLE:
        --------
        checker.add_multiple_ground_truths({
            0: "Correct text for document 0...",
            1: "Correct text for document 1...",
            5: "Correct text for document 5...",
        })
        """
        for index, text in ground_truths.items():
            self.add_ground_truth(index, text)

    def clear_ground_truths(self):
        """Remove all ground truths."""
        self.ground_truths.clear()
        logger.info("Cleared all ground truths")

    # =====================================================================
    # MAIN METHOD: Run accuracy check
    # =====================================================================

    def check_accuracy(
    self, 
    raw_docs: List[Document], 
    cleaned_docs: List[Document]
    ) -> Dict:
        """
        Run accuracy check by comparing raw and cleaned documents.
        
        HANDLES:
        --------
        - raw_docs and cleaned_docs can be different lengths
        - Matches documents using metadata (source + page)
        - Skips raw documents that were filtered out during cleaning
        
        Args:
            raw_docs: Original documents from PDF loader
            cleaned_docs: Documents after cleaning (may be filtered)
            
        Returns:
            Dictionary with all accuracy results
        """
        results = {
            "total_raw_docs": len(raw_docs),
            "total_cleaned_docs": len(cleaned_docs),
            "matched_docs": 0,              # Successfully matched pairs
            "unmatched_raw": 0,             # Raw docs with no cleaned match
            "ground_truth_checked": 0,
            "basic_checked": 0,
            "overall_accuracy": 0.0,
            "per_document": [],
            "skipped_documents": [],        # Docs that were filtered out
        }
        
        # ============================================================
        # Step 1: Build a lookup map for cleaned documents
        # Key = (source, page) so we can match raw → cleaned
        # ============================================================
        cleaned_map = self._build_document_map(cleaned_docs)
        
        # ============================================================
        # Step 2: Build a lookup map for raw documents
        # ============================================================
        raw_map = self._build_document_map(raw_docs)
        
        total_accuracy = 0.0
        checked_count = 0
        
        # ============================================================
        # Step 3: Loop through raw docs and find matching cleaned doc
        # ============================================================
        for raw_key, raw_doc in raw_map.items():
            
            # Check if this raw doc has a matching cleaned doc
            if raw_key not in cleaned_map:
                # This doc was likely filtered out (too short after cleaning)
                results["unmatched_raw"] += 1
                results["skipped_documents"].append({
                    "key": raw_key,
                    "reason": "Removed during filtering (likely too short after cleaning)",
                    "raw_text_preview": raw_doc.page_content[:100].strip()
                })
                continue
            
            cleaned_doc = cleaned_map[raw_key]
            raw_text = raw_doc.page_content
            cleaned_text = cleaned_doc.page_content
            metadata = cleaned_doc.metadata
            
            # Find the original index in raw_docs for ground truth lookup
            raw_index = raw_docs.index(raw_doc)
            
            # Check if we have ground truth for this document
            if raw_index in self.ground_truths:
                ground_truth = self.ground_truths[raw_index]
                
                doc_result = self._compare_with_ground_truth(
                    doc_index=raw_index,
                    raw_text=raw_text,
                    cleaned_text=cleaned_text,
                    ground_truth=ground_truth,
                    metadata=metadata
                )
                results["ground_truth_checked"] += 1
            else:
                doc_result = self._compare_basic(
                    doc_index=raw_index,
                    raw_text=raw_text,
                    cleaned_text=cleaned_text,
                    metadata=metadata
                )
                results["basic_checked"] += 1
            
            results["per_document"].append(doc_result)
            results["matched_docs"] += 1
            total_accuracy += doc_result["accuracy"]
            checked_count += 1
        
        # Calculate overall accuracy
        if checked_count > 0:
            results["overall_accuracy"] = total_accuracy / checked_count
        
        return results


    def _build_document_map(self, docs: List[Document]) -> Dict:
        """
        Build a lookup map for documents using metadata as key.
        
        WHY WE NEED THIS:
        -----------------
        We can't use index to match raw and cleaned docs
        because cleaned docs may have fewer documents (filtered).
        
        So we use (source, page) from metadata as a unique key
        to match raw doc → cleaned doc.
        
        EXAMPLE:
        --------
        raw_docs[0].metadata = {"source": "chapter1.pdf", "page": 0}
        cleaned_docs[0].metadata = {"source": "chapter1.pdf", "page": 0}
        
        Both have same key: ("chapter1.pdf", 0)
        So we know raw_docs[0] matches cleaned_docs[0]
        
        Args:
            docs: List of documents
            
        Returns:
            Dictionary mapping (source, page) → Document
        """
        doc_map = {}
        
        for doc in docs:
            source = doc.metadata.get("source", "unknown")
            page = doc.metadata.get("page", -1)
            
            key = (source, page)
            doc_map[key] = doc
        
        return doc_map
    # =====================================================================
    # COMPARISON METHODS
    # =====================================================================

    def _compare_with_ground_truth(
        self,
        doc_index: int,
        raw_text: str,
        cleaned_text: str,
        ground_truth: str,
        metadata: Dict,
    ) -> Dict:
        """
        Compare cleaned text against ground truth (manually corrected text).

        This is the ACCURATE way to check.
        You manually write the correct text, and we compare against it.

        Args:
            doc_index: Index of the document
            raw_text: Original raw text
            cleaned_text: Text after cleaning
            ground_truth: Manually corrected correct text
            metadata: Document metadata

        Returns:
            Dictionary with comparison results
        """
        cleaned_normalized = self._normalize(cleaned_text)
        truth_normalized = self._normalize(ground_truth)

        # Calculate similarity (0.0 to 1.0)
        similarity = SequenceMatcher(None, cleaned_normalized, truth_normalized).ratio()

        accuracy = similarity * 100

        # Find errors
        wrong_words = self._find_wrong_words(cleaned_normalized, truth_normalized)
        correct_words = self._find_correct_words(cleaned_normalized, truth_normalized)

        return {
            "doc_index": doc_index,
            "check_type": "ground_truth",  # Checked against ground truth
            "accuracy": accuracy,
            "correct_words": len(correct_words),
            "wrong_words": wrong_words,
            "raw_text": raw_text.strip(),
            "cleaned_text": cleaned_text.strip(),
            "ground_truth": ground_truth.strip(),
            "metadata": metadata,
        }

    def _compare_basic(
        self, doc_index: int, raw_text: str, cleaned_text: str, metadata: Dict
    ) -> Dict:
        """
        Basic comparison when no ground truth is available.

        This checks:
        1. How much text changed (more change = more cleaning done)
        2. Whether common issues were fixed
        3. Basic quality metrics

        NOTE: This is NOT an accuracy check.
        It only tells you IF cleaning happened, not if it's correct.
        For accurate results, add ground truth using add_ground_truth().

        Args:
            doc_index: Index of the document
            raw_text: Original raw text
            cleaned_text: Text after cleaning
            metadata: Document metadata

        Returns:
            Dictionary with basic comparison results
        """
        raw_normalized = self._normalize(raw_text)
        cleaned_normalized = self._normalize(cleaned_text)

        # Calculate how much text changed
        similarity = SequenceMatcher(None, raw_normalized, cleaned_normalized).ratio()

        change_percentage = (1 - similarity) * 100

        # Basic quality checks
        quality_checks = self._run_quality_checks(cleaned_text)

        # For basic check, accuracy = quality score (not real accuracy)
        accuracy = quality_checks["quality_score"]

        return {
            "doc_index": doc_index,
            "check_type": "basic",  # No ground truth available
            "accuracy": accuracy,
            "change_percentage": change_percentage,
            "quality_checks": quality_checks,
            "raw_text": raw_text.strip(),
            "cleaned_text": cleaned_text.strip(),
            "ground_truth": None,  # No ground truth
            "metadata": metadata,
        }

    def _run_quality_checks(self, text: str) -> Dict:
        """
        Run basic quality checks on cleaned text.

        Checks for common issues that should have been fixed:
        1. Broken words (short fragments like "sta te")
        2. Page numbers left in
        3. Header/footer remnants
        4. Extra whitespace

        Each check gives a score. Total = quality score (0-100).

        Args:
            text: Cleaned text to check

        Returns:
            Dictionary with quality check results
        """
        score = 100  # Start at 100, deduct for issues found
        issues = []

        common_words = {
            # Articles & prepositions
            "a",
            "an",
            "the",
            "in",
            "of",
            "to",
            "on",
            "at",
            "by",
            "as",
            "or",
            "if",
            "up",
            "so",
            "no",
            # Pronouns
            "it",
            "we",
            "he",
            "my",
            "me",
            "us",
            "i",
            "you",
            "she",
            "they",
            "them",
            "his",
            "her",
            "our",
            "its",
            "who",
            "what",
            "this",
            "that",
            "which",
            "whom",
            # Verbs (common)
            "is",
            "be",
            "do",
            "was",
            "has",
            "had",
            "are",
            "did",
            "can",
            "may",
            "put",
            "got",
            "get",
            "set",
            "let",
            "got",
            "was",
            "were",
            "been",
            "have",
            "does",
            "done",
            "made",
            "said",
            "went",
            "come",
            "came",
            "took",
            "give",
            "gave",
            # Common adjectives/adverbs
            "not",
            "all",
            "but",
            "new",
            "old",
            "big",
            "own",
            "such",
            "now",
            "how",
            "why",
            "when",
            "where",
            "very",
            "also",
            "just",
            "only",
            "over",
            "into",
            "than",
            "then",
            "them",
            "will",
            "each",
            "make",
            "like",
            "long",
            "much",
            "more",
            "some",
            "time",
            "very",
            "when",
            "come",
            "made",
            "after",
            "back",
            "been",
            "many",
            "most",
            "them",
            "than",
            "call",
            "first",
            "would",
            "there",
            "their",
            "about",
            "which",
            "other",
            "these",
            "right",
            "could",
            "should",
            # Common nouns (short)
            "law",
            "act",
            "war",
            "day",
            "way",
            "man",
            "men",
            "use",
            "two",
            "one",
            "may",
            "may",
            "say",
            "see",
            "now",
            "any",
            "out",
            "for",
            "its",
            "con",
            "pre",
            "per",
        }

    # Pattern to find ACTUAL broken words:
    # Look for fragments that are clearly split from one word
    # Signs of a broken word:
    #   1. Single consonant + vowel-starting fragment: "th e", "fi rst"
    #   2. Fragment ending with consonant cluster: "the Co", "by M"
    #   3. Roman numeral issues: "I I" instead of "II"

        broken_word_patterns = [
        # Pattern 1: Short fragment + short fragment where one is NOT a word
        # "th e" → "th" is not a word
        # "fi rst" → "fi" is not a word
            (r"\b([a-z]{1,3})\s+([a-z]{1,5})\b", "possible_split"),
        # Pattern 2: Word ending abruptly with capital letter start
        # "the Co" → "Co" is not a standalone word (truncated)
        # "by M" → single capital letter (truncated name)
            (r"\b([A-Z][a-z]*)\s+([A-Z][a-z]{0,2})\b", "possible_truncation"),
        # Pattern 3: Repeated single letters (OCR issue)
        # "I I" → should be "II"
            (r"\b([A-Z])\s+\1\b", "repeated_letter"),
        ]

        suspicious_fragments = []

        for match in re.finditer(r'\b([a-z]{1,3})\s+([a-z]{1,5})\b', text, re.IGNORECASE):
            word1 = match.group(1)
            word2 = match.group(2)
        
        # Skip if both words are common English words
            if (word1.lower() in common_words and 
                word2.lower() in common_words):
                continue
        
        # Skip if first word is common and second is a normal word (3+ letters)
            if word1.lower() in common_words and len(word2) > 3:
                continue
        
            suspicious_fragments.append({
                "text": match.group(0),
                "type": "possible_split"
            })
    
    # Pattern 2: Truncated words starting with capital
    # Catches: "the Co", "by M"
        for match in re.finditer(r'\b([A-Z][a-z]*)\s+([A-Z][a-z]{0,2})\b', text):
            word1 = match.group(1)
            word2 = match.group(2)
        
        # Skip if both are common words
            if (word1.lower() in common_words and 
                word2.lower() in common_words):
                continue
        
        # Only flag if second word is very short (1-2 chars)
        # These look like truncated words
            if len(word2) <= 2:
                suspicious_fragments.append({
                    "text": match.group(0),
                    "type": "possible_truncation"
                })
    
    # Pattern 3: Repeated single capital letter
    # Catches: "I I" → should be "II"
        for match in re.finditer(r'\b([A-Z])\s+\1\b', text):
            suspicious_fragments.append({
                "text": match.group(0),
                "type": "repeated_letter"
            })

        # Check 2: Look for leftover page numbers
        page_numbers = re.findall(r"^\s*\d{1,4}\s*$", text, re.MULTILINE)
        if page_numbers:
            deduction = min(len(page_numbers) * 3, 15)
            score -= deduction
            issues.append(
                {
                    "type": "leftover_page_numbers",
                    "found": page_numbers,
                    "deduction": deduction,
                }
            )

        # Check 3: Look for NCERT headers still present
        header_patterns = [r"©\s*NCERT", r"Reprint \d{4}", r"not to be republished"]
        found_headers = []
        for pattern in header_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                found_headers.append(pattern)

        if found_headers:
            deduction = len(found_headers) * 5
            score -= deduction
            issues.append(
                {
                    "type": "leftover_headers",
                    "found": found_headers,
                    "deduction": deduction,
                }
            )

        # Check 4: Excessive whitespace
        extra_spaces = re.findall(r" {3,}", text)
        if extra_spaces:
            deduction = min(len(extra_spaces) * 2, 10)
            score -= deduction
            issues.append(
                {
                    "type": "extra_whitespace",
                    "count": len(extra_spaces),
                    "deduction": deduction,
                }
            )

        # Make sure score doesn't go below 0
        score = max(score, 0)

        return {"quality_score": score, "issues": issues}

    # =====================================================================
    # WORD COMPARISON METHODS
    # =====================================================================

    def _find_wrong_words(self, cleaned: str, ground_truth: str) -> List[Dict]:
        """
        Find words that don't match between cleaned and ground truth.

        Args:
            cleaned: Normalized cleaned text
            ground_truth: Normalized ground truth text

        Returns:
            List of wrong words with expected corrections
        """
        cleaned_words = cleaned.split()
        truth_words = ground_truth.split()

        wrong_words = []
        matcher = SequenceMatcher(None, cleaned_words, truth_words)

        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "replace":
                wrong_words.append(
                    {
                        "cleaned": " ".join(cleaned_words[i1:i2]),
                        "expected": " ".join(truth_words[j1:j2]),
                        "type": "wrong_word",
                    }
                )
            elif tag == "insert":
                wrong_words.append(
                    {
                        "cleaned": "[MISSING]",
                        "expected": " ".join(truth_words[j1:j2]),
                        "type": "missing_word",
                    }
                )
            elif tag == "delete":
                wrong_words.append(
                    {
                        "cleaned": " ".join(cleaned_words[i1:i2]),
                        "expected": "[EXTRA]",
                        "type": "extra_word",
                    }
                )

        return wrong_words

    def _find_correct_words(self, cleaned: str, ground_truth: str) -> List[str]:
        """
        Find words that match correctly.

        Args:
            cleaned: Normalized cleaned text
            ground_truth: Normalized ground truth text

        Returns:
            List of correctly matched words
        """
        cleaned_words = cleaned.split()
        truth_words = ground_truth.split()

        correct = []
        matcher = SequenceMatcher(None, cleaned_words, truth_words)

        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                correct.extend(cleaned_words[i1:i2])

        return correct

    # =====================================================================
    # REPORTING METHODS
    # =====================================================================

    def print_report(self, results: Dict):
        """
        Print a clear accuracy report.

        Args:
            results: Results dictionary from check_accuracy()
        """
        print("\n" + "=" * 60)
        print("📊 ACCURACY REPORT")
        print("=" * 60)
        print(f"Total Raw Documents:      {results['total_raw_docs']}")
        print(f"Total Cleaned Documents:  {results['total_cleaned_docs']}")
        print(f"Successfully Matched:     {results['matched_docs']}")
        print(f"Filtered Out (skipped):   {results['unmatched_raw']}")
        print(f"Ground Truth Checked:     {results['ground_truth_checked']}")
        print(f"Basic Quality Checked:    {results['basic_checked']}")
        print(f"Overall Accuracy:         {results['overall_accuracy']:.2f}%")
        print("=" * 60)

        # Print ground truth results first
        ground_truth_results = [
            d for d in results["per_document"] if d["check_type"] == "ground_truth"
        ]

        basic_results = [
            d for d in results["per_document"] if d["check_type"] == "basic"
        ]

        # Print ground truth checked documents
        if ground_truth_results:
            print("\n📌 GROUND TRUTH CHECKS (Accurate)")
            print("-" * 60)
            for doc in ground_truth_results:
                self._print_ground_truth_result(doc)

        # Print basic checked documents (summarized)
        if basic_results:
            print("\n📌 BASIC QUALITY CHECKS (No ground truth)")
            print("-" * 60)
            self._print_basic_results_summary(basic_results)

        # Print summary and recommendations
        self._print_summary(results)

    def _print_ground_truth_result(self, doc: Dict):
        """Print detailed result for a ground truth checked document."""
        # Status based on accuracy
        if doc["accuracy"] >= 90:
            status = "✅ GOOD"
        elif doc["accuracy"] >= 70:
            status = "⚠️  OKAY"
        else:
            status = "❌ NEEDS FIX"

        # Get source info from metadata
        source = doc["metadata"].get("source", "Unknown")
        page = doc["metadata"].get("page", "?")

        print(f"\n  📄 Doc [{doc['doc_index']}] | {source} | Page {page}  [{status}]")
        print(f"     Accuracy:      {doc['accuracy']:.2f}%")
        print(f"     Correct Words: {doc['correct_words']}")
        print(f"     Wrong Words:   {len(doc['wrong_words'])}")

        # Show errors
        if doc["wrong_words"]:
            print(f"\n     ❌ Errors:")
            for error in doc["wrong_words"]:
                print(f"        Got:      '{error['cleaned']}'")
                print(f"        Expected: '{error['expected']}'")
                print()

    def _print_basic_results_summary(self, basic_results: List[Dict]):
        """Print summarized results for basic quality checked documents."""
        # Count quality levels
        good = sum(1 for d in basic_results if d["accuracy"] >= 80)
        okay = sum(1 for d in basic_results if 60 <= d["accuracy"] < 80)
        bad = sum(1 for d in basic_results if d["accuracy"] < 60)

        print(f"  Total Documents:  {len(basic_results)}")
        print(f"  ✅ Good Quality:  {good}")
        print(f"  ⚠️  Okay Quality: {okay}")
        print(f"  ❌ Low Quality:   {bad}")

        # Show documents with issues
        docs_with_issues = [d for d in basic_results if d["quality_checks"]["issues"]]

        if docs_with_issues:
            print(f"\n  📌 Documents with issues ({len(docs_with_issues)}):")
            for doc in docs_with_issues[:5]:  # Show first 5
                source = doc["metadata"].get("source", "Unknown")
                page = doc["metadata"].get("page", "?")
                print(f"\n     Doc [{doc['doc_index']}] | {source} | Page {page}")
                print(f"     Quality Score: {doc['accuracy']:.0f}%")
                for issue in doc["quality_checks"]["issues"]:
                    print(
                        f"     ⚠️  {issue['type']}: {issue['found'] if 'found' in issue else issue.get('count', '')}"
                    )

    def _print_summary(self, results: Dict):
        """Print final summary with recommendations."""
        print("\n" + "=" * 60)
        print("📋 SUMMARY & RECOMMENDATIONS")
        print("=" * 60)

        # Ground truth accuracy
        gt_results = [
            d for d in results["per_document"] if d["check_type"] == "ground_truth"
        ]

        if gt_results:
            gt_accuracy = sum(d["accuracy"] for d in gt_results) / len(gt_results)

            print(f"\n  Ground Truth Accuracy: {gt_accuracy:.2f}%\n")

            if gt_accuracy >= 90:
                print("  ✅ Great! Your cleaner is working well.")
                print("     You can proceed with chunking and embedding.")
            elif gt_accuracy >= 70:
                print("  ⚠️  Your cleaner needs some improvement.")
                print("     Fix the errors shown above:")
                print("     1. Add missing words to upsc_custom_dictionary.txt")
                print("     2. Add patterns to _apply_dictionary_fixes()")
            else:
                print("  ❌ Your cleaner needs significant improvement.")
                print("     Steps to fix:")
                print("     1. Check raw text extraction (PDF loader)")
                print("     2. Add words to upsc_custom_dictionary.txt")
                print("     3. Add patterns to _apply_dictionary_fixes()")
                print("     4. Check fix_ocr_errors() patterns")

            # Collect all unique errors
            all_errors = []
            for doc in gt_results:
                for error in doc["wrong_words"]:
                    if error not in all_errors:
                        all_errors.append(error)

            if all_errors:
                print(f"\n  📌 Total Unique Errors: {len(all_errors)}")
                print("     Fix these words for best improvement:")
                for i, error in enumerate(all_errors[:10], 1):
                    print(f"     {i}. '{error['cleaned']}' → '{error['expected']}'")
        else:
            print("\n  ⚠️  No ground truth added!")
            print("     Basic quality checks only.")
            print("     For accurate results, add ground truth:")
            print("     checker.add_ground_truth(0, 'correct text...')")

        print("\n" + "=" * 60)

    # =====================================================================
    # HELPER METHODS
    # =====================================================================

    def _normalize(self, text: str) -> str:
        """
        Normalize text for fair comparison.

        Makes sure small differences don't affect the score:
        - Removes extra spaces
        - Converts to lowercase
        - Removes extra newlines
        """
        text = text.lower()
        text = re.sub(r"\s+", " ", text)
        text = text.strip()
        return text
